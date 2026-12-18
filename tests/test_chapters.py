"""Runs every chapter example in mock mode: python -m pytest -q"""
import asyncio, hashlib, hmac, importlib, json, os, runpy, subprocess, sys, pathlib
ROOT = pathlib.Path(__file__).parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem + "_mod", ROOT / path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def test_ch04_main_runs_and_never_touches_a_real_config(tmp_path):
    keep = tmp_path / "config.json"
    keep.write_text('{"mine": true}')
    subprocess.run([sys.executable, str(ROOT / "ch04_python/main.py")], check=True, cwd=tmp_path, capture_output=True)
    assert keep.read_text() == '{"mine": true}'          # survives byte for byte


def test_ch04_boundaries():
    import pytest
    t = load("ch04_python/app/tools.py")
    assert t.shipping_cost(49.99) == 5.0 and t.shipping_cost(50) == 0.0 and t.shipping_cost(50.01) == 0.0
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            t.ChatMemory(limit=bad)
    m = t.ChatMemory(limit=1); m.add("user", "a"); m.add("user", "b")
    assert m.messages == [{"role": "user", "content": "b"}]


class _FakeResp:
    def __init__(self, data, status=200): self.data, self.status = data, status
    def raise_for_status(self):
        import requests
        if self.status >= 400: raise requests.HTTPError(f"{self.status}")
    def json(self): return self.data


class _FakeSession:
    def __init__(self, pages): self.pages, self.calls = pages, 0
    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.pages[params["page"] - 1]


def test_ch06_api_without_network_and_cleaning():
    import pytest, requests
    m = load("ch06_data_apis/github_repos.py")
    page1 = [{"name": f"r{i}", "stargazers_count": i} for i in range(100)]
    sess = _FakeSession([_FakeResp(page1), _FakeResp([{"name": "big", "stargazers_count": 999}])])
    df = m.top_repos(m.fetch_repos("x", session=sess))
    assert sess.calls == 2 and df.iloc[0]["name"] == "big"            # pagination works
    assert list(m.top_repos([]).columns) == ["name", "stargazers_count"]   # empty list is safe
    with pytest.raises(requests.HTTPError):
        m.fetch_repos("x", session=_FakeSession([_FakeResp({"message": "Not Found"}, 404)]))
    runpy.run_path(str(ROOT / "ch06_data_apis/sales_clean.py"))


def test_ch07_cosine():
    m = load("ch07_math/cosine.py")
    assert round(m.cosine([1, 0], [0, 1]), 3) == 0 and m.cosine([1, 2], [2, 4]) > 0.999


def test_ch09_spam_no_leakage():
    m = load("ch09_classic_ml/spam.py")
    vec, model, (X_tr, X_te) = m.train()
    assert not {m.norm(t) for t in X_tr} & {m.norm(t) for t in X_te}
    assert model.predict(vec.transform(["Claim your free prize now"]))[0] == 1


def test_ch10_pytorch_learns_line():
    import pytest
    torch = pytest.importorskip("torch")   # optional: requirements-ml.txt
    model = load("ch10_pytorch/tiny_net.py").train(epochs=400)
    assert abs(model(torch.tensor([[3.0]])).item() - 7) < 0.6


def test_ch16_search():
    res = load("ch16_embeddings/semantic_search.py").search("refunds paid when")
    assert "Refunds" in res[0][0]


def test_ch24_extract_invoice():
    m = load("ch24_llm_apis/extract_invoice.py")
    inv = m.extract("From: Bright Office Supplies,\nTotal: $1,240.50\nDue: 2027-02-15")
    assert inv.total == 1240.5 and inv.vendor == "Bright Office Supplies" and str(inv.due_date) == "2027-02-15"
    for bad in ("[]", "null", '{"vendor": "X", "total": -5, "currency": "USD"}',
                '{"vendor": "X", "total": 10, "currency": "XYZ"}', '{"vendor": "X", "total": "NaN", "currency": "USD"}'):
        assert m.parse(bad) is None                    # rejected, never a crash


def test_llm_test_mode_ignores_env_files(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=dummy-key\nANTHROPIC_API_KEY=dummy\n")
    code = "import sys; sys.path.insert(0, %r); import common.llm as l; print(l.mode())" % str(ROOT)
    env = {**os.environ, "COMPANION_TEST_MODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "mock"


def test_llm_request_never_sends_rejected_sampling(monkeypatch):
    """Claude Sonnet 5.5 returns HTTP 400 for temperature/top_p/top_k: check the exact request we send."""
    import types
    import common.llm as llm
    sent = {}

    class FakeMessages:
        def create(self, **kw):
            sent.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="ok")], stop_reason="end_turn")
    monkeypatch.setattr(llm, "mode", lambda: "anthropic")
    monkeypatch.setattr(llm, "get_client", lambda: types.SimpleNamespace(messages=FakeMessages()))
    assert llm.chat("hi", temperature=0) == "ok"
    assert not {"temperature", "top_p", "top_k"} & set(sent)
    monkeypatch.setattr(llm, "ANTHROPIC_SAMPLING", True)       # opt-in for models whose docs allow it
    llm.chat("hi", temperature=0)
    assert sent["temperature"] == 0


def test_llm_openai_mode_uses_a_real_adapter_and_keeps_keys_apart(monkeypatch):
    import types
    import common.llm as llm
    made = []

    class FakeOpenAI:
        def __init__(self, **kw):
            made.append(kw)
            msg = types.SimpleNamespace(content="real answer", tool_calls=None)
            resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                         usage=types.SimpleNamespace(prompt_tokens=3, completion_tokens=2))
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **a: resp))
    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-looking")
    monkeypatch.setattr(llm, "mode", lambda: "local")
    assert llm.text_of(llm.get_client().messages.create(messages=[{"role": "user", "content": "x"}])) == "real answer"
    assert made[-1]["api_key"] != "sk-real-looking"               # the real key never goes to a local URL
    monkeypatch.setattr(llm, "mode", lambda: "openai")
    llm.get_client()
    assert made[-1]["api_key"] == "sk-real-looking"


def test_ch24_first_call_runs():
    subprocess.run([sys.executable, str(ROOT / "ch24_llm_apis/first_call.py")], check=True, cwd=ROOT, capture_output=True)


def test_ch25_rag_answers_with_source_and_refuses():
    rag = load("ch25_rag/rag.py")
    ans, hits = rag.ask("How many days a week is remote work allowed?")
    assert "p12" in ans
    ans2, _ = rag.ask("What is the stock price of the company?")
    assert "don't know" in ans2.lower()


def test_ch25_chroma_version(monkeypatch):
    import pytest
    pytest.importorskip("chromadb")
    m = load("ch25_rag/rag_chroma.py")
    class WordEF:   # tiny offline embedding function, so the test needs no download
        def __call__(self, input):
            vocab = ["leave", "paid", "expense", "claims", "remote", "work", "home", "canteen", "salary", "days"]
            return [[float(w in t.lower()) + 0.01 for w in vocab] for t in input]
        def name(self): return "word-test"
        def is_legacy(self): return False
    col = m.collection(embedding_function=WordEF())
    col = m.collection(embedding_function=WordEF())          # upsert twice: still 4 chunks
    assert col.count() == 4


def test_ch26_hybrid_finds_error_code():
    m = load("ch26_advanced_rag/hybrid.py")
    assert "E-4012" in m.hybrid_search("error e-4012 meaning")[0]


def test_ch28_eval_metrics():
    m = load("ch28_rag_eval/eval_rag.py")
    report = m.run()
    assert report["hit@3"] >= 0.66 and report["MRR@3"] > 0.5 and report["refusal_accuracy"] == 1
    assert m.retrieval_scores(["a", "x", "y"], ["a", "b"]) == {"hit": 1, "recall": 0.5, "rr": 1.0}
    assert m.retrieval_scores(["x", "y", "z", "a"], ["a"])["rr"] == 0           # outside top 3 scores zero
    assert m.answer_score("You get 120 days", "20 days") == 1                     # no substring false match
    assert m.answer_score("You get 20 days of leave", "20 days") == 5


def test_ch29_tool_loop():
    m = load("ch29_tool_calling/agent_loop.py")
    assert "shipped" in m.run("Where is my order A-10293?")
    assert "not found" in m.run("Where is my order B-99999?").lower()
    assert "unknown tool" in m.call_tool("delete_everything", {})["error"].lower()
    assert "exactly one" in m.call_tool("get_order_status", {"order_id": "A-1", "x": 1})["error"]
    assert "look like" in m.call_tool("get_order_status", {"order_id": "DROP TABLE"})["error"]


def test_ch30_mcp_tools():
    m = load("ch30_mcp_server/server.py")
    m.add_note("RAG", "retrieval augmented generation")
    assert m.search_notes("retrieval") == ["RAG"] and "retrieval" in m.read_note("RAG")


def test_ch31_skill_script():
    from datetime import date
    m = load("ch31_skill/skills/weekly-report/scripts/stats.py")
    out = m.stats(ROOT / "ch31_skill/skills/weekly-report/tasks.csv", date(2027, 1, 4))
    # "Add CSV export" was opened last week and closed this week: it counts as closed, not opened
    assert "2 tasks closed" in out and "2 opened" in out and "3.5 days" in out and "2 still open" in out
    head = (ROOT / "ch31_skill/skills/weekly-report/SKILL.md").read_text().split("---")[1]
    assert "name:" in head and "description:" in head


def test_ch33_webhook_signature_idempotency_and_crash_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBHOOK_DB", str(tmp_path / "e.db"))
    from fastapi.testclient import TestClient
    m = load("ch33_reliable_automation/webhook_app.py")
    client = TestClient(m.app, raise_server_exceptions=False)
    secret = os.environ["WEBHOOK_SECRET"].encode()
    def post(event):
        body = json.dumps(event).encode()
        return client.post("/webhook", content=body, headers={"x-signature": hmac.new(secret, body, hashlib.sha256).hexdigest()})
    body = json.dumps({"id": "evt_1"}).encode()
    assert client.post("/webhook", content=body, headers={"x-signature": "bad"}).status_code == 401
    assert post({"id": "evt_1", "type": "order.created"}).json()["status"] == "processed"
    assert post({"id": "evt_1", "type": "order.created"}).json()["status"] == "duplicate-skip"
    assert post(["not", "an", "object"]).status_code == 400
    # processing fails once: 500, then the redelivery is processed (not skipped), and the effect happens once
    real = m.process
    monkeypatch.setattr(m, "process", lambda e: (_ for _ in ()).throw(RuntimeError("crash")))
    assert post({"id": "evt_2", "type": "x"}).status_code == 500
    monkeypatch.setattr(m, "process", real)
    assert post({"id": "evt_2", "type": "x"}).json()["status"] == "processed"
    assert post({"id": "evt_2", "type": "x"}).json()["status"] == "duplicate-skip"
    assert list(m.SIDE_EFFECTS).count("evt_2") == 1


def test_ch33_webhook_needs_a_real_secret(monkeypatch):
    import pytest
    m = load("ch33_reliable_automation/webhook_app.py")
    monkeypatch.delenv("WEBHOOK_SECRET", raising=False); monkeypatch.delenv("WEBHOOK_DEMO", raising=False)
    with pytest.raises(RuntimeError):
        m.secret()


def test_ch37_langgraph_approve_reject_escalate(monkeypatch):
    from langgraph.types import Command
    m = load("ch37_langgraph_agent/support_graph.py")
    app = m.build()
    first = app.invoke({"email": "Hi, where can I download my receipt?"}, {"configurable": {"thread_id": "t1"}})
    assert "__interrupt__" in first and m.OUTBOX == []
    app.invoke(Command(resume="approve"), {"configurable": {"thread_id": "t1"}})
    assert len(m.OUTBOX) == 1
    app.invoke({"email": "Hi, where can I download my receipt?"}, {"configurable": {"thread_id": "t2"}})
    app.invoke(Command(resume="reject"), {"configurable": {"thread_id": "t2"}})
    assert len(m.OUTBOX) == 1 and len(m.TICKETS) == 1                    # rejected drafts escalate
    out = app.invoke({"email": "Where is my refund?"}, {"configurable": {"thread_id": "t3"}})
    assert "__interrupt__" not in out and len(m.TICKETS) == 2             # complex: straight to a human
    for weird in ("not simple", "SIMPLE!!", ""):
        monkeypatch.setattr(m, "chat", lambda *a, **k: weird)
        assert m.llm_classify("x") == "complex"                           # unknown output escalates


def test_ch41_evals():
    rows = load("ch41_evals/run_evals.py").run()
    assert all(r["short_enough"] for r in rows) and all(1 <= r["tone"] <= 5 for r in rows)


def test_ch42_trace_has_children_and_redacts():
    m = load("ch42_tracing/tracing.py")
    m.answer_question("my email is ana@example.com")
    root = [s for s in m.TRACE if s["parent"] is None][0]
    assert sum(s["parent"] == root["id"] for s in m.TRACE) == 2
    assert all("ana@example.com" not in s["input"] for s in m.TRACE)


def test_ch48_api():
    from fastapi.testclient import TestClient
    c = TestClient(load("ch48_deploy/main.py").app)
    assert c.get("/health").json() == {"ok": True}
    r = c.post("/ask", json={"question": "How many paid leave days do I get?"}).json()
    assert "p4" in r["answer"] and r["sources"]
    assert c.post("/ask", json={"question": "x" * 3000}).status_code == 400


def test_c1_permissions():
    m = load("capstones/c1_knowledge_assistant/retrieval.py")
    assert all(c["tenant"] == "acme" for c in m.search("leave", "acme", ["staff"]))
    assert not any("budget" in c["text"] for c in m.search("budget", "acme", ["staff"]))
    assert any("budget" in c["text"] for c in m.search("budget", "acme", ["finance"]))


def test_c2_idempotent_pipeline():
    m = load("capstones/c2_ai_operations/pipeline.py")
    con = m.db()
    text = "From: Bright Office Supplies,\nTotal: $1,240.50\nDue: 2027-02-15"
    assert m.handle_event(con, "e1", "4411", text) == "approved"
    assert m.handle_event(con, "e1", "4411", text) == "duplicate-skip"
    assert m.handle_event(con, "e2", "77", "From: Unknown Ltd,\nTotal: $10") == "needs_review"
    assert m.handle_event(con, "e3", "78", "nothing useful here") == "needs_review"      # failed extraction
    assert con.execute("SELECT COUNT(*) FROM invoices").fetchone()[0] == 2


def test_c3_policies():
    import threading
    m = load("capstones/c3_support_agent/policy_tools.py")
    s, op, yes = m.Session("c1"), m.new_operation_id, (lambda r: True)
    assert "does not belong" in m.issue_refund("A-1002", 500, "x", session=s, operation_id=op())["error"]
    for bad in (0, -100, 10.5, float("nan"), True):
        assert "positive whole" in m.issue_refund("A-1001", bad, "x", session=s, operation_id=op())["error"]
    o = op()
    assert m.issue_refund("A-1001", 80_00, "x", session=s, operation_id=o)["status"] == "needs_approval"
    assert m.issue_refund("A-1001", 80_00, "x", session=s, operation_id=o, approve=lambda r: False)["status"] == "declined_by_staff"
    assert m.issue_refund("A-1001", 80_00, "x", session=s, operation_id=o, approve=yes)["status"] == "refunded"
    assert m.issue_refund("A-1001", 80_00, "x", session=s, operation_id=o, approve=yes)["repeat"]   # retry: once
    assert len(m.REFUNDS) == 1
    # split refunds cannot exceed the order: 80 + 30 > 120 is refused
    assert "still refundable" in m.issue_refund("A-1001", 50_00, "x", session=s, operation_id=op(), approve=yes)["error"]
    # two DIFFERENT requests for the same amount are two refunds
    assert m.issue_refund("A-1001", 10_00, "x", session=s, operation_id=op(), approve=yes)["status"] == "refunded"
    assert m.issue_refund("A-1001", 10_00, "x", session=s, operation_id=op(), approve=yes)["status"] == "refunded"
    assert m.refunded_cents("A-1001") == 100_00
    # small refunds that add up past the limit still need approval (fresh order state)
    m.REFUNDS.clear()
    for _ in range(2):
        assert m.issue_refund("A-1001", 25_00, "x", session=s, operation_id=op())["status"] == "refunded"
    assert m.issue_refund("A-1001", 1_00, "x", session=s, operation_id=op())["status"] == "needs_approval"
    # concurrency: 10 threads race to refund the remaining amount; only what is left can be paid
    m.REFUNDS.clear()
    threads = [threading.Thread(target=m.issue_refund, args=("A-1001", 30_00, "x"),
                                kwargs=dict(session=s, operation_id=op(), approve=yes)) for _ in range(10)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert m.refunded_cents("A-1001") <= 120_00


def test_c4_research_report():
    m = load("capstones/c4_research_system/orchestrator.py")
    report = asyncio.run(m.run("e-bikes"))
    assert report.count("\n- ") == 3 and "UNVERIFIED" not in report and "https://example.com/" in report
    assert asyncio.run(m.search("q")) == asyncio.run(m.search("q"))              # stable URLs
    src = {"url": "https://example.com/1", "text": "Sales of cargo bikes doubled in Germany."}
    assert not m.supported("Prices fell sharply in Japan (https://example.com/9)", src)   # unrelated claim fails


def test_c5_routing_defaults_to_local(monkeypatch):
    monkeypatch.setenv("GATEWAY_KEYS", "k1:engineering")
    m = load("capstones/c5_private_ai_platform/gateway.py")
    assert m.route("Summarise this client contract", "engineering", True, "public") == "local"
    assert m.route("Explain quicksort", "engineering", True, "public") == "cloud"
    assert m.route("Explain quicksort", "engineering", True) == "local"            # unclassified stays local
    assert m.route("Explain quicksort", "marketing", True, "public") == "local"
    assert m.route("Jane Doe has asthma, summarise her notes", "engineering", True, "public") == "local"
    assert "team-dev-key" not in m.API_KEYS                                         # no default key
    from fastapi.testclient import TestClient
    c = TestClient(m.app)
    c.post("/v1/complete", json={"prompt": "Patient Jane, asthma", "hard_task": True}, headers={"x-api-key": "k1"})
    assert all(target == "local" for target, _ in m.SENT)                          # nothing sensitive left
