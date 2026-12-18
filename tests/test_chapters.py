"""Runs every chapter example in mock mode: python -m pytest -q"""
import asyncio, hashlib, hmac, importlib, json, os, runpy, subprocess, sys, pathlib
ROOT = pathlib.Path(__file__).parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem + "_mod", ROOT / path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def test_ch04_main_runs():
    subprocess.run([sys.executable, str(ROOT / "ch04_python/main.py")], check=True, cwd=ROOT, capture_output=True)


def test_ch06_offline_fallback_and_cleaning():
    m = load("ch06_data_apis/github_repos.py")
    assert list(m.top_repos("ollama").columns) == ["name", "stargazers_count"]
    runpy.run_path(str(ROOT / "ch06_data_apis/sales_clean.py"))


def test_ch07_cosine():
    m = load("ch07_math/cosine.py")
    assert round(m.cosine([1, 0], [0, 1]), 3) == 0 and m.cosine([1, 2], [2, 4]) > 0.999


def test_ch09_spam():
    vec, model = load("ch09_classic_ml/spam.py").train()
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
    inv = load("ch24_llm_apis/extract_invoice.py").extract("From: Bright Office Supplies,\nTotal: $1,240.50\nDue: 2027-02-15")
    assert inv.total == 1240.5 and inv.vendor == "Bright Office Supplies"


def test_ch24_first_call_runs():
    subprocess.run([sys.executable, str(ROOT / "ch24_llm_apis/first_call.py")], check=True, cwd=ROOT, capture_output=True)


def test_ch25_rag_answers_with_source_and_refuses():
    rag = load("ch25_rag/rag.py")
    ans, hits = rag.ask("How many days a week is remote work allowed?")
    assert "p12" in ans
    ans2, _ = rag.ask("What is the stock price of the company?")
    assert "don't know" in ans2.lower()


def test_ch26_hybrid_finds_error_code():
    m = load("ch26_advanced_rag/hybrid.py")
    assert "E-4012" in m.hybrid_search("error e-4012 meaning")[0]


def test_ch28_eval_metrics():
    report = load("ch28_rag_eval/eval_rag.py").run()
    assert report["hit@3"] >= 0.75 and report["MRR"] > 0.5


def test_ch29_tool_loop():
    m = load("ch29_tool_calling/agent_loop.py")
    assert "shipped" in m.run("Where is my order A-10293?")
    assert "not found" in m.run("Where is my order B-99999?").lower()


def test_ch30_mcp_tools():
    m = load("ch30_mcp_server/server.py")
    m.add_note("RAG", "retrieval augmented generation")
    assert m.search_notes("retrieval") == ["RAG"] and "retrieval" in m.read_note("RAG")


def test_ch31_skill_script():
    m = load("ch31_skill/skills/weekly-report/scripts/stats.py")
    out = m.stats(ROOT / "ch31_skill/skills/weekly-report/tasks.csv")
    assert "2 tasks closed" in out and "3.5 days" in out
    head = (ROOT / "ch31_skill/skills/weekly-report/SKILL.md").read_text().split("---")[1]
    assert "name:" in head and "description:" in head


def test_ch33_webhook_signature_and_idempotency(tmp_path):
    os.environ["WEBHOOK_DB"] = str(tmp_path / "e.db")
    from fastapi.testclient import TestClient
    m = load("ch33_reliable_automation/webhook_app.py")
    client = TestClient(m.app)
    body = json.dumps({"id": "evt_1", "type": "order.created"}).encode()
    sig = hmac.new(b"dev-secret", body, hashlib.sha256).hexdigest()
    assert client.post("/webhook", content=body, headers={"x-signature": "bad"}).status_code == 401
    assert client.post("/webhook", content=body, headers={"x-signature": sig}).json()["status"] == "processed"
    assert client.post("/webhook", content=body, headers={"x-signature": sig}).json()["status"] == "duplicate-skip"


def test_ch37_langgraph_interrupt_and_resume():
    from langgraph.types import Command
    m = load("ch37_langgraph_agent/support_graph.py")
    app = m.build(); cfg = {"configurable": {"thread_id": "t1"}}
    first = app.invoke({"email": "Where is my receipt?"}, cfg)
    assert "__interrupt__" in first and m.OUTBOX == []
    app.invoke(Command(resume="approve"), cfg)
    assert len(m.OUTBOX) == 1


def test_ch41_evals():
    rows = load("ch41_evals/run_evals.py").run()
    assert all(r["short_enough"] for r in rows) and all(1 <= r["tone"] <= 5 for r in rows)


def test_ch42_trace_has_children():
    m = load("ch42_tracing/tracing.py")
    m.answer_question("x")
    root = [s for s in m.TRACE if s["parent"] is None][0]
    assert sum(s["parent"] == root["id"] for s in m.TRACE) == 2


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
    assert con.execute("SELECT COUNT(*) FROM invoices").fetchone()[0] == 2


def test_c3_policies():
    m = load("capstones/c3_support_agent/policy_tools.py")
    s = m.Session("c1")
    assert "does not belong" in m.issue_refund("A-1002", 5, "x", session=s)["error"]
    assert m.issue_refund("A-1001", 80, "x", session=s)["status"] == "needs_approval"
    assert m.issue_refund("A-1001", 80, "x", session=s, approve=lambda r: False)["status"] == "declined_by_staff"
    assert m.issue_refund("A-1001", 80, "x", session=s, approve=lambda r: True)["status"] == "refunded"
    m.issue_refund("A-1001", 80, "x", session=s, approve=lambda r: True)
    assert len(m.REFUNDS) == 1          # idempotent


def test_c4_research_report():
    report = asyncio.run(load("capstones/c4_research_system/orchestrator.py").run("e-bikes"))
    assert report.count("\n- ") == 3 and "UNVERIFIED" not in report and "https://example.com/" in report


def test_c5_routing():
    m = load("capstones/c5_private_ai_platform/gateway.py")
    assert m.route("Summarise this client contract", "engineering", True) == "local"
    assert m.route("Explain quicksort", "engineering", True) == "cloud"
    assert m.route("Explain quicksort", "marketing", True) == "local"
