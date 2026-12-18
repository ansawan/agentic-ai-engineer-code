import os, sys, pathlib
ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
for sub in ["ch25_rag", "ch24_llm_apis"]:
    sys.path.insert(0, str(ROOT / sub))
# Tests are free, offline and repeatable: test mode is set BEFORE common/llm.py is imported,
# so no .env file is read and only the mock backend can be used.
os.environ["COMPANION_TEST_MODE"] = "1"
os.environ["WEBHOOK_SECRET"] = "test-secret"
for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LOCAL_BASE_URL", "LLM_MODE", "LLM_BASE_URL"):
    os.environ.pop(k, None)
