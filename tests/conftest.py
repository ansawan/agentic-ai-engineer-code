import os, sys, pathlib
ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
for sub in ["ch25_rag", "ch24_llm_apis"]:
    sys.path.insert(0, str(ROOT / sub))
# Force mock mode in tests so they are free, offline and repeatable
for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL"):
    os.environ.pop(k, None)
