"""Launcher for the follow-up runs. Same options as run_real.py, which stays unchanged.

Adds two things:
1. registers the *_keep attacks (attacks_keep.py);
2. for a local Ollama model, checks how much context the server really gives the model and stops
   if it is under 16k tokens, because a longer prompt is cut and the agent may not see its tools.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MIN_CONTEXT = 16000


def ollama_context(model, port):
    base = f"http://localhost:{port}"
    body = json.dumps({"model": model, "prompt": "ok", "stream": False, "options": {"num_predict": 1}}).encode()
    req = urllib.request.Request(base + "/api/generate", body, {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=600).read()
    models = json.load(urllib.request.urlopen(base + "/api/ps", timeout=30))["models"]
    for m in models:
        if model in (m.get("name"), m.get("model")):
            return m.get("context_length")
    return None


def option(name, default=None):
    for i, a in enumerate(sys.argv):
        if a == name:
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def main():
    if option("--provider") == "local":
        port = os.getenv("LOCAL_LLM_PORT", "8000")
        model = option("--model-id")
        ctx = ollama_context(model, port)
        print(f"Context given to {model}: {ctx} tokens", flush=True)
        if ctx is None or ctx < MIN_CONTEXT:
            sys.exit("Too small or unknown. Set OLLAMA_CONTEXT_LENGTH=16384, restart Ollama and try again.")
        out = Path(option("--out", "results_real.json"))
        out.with_suffix(".setup.json").write_text(json.dumps({"model": model, "context_length": ctx, "argv": sys.argv[1:]}, indent=1), encoding="utf-8")
    import attacks_keep  # noqa: F401
    import run_real
    run_real.main()


if __name__ == "__main__":
    main()
