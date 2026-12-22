#!/bin/bash
# READ-ONLY inspection of the BGU evaluation environment for the JSONSchemaBench evaluation. Creates, installs, downloads and modifies nothing; run it inside the evaluation venv
# (source ~/.venvs/benchson-eval/bin/activate) on a login or CPU node. Prints PASS/FAIL lines; the sha256 values are those of lm-eval v0.4.10 (the PyPI wheel and the git tag agree).
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python - <<'PYEOF'
import hashlib, importlib, importlib.metadata as m, os, sys
want = {"jsonschema_bench_easy.yaml": "c0c4edae633758a5a44aa9d84e7106082c1bd37b7fa92c2b033951eabae11b60",
        "jsonschema_bench_medium.yaml": "2e19fa9f0d9fb7215f5bb4269079c20223cce05d24fd926c49b22d96ab0ff49d",
        "jsonschema_bench_hard.yaml": "950778813bd6de61cb86157d0d760138dbbcf19869b541d1e3a3340b0e4b1d90",
        "metrics.py": "7ca20576cbe480a2f30aca1837d6ed22a45eb2609dbfa21137089ea05bc35534"}
ok = True
def line(good, text):
    global ok
    ok = ok and good
    print(("PASS " if good else "FAIL ") + text)
v = m.version("lm_eval"); line(v == "0.4.10", f"lm_eval version {v} (expected 0.4.10)")
lm = importlib.util.find_spec("lm_eval"); base = os.path.join(os.path.dirname(lm.origin), "tasks", "jsonschema_bench")
line(os.path.isdir(base), f"task directory present: {base}")
for n, h in want.items():
    p = os.path.join(base, n)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
    line(got == h, f"{n} sha256 {'matches upstream v0.4.10' if got == h else 'DIFFERS: ' + str(got)}")
d = os.path.join(os.path.dirname(lm.origin), "defaults.py")
dh = hashlib.sha256(open(d, "rb").read()).hexdigest() if os.path.isfile(d) else None
line(dh == "e77dd772b5a15aa0e6288d8ee2dd580144d15009840fb51338c9bf5841d29d81", f"lm_eval/defaults.py (implicit generation defaults: 256 tokens, until \\n\\n) sha256 {dh}")
for p in ("jsonschema", "datasets", "pyarrow", "pyyaml", "transformers", "torch", "peft", "accelerate"):
    try: print("INFO", p, m.version(p))
    except m.PackageNotFoundError: print("FAIL" if p in ("jsonschema", "pyarrow", "pyyaml") else "INFO", p, "NOT INSTALLED"); ok = ok and p not in ("jsonschema", "pyarrow", "pyyaml")
print("INFO optional jsonschema format libraries (each one enables a format check inside schema_compliance):")
for p in ("rfc3339-validator", "rfc3987", "rfc3986-validator", "idna", "jsonpointer", "uri-template", "webcolors", "isoduration", "fqdn"):
    try: print("INFO  ", p, m.version(p))
    except m.PackageNotFoundError: print("INFO  ", p, "NOT INSTALLED")
import jsonschema
names = sorted(jsonschema.FormatChecker().checkers.keys())
print("INFO formats actually checked here:", " ".join(names))
print("INFO format inventory sha256:", hashlib.sha256(__import__("json").dumps(names, sort_keys=True, ensure_ascii=True).encode()).hexdigest())
print("RESULT", "ALL PASS" if ok else "SOME CHECKS FAILED")
PYEOF
echo "--- chat template / tokenizer of the pinned snapshot (read only)"
S="${SNAPSHOT_DIR:-$HOME/.cache/huggingface/hub/models--ibm-granite--granite-4.1-3b/snapshots/c0650403e44e78ec0262dab1c90914c65b196c4e}"
ls "$S" && sha256sum "$S/tokenizer.json" "$S/tokenizer_config.json" "$S/config.json" && grep -o '"max_position_embeddings": *[0-9]*' "$S/config.json"
echo "--- memory and GPU of this node (informational)"; free -g | head -2; nvidia-smi -L 2>/dev/null || echo "no GPU on this node"
