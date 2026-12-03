"""Entry point that runs EXACTLY `python -m lm_eval <args>` (via runpy, same arguments, same code path) after installing a pass-through counter on PEFT's aLoRA variant.
The counter only increments a dictionary per call, keyed by (prefill | decode, the offsets PEFT passed, the batch rows B, the padded length T); it never changes an argument or a result. At exit it writes the counters to the file named
by $R2_EVAL_OBSERVER_JSON (exclusive create). Needs torch + peft + lm-eval (the BGU evaluation environment). Used only by run_eval_r2.py."""
import json
import os
import runpy
import sys

COUNTS = {}
STATE = {"installed": False}


def install():
    from peft.tuners.lora.variants import ALoraLinearVariant
    orig = ALoraLinearVariant.forward

    def wrapped(module, active_adapter, x, result, **kwargs):
        offs = kwargs.get("alora_offsets")
        T = int(result.shape[1]) if result.dim() == 3 else 1
        key = ("prefill" if T > 1 else "decode", None if offs is None else tuple(int(o) for o in offs), int(result.shape[0]), T)
        COUNTS[key] = COUNTS.get(key, 0) + 1
        return orig(module, active_adapter, x, result, **kwargs)

    ALoraLinearVariant.forward = staticmethod(wrapped)
    STATE["installed"] = True


def dump(path):
    import peft
    rec = {"installed": STATE["installed"], "peft_version": peft.__version__, "calls": [{"phase": k[0], "offsets": None if k[1] is None else list(k[1]), "B": k[2], "T": k[3], "n": n} for k, n in sorted(COUNTS.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][3], str(kv[0][1])))]}
    with open(path, "x") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write("\n")


def main():
    path = os.environ.get("R2_EVAL_OBSERVER_JSON")
    if not path or os.path.exists(path):
        raise SystemExit("R2_EVAL_OBSERVER_JSON must name a new file")
    install()
    sys.argv = ["lm_eval"] + sys.argv[1:]
    try:
        runpy.run_module("lm_eval", run_name="__main__", alter_sys=True)
    finally:
        dump(path)


if __name__ == "__main__":
    main()
