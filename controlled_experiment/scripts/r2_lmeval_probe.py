#!/usr/bin/env python3
"""R2 minimal lm-eval ACTIVATION PROBE (BGU, one GPU, evaluation environment with lm-eval 0.4.10 + peft 0.19.1). An engineering check, NOT an evaluation result.

Question it answers: when the REAL evaluation pipeline (lm_eval.simple_evaluate, model `hf`, `peft=<adapter>`, chat template applied, greedy generate_until, batch size 1) runs the aLoRA adapter saved by the
R2 smoke, does PEFT's aLoRA code actually run, with the right offsets, on the prefill and on every decode step? It wraps PEFT's ALoraLinearVariant.forward with a pass-through recorder (it changes no
output) and evaluates 2 documents of ONE tier task from the derived TEST-only task directory (built by the existing eval_r0_plan.derive_task_dir from the published test files, nothing patched by hand).
  adapter run: every document must show one prefill pass whose length equals the tokenized chat prompt and whose offsets are [3] (the prompt ends with the invocation sequence), and decode passes
               (length 1) that also carry offsets [3]; all 280 adapted modules must run the variant in every pass.
  base run:    the same documents without `peft=` must never reach the aLoRA variant (the negative control).
Deviations from the real evaluation, all intended: --limit 2 documents, max_gen_toks=32 (the real runs use 2048), one task. Scores are NOT recorded as results.
Writes <out-dir>/lmeval_probe.json (exclusive create). Exit code 0 = PASS, 2 = FAIL, 3 = refused.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402

TASK = "benchson_create_Glaiveai2K"
LIMIT = 2
MAX_GEN = 32
INV_TEXT = "<|start_of_role|>assistant<|end_of_role|>"
N_MODULES = S.N_ADAPTED_MODULES


class Rec:
    calls = []


def install_recorder():
    from peft.tuners.lora.variants import ALoraLinearVariant
    if getattr(ALoraLinearVariant, "_r2_probe_wrapped", False):
        return
    orig = ALoraLinearVariant.forward

    def wrapped(module, active_adapter, x, result, **kwargs):
        offs = kwargs.get("alora_offsets")
        Rec.calls.append((int(result.shape[0]), int(result.shape[1]) if result.dim() == 3 else 1, None if offs is None else list(offs)))
        return orig(module, active_adapter, x, result, **kwargs)

    ALoraLinearVariant.forward = staticmethod(wrapped)
    ALoraLinearVariant._r2_probe_wrapped = True


def forwards(calls, n_modules=N_MODULES):
    """Splits the recorded variant calls into forward passes of n_modules calls each. Returns (passes, problems)."""
    probs, out = [], []
    if len(calls) % n_modules:
        probs.append(f"{len(calls)} variant calls is not a multiple of {n_modules}")
    for i in range(0, len(calls) - len(calls) % n_modules, n_modules):
        blk = calls[i:i + n_modules]
        if len({(c[0], c[1], repr(c[2])) for c in blk}) != 1:
            probs.append(f"pass {i // n_modules}: the {n_modules} modules did not see identical batch/length/offsets")
        out.append({"B": blk[0][0], "T": blk[0][1], "offsets": blk[0][2]})
    return out, probs


def context_of(sample):
    a = sample.get("arguments")
    if isinstance(a, dict) and a:
        first = next(iter(a.values()))
        if isinstance(first, dict):
            return first.get("arg_0")
        if isinstance(first, (list, tuple)) and first:
            return first[0]
    if isinstance(a, (list, tuple)) and a:
        first = a[0]
        return first[0] if isinstance(first, (list, tuple)) and first else None
    return None


def run_once(lm_eval, tm, snapshot_id, adapter_dir, gen_kwargs):
    Rec.calls = []
    margs = f"pretrained={P.MODEL},revision={P.REVISION}" + (f",peft={adapter_dir}" if adapter_dir else "")
    res = lm_eval.simple_evaluate(model="hf", model_args=margs, tasks=[TASK], limit=LIMIT, apply_chat_template=True, batch_size=1, device="cuda:0", task_manager=tm, log_samples=True,
                                  gen_kwargs=gen_kwargs, random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
    return res, list(Rec.calls), margs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--adapter-dir", required=True, help="the adapter saved by the R2 smoke run (read only)")
    ap.add_argument("--out-dir", required=True, help="a NEW directory inside the R2 smoke run directory")
    a = ap.parse_args(argv)
    out_dir = os.path.abspath(a.out_dir)
    ref = []
    if os.path.exists(out_dir):
        ref.append(f"output directory already exists: {out_dir}")
    if f"{os.sep}{S.SMOKE_OUT_DIRNAME}{os.sep}" not in out_dir + os.sep:
        ref.append(f"the probe output must live under a {S.SMOKE_OUT_DIRNAME} directory")
    cfgp = os.path.join(a.adapter_dir, "adapter_config.json")
    if not (os.path.isfile(cfgp) and os.path.isfile(os.path.join(a.adapter_dir, "adapter_model.safetensors"))):
        ref.append(f"adapter files not found in {a.adapter_dir}")
    else:
        with open(cfgp) as f:
            ref += S.saved_config_problems(json.load(f))
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        ref.append("HF_HUB_OFFLINE=1 is required")
    if ref:
        print("R2 LM-EVAL PROBE REFUSED:\n  " + "\n  ".join(ref), file=sys.stderr)
        return 3
    import lm_eval
    import peft
    import torch
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer
    versions = {"lm_eval": getattr(lm_eval, "__version__", None) or __import__("importlib.metadata", fromlist=["version"]).version("lm_eval"), "peft": peft.__version__, "torch": torch.__version__}
    snap = os.path.join(os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub"), "models--" + P.MODEL.replace("/", "--"), "snapshots", P.REVISION)
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    os.makedirs(out_dir)
    pub = os.path.join(a.repo, "data_published", "7962b0947f7d", "original_files")
    tasks_dir = os.path.join(out_dir, "tasks")
    table = E.derive_task_dir(os.path.join(a.repo, "lm_eval_tasks"), tasks_dir, {f: os.path.join(pub, f, "test.jsonl") for f in E.FAMILIES})
    tm = TaskManager(include_path=tasks_dir)
    install_recorder()
    gen_kwargs = f"max_gen_toks={MAX_GEN}"
    res_a, calls_a, margs_a = run_once(lm_eval, tm, snap, a.adapter_dir, gen_kwargs)
    res_b, calls_b, margs_b = run_once(lm_eval, tm, snap, None, gen_kwargs)
    passes, fprobs = forwards(calls_a)
    samples = res_a["samples"][TASK]
    ctxs = [context_of(s) for s in samples]
    prefill = [p for p in passes if p["T"] > 1]
    decode = [p for p in passes if p["T"] == 1]
    rows = []
    for i, p in enumerate(prefill):
        ctx = ctxs[i] if i < len(ctxs) else None
        n_tok = len(tok(ctx)["input_ids"]) if isinstance(ctx, str) else None
        rows.append({"T": p["T"], "B": p["B"], "offsets": p["offsets"], "prompt_tokens": n_tok, "prompt_ends_with_invocation": bool(isinstance(ctx, str) and ctx.endswith(INV_TEXT))})
    summary = {"adapter": {"docs": len(samples), "prefill_records": len(prefill), "prefill": rows, "decode_passes": len(decode), "decode_calls_with_offset": sum(1 for p in decode if p["offsets"] is not None),
                           "decode_offsets_not_3": sum(1 for p in decode if p["offsets"] != [len(S.INVOCATION_IDS)]), "variant_calls": len(calls_a), "pass_structure_problems": fprobs},
               "base": {"variant_calls": len(calls_b)}}
    probs = S.probe_problems(summary) + fprobs
    for i, r in enumerate(rows):
        if r["prompt_tokens"] is None or not r["prompt_ends_with_invocation"]:
            probs.append(f"doc {i}: cannot confirm the prompt text (ends with the invocation: {r['prompt_ends_with_invocation']}, tokens: {r['prompt_tokens']})")
    if any(r["B"] != 1 for r in rows):
        probs.append("batch size was not 1")
    out = {"purpose": "R2 lm-eval aLoRA activation probe", "verdict": "PASS" if not probs else "FAIL", "problems": probs, "task": TASK, "limit": LIMIT, "gen_kwargs_override": gen_kwargs,
           "model_args_adapter": margs_a, "model_args_base_control": margs_b, "versions": versions, "adapter_config_sha256": hashlib.sha256(open(cfgp, "rb").read()).hexdigest(),
           "summary": summary, "derived_task_dir_files": len(table), "outputs_adapter": [s.get("resps") for s in samples][:LIMIT], "outputs_base": [s.get("resps") for s in res_b["samples"][TASK]][:LIMIT],
           "note": "engineering probe; scores are not results (2 documents, 32 new tokens)"}
    with open(os.path.join(out_dir, "lmeval_probe.json"), "x") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    print(("PASS" if not probs else "FAIL") + " lm-eval aLoRA activation probe: " + json.dumps(summary["adapter"], default=str)[:600] + (" ; " + "; ".join(probs[:5]) if probs else ""))
    return 0 if not probs else 2


if __name__ == "__main__":
    sys.exit(main())
