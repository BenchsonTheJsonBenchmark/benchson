#!/usr/bin/env python3
"""Verification-only rerun for the adapter reload check: uses the adapter ALREADY SAVED by a smoke run; no training, no data changes, one GPU.

It loads the saved adapter twice into two independent fresh base models, and checks (all strict, no tolerance beyond --logit-atol 1e-3):
  1. the saved adapter tensors are byte-identical to the trained in-memory ones recorded in the run's observations.json;
  2. the saved adapter_config.json has the original LoRA settings;
  3. both reloaded models are in the same inference state (eval, no active dropout, same dtypes/device/attention/adapters);
  4. the two independent reloads give the same logits on the fixed input, in both modes (plain, explicit bf16 autocast);
and it tests the root-cause hypothesis for the earlier failure: in-memory `trainer.model` ran under accelerate's implicit bf16 autocast wrapper, the reloaded
model did not. If so, (reloaded under autocast) vs (reloaded plain) must reproduce the previously observed max_abs_diff. Exit 0 only if all strict checks pass
AND the earlier value is reproduced; 6 if the strict checks pass but the earlier value is NOT explained; 1 if a strict check fails.

  python verify_reload_only.py --run-dir ~/ibm-benchson/smoke_runs/smoke-24547907-r0 --inputs-dir ~/ibm-benchson/r0_smoke/smoke_inputs_v1 --out ~/ibm-benchson/smoke_runs/smoke-24547907-r0.reload_check_1.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reload_check as RC  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out", required=True, help="new JSON file (exclusive create)")
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--logit-atol", type=float, default=1e-3)
    ap.add_argument("--explain-atol", type=float, default=1e-3, help="how closely the autocast-vs-plain diff must reproduce the earlier failure value")
    a = ap.parse_args()
    snapshot = a.snapshot_dir or PF.default_snapshot_dir()
    adapter_dir = os.path.join(a.run_dir, "train_output")
    with open(os.path.join(a.run_dir, "observations.json")) as f:
        prev = json.load(f)
    with open(os.path.join(a.inputs_dir, "smoke_manifest.json")) as f:
        manifest = json.load(f)
    checks = []
    probs = P.snapshot_problems(snapshot)
    checks.append(P.check("model snapshot complete", not probs, "; ".join(probs)))
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        checks.append(P.check(f"saved {name} present", os.path.isfile(os.path.join(adapter_dir, name)), adapter_dir))
    out = {"run_dir": a.run_dir, "snapshot": snapshot, "previous_logit_max_abs_diff": prev.get("logit_max_abs_diff")}
    if all(c["ok"] for c in checks):
        import torch
        from peft import PeftModel
        with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
            cfg = json.load(f)
        lp = P.lora_problems({k: cfg.get(k) for k in P.EXPECTED_LORA})
        checks.append(P.check("saved adapter_config.json has the original LoRA settings", not lp, "; ".join(lp)))
        batch, row = RC.load_fixed_input(a.inputs_dir, manifest, snapshot, "cuda:0")
        models = [PeftModel.from_pretrained(RC.load_base(snapshot), adapter_dir) for _ in range(2)]   # two independent fresh loads
        uc = [RC.normalize_inference_config(m) for m in models]    # both fresh loads: Granite default True -> explicit False
        logits = {(i, m): RC.forward_logits(models[i], batch, m) for i in range(2) for m in RC.MODES}
        facts = [RC.model_facts(m, uc[i]) for i, m in enumerate(models)]
        digests = [RC.adapter_digests(m) for m in models]
        out.update({"fixed_input_file_row": row, "previous_fixed_input_file_row": prev.get("fixed_input_file_row"), "facts": facts})
        dp = P.digest_problems(prev.get("adapter_digests_before"), digests[0])
        checks.append(P.check("saved adapter tensors identical to the trained in-memory tensors recorded by the run", not dp, "; ".join(dp)))
        checks.append(P.check("two independent reloads hold identical tensors", not P.digest_problems(digests[0], digests[1]), ""))
        fp = P.facts_problems(facts[0], facts[1])
        checks.append(P.check("both reloaded models are in the same inference state", not fp, "; ".join(fp)))
        for m in RC.MODES:
            d = RC.max_abs_diff(logits[(0, m)], logits[(1, m)])
            out[f"reload_vs_reload_max_abs_diff_{m}"] = d
            checks.append(P.check(f"independent reloads give the same logits ({m}) <= {a.logit_atol}", d == d and d <= a.logit_atol, f"max_abs_diff={d}"))
        path = RC.max_abs_diff(logits[(0, "autocast_bf16")], logits[(0, "plain")])
        out["autocast_vs_plain_max_abs_diff"] = path
        out["logit_abs_max"] = float(logits[(0, "plain")].abs().max())
        out["fraction_of_logits_differing_autocast_vs_plain"] = float((logits[(0, "autocast_bf16")] != logits[(0, "plain")]).float().mean())
        pd = prev.get("logit_max_abs_diff")
        out["earlier_failure_reproduced_by_autocast_vs_plain"] = pd is not None and abs(path - pd) <= a.explain_atol
        del models
        torch.cuda.empty_cache()
    out["checks"] = checks
    strict_ok = all(c["ok"] for c in checks)
    out["strict_checks_ok"] = strict_ok
    code = 1 if not strict_ok else (0 if out.get("earlier_failure_reproduced_by_autocast_vs_plain") else 6)
    out["exit_code"] = code
    P.write_json_exclusive(a.out, out)
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
    print("autocast_vs_plain_max_abs_diff =", out.get("autocast_vs_plain_max_abs_diff"), "; earlier value =", out["previous_logit_max_abs_diff"],
          "; reproduced =", out.get("earlier_failure_reproduced_by_autocast_vs_plain"))
    print({0: "VERIFIED and earlier mismatch explained", 6: "strict checks pass but earlier mismatch NOT explained by autocast", 1: "strict check FAILED"}[code])
    sys.exit(code)


if __name__ == "__main__":
    main()
