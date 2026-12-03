#!/usr/bin/env python3
"""Offline (stdlib only, no GPU, no BGU) re-reading of an EXISTING S02 diagnosis: copy `diagnosis.json` (from r2_smoke_diag/s02-<job>/) and the smoke run's `diagnostics.json` to any machine and run this.
It writes ONE NEW file and changes nothing else. Purpose: report the reproduced primary cause (autocast replica) separately from the historical in-memory measurements that are unavailable, instead of the
generic UNEXPLAINED label the first diagnosis printed next to the exact reproduction.
  python3 r2_s02_report.py --diagnosis diagnosis.json --run-diagnostics diagnostics.json --out diagnosis_summary.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_smoke as S  # noqa: E402


def summarise(diagnosis, run_diag):
    rr = diagnosis["autocast_replica"]
    dec = (run_diag or {}).get("s02_decomposition") or {}
    ok_w = lambda w: not S.weight_roundtrip_problems(w, "x")
    facts = {"mem_vs_file_equal": ok_w(dec["memory_vs_file"]) if dec.get("memory_vs_file") else None, "file_vs_reloaded_equal": ok_w(dec["file_vs_reloaded"]) if dec.get("file_vs_reloaded") else None,
             "control_diff": (dec.get("control") or {}).get("logit_diff"), "reload_diff": rr["recorded_reload_diff"], "noise_floor": rr["noise_floor"], "reload_vs_base": rr["vs_base_plain"],
             "memory_vs_base": rr["recorded_memory_vs_base"], "saved_equals_best": diagnosis.get("saved_equals_best"), "saved_equals_last": diagnosis.get("saved_equals_last"),
             "best_equals_last": diagnosis.get("best_checkpoint_is_last_checkpoint")}
    replica = S.autocast_replica_verdict(rr)
    lw = diagnosis.get("layerwise_autocast_vs_plain") or {}
    return {"replica_verdict_recomputed": replica, "replica_verdict_as_recorded": rr.get("verdict"), "verdict": S.combine_verdicts(facts, replica), "facts": facts,
            "reproduced_numbers": {k: rr[k] for k in ("ac_vs_plain", "vs_base_ac", "vs_base_plain", "ac_repeat", "plain_repeat", "base_ac_vs_base_plain", "noise_floor")},
            "layerwise": {"n_layers": lw.get("n_layers"), "first_layer_with_difference": lw.get("first_layer_with_difference"), "first_layer_with_difference_before_invocation": lw.get("first_layer_with_difference_before_invocation")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diagnosis", required=True)
    ap.add_argument("--run-diagnostics", default=None, help="the smoke run's diagnostics.json (optional; supplies the recorded S02a/S02b/S02c facts when the run has them)")
    ap.add_argument("--out", required=True, help="NEW file; refused if it exists")
    A = ap.parse_args()
    if os.path.exists(A.out):
        print(f"refused: {A.out} already exists", file=sys.stderr)
        sys.exit(2)
    with open(A.diagnosis) as f:
        dg = json.load(f)
    rd = None
    if A.run_diagnostics:
        with open(A.run_diagnostics) as f:
            rd = json.load(f)
    out = summarise(dg, rd)
    with open(A.out, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    main()
