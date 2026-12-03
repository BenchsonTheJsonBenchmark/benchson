#!/usr/bin/env python3
"""Strict full-training prerequisite gate = r2_full.gate (unchanged) + T07 / T08 (and T01-T12 as a whole) required BY IDENTIFIER and successful result.

r2_full.gate names 27 smoke check codes and covers T07 / T08 (whose names the smoke runner generates) only through a minimum check count. This module is additive: it does not edit r2_full.py or any
file used by the queued training job 25101417 (the gate that job already passed stays what it was). It is for any future full-training submission and for re-verifying smoke run 25100700 now.
Required here, in the smoke run's checks.json: every one of T01..T12 present exactly once with ok == true; T07 is the TRAINING forward-pass check and T08 the EVALUATION forward-pass check, both recorded as
essential, each stating a positive pass count (T07 at least the 3 epochs x 54 rows / micro-batch 2 = 81 passes the smoke's own T09 demands; T08 at least 1).
CLI: python3 r2_gate_strict.py gate --inputs-dir ... --smoke-run-dir ... --smoke-inputs-dir ... --cpu-check-summary ... [--json NEW_FILE]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_full as F  # noqa: E402
import r2_smoke as S  # noqa: E402

T_CODES = tuple(f"T{i:02d}" for i in range(1, 13))
PASSES_RE = re.compile(r"\((\d+) passes\)")
MIN_T07_PASSES = 3 * S.SMOKE_N_TRAIN // 2
MIN_T08_PASSES = 1


def t_checks_problems(checks):
    if not isinstance(checks, list):
        return ["checks.json is not a list"]
    by = {}
    for c in checks:
        by.setdefault(str(c.get("name", "")).split(" ")[0].rstrip(":"), []).append(c)
    probs = []
    for code in T_CODES:
        got = by.get(code, [])
        if len(got) != 1:
            probs.append(f"smoke check {code} appears {len(got)} times (expected exactly once)")
        elif got[0].get("ok") is not True:
            probs.append(f"smoke check {code} did not pass: {got[0].get('detail')}")
    for code, word, floor in (("T07", "TRAINING", MIN_T07_PASSES), ("T08", "EVALUATION", MIN_T08_PASSES)):
        got = by.get(code, [])
        if len(got) != 1:
            continue
        c = got[0]
        name = str(c.get("name", ""))
        if "forward pass" not in name or word not in name:
            probs.append(f"{code} is not the {word} forward-pass check (name {name[:80]!r})")
        if c.get("essential") is not True:
            probs.append(f"{code} is not recorded as essential")
        m = PASSES_RE.search(name)
        if not m or int(m.group(1)) < floor:
            probs.append(f"{code} does not state at least {floor} verified passes (found {m.group(1) if m else 'none'}): the check may have been vacuous")
    return probs


def gate(inputs_dir, smoke_run_dir, smoke_inputs_dir, cpu_summary_path):
    probs, facts = F.gate(inputs_dir, smoke_run_dir, smoke_inputs_dir, cpu_summary_path)
    try:
        with open(os.path.join(smoke_run_dir, "checks.json"), encoding="utf-8") as f:
            probs = probs + t_checks_problems(json.load(f))
    except (OSError, ValueError) as e:
        probs = probs + [f"cannot read the smoke checks for the strict T07/T08 requirement: {e}"]
    return probs, facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    for n in ("--inputs-dir", "--smoke-run-dir", "--smoke-inputs-dir", "--cpu-check-summary"):
        g.add_argument(n, required=True)
    g.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    probs, facts = gate(a.inputs_dir, a.smoke_run_dir, a.smoke_inputs_dir, a.cpu_check_summary)
    rec = {"purpose": "R2 STRICT full-training prerequisite gate", "verdict": "PASS" if not probs else "REFUSED", "problems": probs, "facts": facts, "script_sha256": F.current_hashes()}
    if a.json:
        if os.path.exists(a.json):
            print(f"refused: {a.json} already exists", file=sys.stderr)
            return 2
        with open(a.json, "x") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
    if probs:
        print("R2 STRICT GATE REFUSED:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2
    print("R2 STRICT GATE PASS: r2_full gate plus T01-T12 by identifier (T07 training / T08 evaluation forward-pass checks essential, with verified pass counts) for", facts["smoke_run"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
