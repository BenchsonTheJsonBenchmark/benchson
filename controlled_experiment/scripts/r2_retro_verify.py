#!/usr/bin/env python3
"""R2 RETROSPECTIVE verification of full training run 25101417 (CPU, read only, no model weights, no GPU). Writes ONE new record; no historical artifact is modified.

Why: the run finished all 1,173 steps and saved its adapter, but status.json says FAILED_VERIFICATION (exit 4) because ONE essential check, R2T05, applied an unconditional condition ("any row without an
activation offset fails"). That condition was wrong (see historical/job25101417/README.md): a row whose invocation sequence was cut away by the 2048-token truncation has no supervised token, so aLoRA is
correctly inactive for it. Every per-pass criterion of R2T05 passed (0 violating passes). This module certifies the run WITHOUT rewriting it:

  1. the failure is exactly that clause: R2T05 is the only failed check, essential, and its detail is exactly "N row(s) had no activation offset (aLoRA inactive for them)" (N = the audit's counter);
  2. the audit counters reconcile with an independent row-level classification of ALL 6,945 frozen R1 rows (pinned tokenizer; own truncation and invocation detection; supervision checked against the
     original masking function): rows, supervised rows, unsupervised rows, inactive rows (= invocation absent after truncation), active-but-unsupervised rows, passes; zero violating passes;
  3. dataset, manifest, tokenizer files, model revision, training-code hashes (pinned historical values), adapter files, best-checkpoint provenance and EVERY entry of checksums.json are re-verified;
  4. the record binds (sha256) the exact run artifacts and adapter; recheck_problems() re-derives everything that does not need the tokenizer from the run files and refuses on any change.
Limits (recorded in the record): the original auditor kept aggregate counters only, no row identifiers, so individual historical forward passes are NOT reconstructed. The binding is a sha256 hash binding, not a
signature. The run's own status.json stays FAILED_VERIFICATION; only evaluation code that explicitly accepts this record treats the run as usable.

  python r2_retro_verify.py verify  --run-dir R --adapter-dir R/train_output --inputs-dir r1_inputs_v1 --cpu-check-summary S --out-dir NEW_DIR [--snapshot-dir D]
  python r2_retro_verify.py recheck --record NEW_DIR/r2_retro_verification.json --run-dir R --adapter-dir R/train_output --inputs-dir r1_inputs_v1 --cpu-check-summary S [--snapshot-dir D]
Exit codes: 0 PASS, 2 FAIL, 3 refused (nothing written).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_alora_cpu_check as C  # noqa: E402
import r2_full as F  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402

FORMAT = "r2-retro-verification/1"
RECORD_NAME = "r2_retro_verification.json"
PATTERN_ID = "R2T05 unconditional inactive-row clause (job 25101417)"
TRAIN_JOB = "25101417"
INV = list(S.INVOCATION_IDS)
EPOCHS, MICRO_BATCH, EVAL_BATCH = 3, 2, 8
FULL_N_TRAIN, FULL_N_VAL, FULL_STEPS = 6250, 695, 1173
HISTORICAL_SHA256 = {          # the training code exactly as it ran (values recorded in the run's run_metadata.json / gate.json; the r2_full.py copy is archived next to this repository's code)
    "r2_full.py": "5a669bc8030858e3093ffe705d008800944c5073c932956df992985046cbebd6",
    "r2_trainer.py": "0d1e9e502e490d376cc05a093265203a0f1d1e79c7c77ddc970ef305c5043045",
    "run_r2.py": "399208677c070dbe66bfac510bafb1eca7bfb021396f9f71dba6e061fcbb551c",
}
ARCHIVE = os.path.join(HERE, "..", "historical", "job25101417", "r2_full.py")
VERIFIER_FILES = ("r2_retro_verify.py", "r2_alora_cpu_check.py", "r2_smoke.py")
RUN_FILES_REQUIRED = ("status.json", "checks.json", "observations.json", "run_metadata.json", "checksums.json", "gate.json")
RUN_FILES_OPTIONAL = ("preflight.json", "wrapper_report.json", "diagnostics.json")
REQUIRED_CODES = tuple(f"R2T0{i}" for i in range(1, 9)) + ("D01", "D02", "D03", "G01", "G02", "S01", "S02", "S02a", "S02b", "S02c", "S02h")
INACTIVE_MSG = re.compile(r"^([1-9][0-9]*) row\(s\) had no activation offset \(aLoRA inactive for them\)$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
CLASSES = ("invocation_present_supervised", "invocation_present_no_supervision", "invocation_absent_supervised", "invocation_absent_no_supervision")
LIMITATIONS = (
    "Aggregate runtime evidence only: the original auditor kept counters, not row identifiers, so individual historical forward passes are not reconstructed; the reconciliation compares exact aggregate counts "
    "with an independent row-level classification of the frozen inputs.",
    "sha256 hash binding of the run artifacts and the adapter, not a cryptographic signature: it detects any change after verification, it does not prove who ran it.",
    "The run's status.json remains FAILED_VERIFICATION (exit 4); only evaluation code that explicitly accepts this record treats the run as usable.",
)


def sha(path):
    return P.sha256_file(path)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ 1. the failure is exactly the incorrect unconditional clause
def pattern_problems(status, checks, audit):
    """status.json / checks.json / observations['aLoRA_forward_audit'] of the run. [] only for the historical failure pattern; every other failure stays fatal."""
    st, probs = status or {}, []
    if st.get("purpose") != F.PURPOSE:
        probs.append(f"purpose {st.get('purpose')!r}")
    if st.get("status") != "FAILED_VERIFICATION" or st.get("exit_code") != 4:
        probs.append(f"status {st.get('status')!r} exit code {st.get('exit_code')!r}, the pattern needs FAILED_VERIFICATION / 4")
    if st.get("evaluated") is not False:
        probs.append("status.json does not state evaluated = false")
    if st.get("warnings"):
        probs.append(f"warnings: {st.get('warnings')}")
    ph = st.get("phases") if isinstance(st.get("phases"), dict) else {}
    if not ph or ph.get("preflight") or ph.get("training"):
        probs.append(f"preflight or training phase failed: {ph}")
    if (st.get("n_train"), st.get("n_val"), st.get("total_steps")) != (FULL_N_TRAIN, FULL_N_VAL, FULL_STEPS):
        probs.append(f"sizes {st.get('n_train')}/{st.get('n_val')}/{st.get('total_steps')}")
    if not isinstance(checks, list) or not checks:
        return probs + ["no checks recorded"]
    failed = [c for c in checks if c.get("ok") is not True]
    names = [str(c.get("name")) for c in failed]
    if len(failed) != 1 or not names[0].startswith("R2T05 "):
        probs.append(f"the failed checks are not exactly [R2T05]: {names}")
    else:
        f = failed[0]
        if f.get("essential") is not True:
            probs.append("R2T05 is not recorded as essential")
        m = INACTIVE_MSG.match(str(f.get("detail", "")))
        if not m:
            probs.append(f"the R2T05 failure is not exclusively the unconditional missing-offset condition: {str(f.get('detail'))[:200]!r}")
        elif int(m.group(1)) != ((audit or {}).get("rows") or {}).get("without_activation_offset"):
            probs.append(f"R2T05 reports {m.group(1)} rows, the audit counter says {((audit or {}).get('rows') or {}).get('without_activation_offset')}")
        if ph.get("verification") != f"1 essential check(s) failed: {f.get('name')}":
            probs.append(f"the verification phase does not record exactly this one failed check: {ph.get('verification')!r}")
    codes = {str(c.get("name", "")).split(" ")[0] for c in checks}
    missing = [c for c in REQUIRED_CODES if c not in codes]
    if missing:
        probs.append(f"required checks missing: {missing}")
    return probs


def audit_integrity_problems(audit):
    a = audit or {}
    probs = []
    if a.get("n_violating_passes") != 0 or a.get("first_violations") != []:
        probs.append(f"the audit recorded violating passes: n_violating_passes {a.get('n_violating_passes')!r}, first_violations {a.get('first_violations')!r}")
    for k in ("train_forwards", "eval_forwards"):
        if not isinstance(a.get(k), int):
            probs.append(f"audit lacks {k}")
    rows = a.get("rows") if isinstance(a.get("rows"), dict) else {}
    for k in ("total", "with_supervision", "without_supervision", "without_activation_offset"):
        if not isinstance(rows.get(k), int) or rows[k] < 0:
            probs.append(f"audit rows lack {k}")
    return probs


# ------------------------------------------------------------------ 2. independent row-level classification
def _positions(ids, inv):
    t = tuple(inv)
    return [i for i, w in enumerate(zip(*[ids[k:] for k in range(len(t))])) if w == t]


def classify_independent(full_ids, max_len=C.MAX_LENGTH, inv=INV):
    """Own truncation (the first max_len tokens of the untruncated tokenisation) and own invocation detection; supervision = the tokens after the LAST invocation inside the truncated row."""
    trunc = list(full_ids[:max_len])
    occ_full, occ_tr = _positions(full_ids, inv), _positions(trunc, inv)
    start = occ_tr[-1] if occ_tr else None
    sup = len(trunc) - (start + len(inv)) if start is not None else 0
    present = start is not None
    cls = ("invocation_present_supervised" if sup else "invocation_present_no_supervision") if present else "invocation_absent_no_supervision"
    return {"class": cls, "full_len": len(full_ids), "seq_len": len(trunc), "start": start, "supervised": sup, "invocation_in_untruncated": bool(occ_full), "cut_by_truncation": bool(occ_full) and not present,
            "truncated_ids": trunc}


def protocol_agreement_problems(rec, ids, labels):
    """The independent prediction against what the ORIGINAL masking function actually produced."""
    probs = []
    if list(ids) != rec["truncated_ids"]:
        probs.append("truncated ids differ from the original tokenisation")
    sup_pos = [i for i, l in enumerate(labels) if l != -100]
    want = list(range(rec["start"] + len(INV), rec["seq_len"])) if rec["start"] is not None else []
    if sup_pos != want:
        probs.append(f"supervised positions differ (actual {len(sup_pos)}, independent {len(want)})")
    if any(labels[i] != ids[i] for i in sup_pos):
        probs.append("labels differ from input ids at supervised positions")
    return probs


def classify_rows(lines, n_train, tok, tmam, max_len=C.MAX_LENGTH):
    recs, mism = [], []
    for k, raw in enumerate(lines):
        row = json.loads(raw)
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        full = list(tok(text, truncation=False, padding=False)["input_ids"])
        r = classify_independent(full, max_len)
        out = tmam(row, tok, max_len, list(INV))
        for p in protocol_agreement_problems(r, list(out["input_ids"]), list(out["labels"])):
            mism.append({"row": k, "problem": p})
        r.update({"index": k, "part": "train" if k < n_train else "val", "task": row.get("task_type")})
        r.pop("truncated_ids")
        recs.append(r)
    return recs, mism


def summarise(recs):
    cls = Counter(r["class"] for r in recs)
    by_task = {}
    for t in sorted({str(r["task"]) for r in recs}):
        by_task[t] = dict(Counter(r["class"] for r in recs if str(r["task"]) == t))
    return {"rows": len(recs), "classes": {c: cls.get(c, 0) for c in CLASSES}, "supervised_rows": sum(1 for r in recs if r["supervised"] > 0), "unsupervised_rows": sum(1 for r in recs if r["supervised"] == 0),
            "supervised_tokens": sum(r["supervised"] for r in recs), "inactive_rows": sum(1 for r in recs if r["start"] is None), "cut_by_truncation_rows": sum(1 for r in recs if r["cut_by_truncation"]),
            "never_present_rows": sum(1 for r in recs if not r["invocation_in_untruncated"]), "by_task": by_task}


def classification_digest(recs):
    return digest([[r["index"], r["part"], r["class"], r["seq_len"], r["full_len"], r["start"], r["supervised"]] for r in recs])


def classification_problems(cl):
    """Row-level classification (the record's 'classification' block) against what the protocol allows."""
    probs = []
    for part, n in (("train", FULL_N_TRAIN), ("val", FULL_N_VAL)):
        s = cl.get(part) or {}
        if s.get("rows") != n:
            probs.append(f"{part}: {s.get('rows')} rows classified, expected {n}")
        if (s.get("classes") or {}).get("invocation_absent_supervised"):
            probs.append(f"{part}: rows with supervised tokens but no invocation sequence exist (the masking protocol cannot produce them)")
        if s.get("never_present_rows"):
            probs.append(f"{part}: {s['never_present_rows']} row(s) never contain the invocation sequence, even untruncated")
        if sum((s.get("classes") or {}).values()) != s.get("rows"):
            probs.append(f"{part}: class counts do not add up to the row count")
        if s.get("supervised_rows", 0) + s.get("unsupervised_rows", 0) != s.get("rows"):
            probs.append(f"{part}: supervised/unsupervised rows do not add up")
    if cl.get("protocol_mismatches"):
        probs.append(f"{cl['protocol_mismatches']} row(s) where the original masking function disagrees with the independent classification")
    return probs


# ------------------------------------------------------------------ audit counters vs the independent expectation
def expected_counters(cl, epochs=EPOCHS):
    tr, va = cl["train"], cl["val"]
    absent = lambda s: s["classes"]["invocation_absent_supervised"] + s["classes"]["invocation_absent_no_supervision"]  # noqa: E731
    return {"train_forwards": epochs * math.ceil(tr["rows"] / MICRO_BATCH), "eval_forwards": epochs * math.ceil(va["rows"] / EVAL_BATCH),
            "total": epochs * (tr["rows"] + va["rows"]), "with_supervision": epochs * (tr["supervised_rows"] + va["supervised_rows"]),
            "without_supervision": epochs * (tr["unsupervised_rows"] + va["unsupervised_rows"]), "without_activation_offset": epochs * (absent(tr) + absent(va)),
            "active_but_unsupervised": epochs * (tr["classes"]["invocation_present_no_supervision"] + va["classes"]["invocation_present_no_supervision"])}


def reconcile_problems(audit, cl, epochs=EPOCHS):
    a, rows = audit or {}, (audit or {}).get("rows") or {}
    e = expected_counters(cl, epochs)
    probs = []
    for k in ("train_forwards", "eval_forwards"):
        if a.get(k) != e[k]:
            probs.append(f"{k}: observed {a.get(k)}, expected {e[k]}")
    for k in ("total", "with_supervision", "without_supervision", "without_activation_offset"):
        if rows.get(k) != e[k]:
            probs.append(f"audit rows.{k}: observed {rows.get(k)}, independently expected {e[k]}")
    if isinstance(rows.get("without_supervision"), int) and isinstance(rows.get("without_activation_offset"), int):
        if rows["without_supervision"] - rows["without_activation_offset"] != e["active_but_unsupervised"]:
            probs.append(f"active but unsupervised row occurrences: observed {rows['without_supervision'] - rows['without_activation_offset']}, expected {e['active_but_unsupervised']}")
    if rows.get("with_supervision", 0) + rows.get("without_supervision", 0) != rows.get("total"):
        probs.append("audit supervised + unsupervised rows do not add up to the total")
    return probs


def cpu_summary_problems(summary, cl):
    """The pre-training CPU feasibility summary (job 25099573) must agree with the independent classification (they used the same masking function, so agreement is consistency, not independence)."""
    s = summary or {}
    d = s.get("data") or {}
    probs = [] if s.get("verdict") == "PASS" else [f"CPU check verdict {s.get('verdict')!r}"]
    for part, key in (("train", "train"), ("val", "val")):
        c, x = d.get(key) or {}, cl[part]
        want = {"rows": x["rows"], "rows_with_supervised_tokens": x["supervised_rows"], "rows_without_supervised_tokens": x["unsupervised_rows"], "supervised_tokens": x["supervised_tokens"],
                "activation_present_after_truncation": x["rows"] - x["inactive_rows"], "template_kept_but_no_target_token": x["classes"]["invocation_present_no_supervision"]}
        for k, v in want.items():
            if c.get(k) != v:
                probs.append(f"CPU check {part}.{k} = {c.get(k)!r}, independent classification {v}")
        if (c.get("classes") or {}).get("fully_masked_template_cut", 0) != x["classes"]["invocation_absent_no_supervision"]:
            probs.append(f"CPU check {part} fully_masked_template_cut differs from invocation_absent_no_supervision {x['classes']['invocation_absent_no_supervision']}")
    return probs


def manifest_problems(manifest, cl):
    probs = []
    sup = (manifest or {}).get("supervised_tokens") or {}
    if sup and (sup.get("train_per_epoch") != cl["train"]["supervised_tokens"] or sup.get("val") != cl["val"]["supervised_tokens"]):
        probs.append(f"manifest supervised tokens {sup.get('train_per_epoch')}/{sup.get('val')} vs independent {cl['train']['supervised_tokens']}/{cl['val']['supervised_tokens']}")
    return probs


# ------------------------------------------------------------------ 3. artifacts, checksums, code, inputs, provenance
def artifact_digests(run_dir, adapter_dir):
    out = {}
    for n in RUN_FILES_REQUIRED + RUN_FILES_OPTIONAL:
        p = os.path.join(run_dir, n)
        if os.path.isfile(p):
            out[n] = sha(p)
    for n in ("adapter_model.safetensors", "adapter_config.json"):
        p = os.path.join(adapter_dir, n)
        if os.path.isfile(p):
            out["adapter/" + n] = sha(p)
    return dict(sorted(out.items()))


def checksum_problems(run_dir, checksums):
    rec = (checksums or {}).get("sha256")
    if not isinstance(rec, dict) or not rec:
        return ["checksums.json has no sha256 map"]
    probs = []
    root = os.path.realpath(run_dir)
    for rel, h in sorted(rec.items()):
        full = os.path.realpath(os.path.join(root, rel))
        if rel.startswith(("/", "..")) or ".." in rel.split("/") or not full.startswith(root + os.sep):
            probs.append(f"checksums.json entry outside the run directory: {rel}")
        elif not os.path.isfile(full):
            probs.append(f"file listed in checksums.json is missing: {rel}")
        elif sha(full) != h:
            probs.append(f"file differs from checksums.json: {rel}")
    need = ("status.json", "checks.json", "observations.json", "run_metadata.json", "train_output/adapter_model.safetensors", "train_output/adapter_config.json")
    probs += [f"checksums.json lacks {n}" for n in need if n not in rec]
    if sum(1 for k in rec if k.startswith("epoch_snapshots/") and k.endswith("adapter_model.safetensors")) < 3:
        probs.append("checksums.json lists fewer than three epoch adapter snapshots")
    return probs


def code_identity_problems(meta, gate, here=HERE, archive=ARCHIVE):
    rec = (meta or {}).get("script_sha256") or {}
    probs = []
    if rec != ((gate or {}).get("script_sha256") or {}):
        probs.append("script hashes in run_metadata.json and gate.json differ")
    for n, h in HISTORICAL_SHA256.items():
        if rec.get(n) != h:
            probs.append(f"the run recorded {n} = {str(rec.get(n))[:16]}, the reviewed historical code is {h[:16]}")
    try:
        if sha(archive) != HISTORICAL_SHA256["r2_full.py"]:
            probs.append("the archived historical r2_full.py does not have the recorded hash")
    except OSError:
        probs.append("the archived historical r2_full.py is missing")
    for n, h in sorted(rec.items()):
        if n == "r2_full.py":
            continue                                                  # superseded on purpose, see historical/job25101417/README.md; its historical copy is verified above
        p = os.path.join(here, n)
        if not os.path.isfile(p):
            probs.append(f"recorded script {n} not found")
        elif sha(p) != h:
            probs.append(f"{n} changed since the run (recorded {h[:16]}, now {sha(p)[:16]})")
    if (meta or {}).get("original_train_lora_sha256") != C.ORIGINAL_TRAIN_SHA256:
        probs.append("the run did not use the pinned original train_lora.py")
    return probs


def inputs_problems(meta, manifest, manifest_sha, data_sha, snapshot_files, snapshot_dir):
    probs = []
    m = meta or {}
    if m.get("manifest_sha256") != manifest_sha:
        probs.append("the manifest of the frozen inputs differs from the one the run recorded")
    if not (m.get("data_sha256") == data_sha == (manifest or {}).get("data_sha256")):
        probs.append("the data file differs from the one the run recorded / the manifest states")
    if ((manifest or {}).get("n_train"), (manifest or {}).get("n_val"), (manifest or {}).get("total_steps")) != (FULL_N_TRAIN, FULL_N_VAL, FULL_STEPS):
        probs.append(f"manifest sizes {(manifest or {}).get('n_train')}/{(manifest or {}).get('n_val')}/{(manifest or {}).get('total_steps')}")
    if os.path.basename(os.path.realpath(snapshot_dir)) != C.REVISION or os.path.basename(os.path.realpath(str(m.get("snapshot", "")))) != C.REVISION:
        probs.append(f"the model snapshot is not the pinned revision {C.REVISION}")
    for n, h in C.SNAPSHOT_FILE_SHA256.items():
        if snapshot_files.get(n) != h:
            probs.append(f"tokenizer/chat-template file {n} differs from the pinned hash")
    return probs


def provenance_problems(obs, checksums, status):
    probs = []
    o, rec = obs or {}, (checksums or {}).get("sha256") or {}
    if o.get("global_step") != FULL_STEPS:
        probs.append(f"global_step {o.get('global_step')}")
    best = str(o.get("best_model_checkpoint", ""))
    if not best.endswith(f"checkpoint-{FULL_STEPS}"):
        probs.append(f"best checkpoint {best!r} is not checkpoint-{FULL_STEPS}")
    hist = [h.get("eval_loss") for h in (o.get("eval_metrics_history") or []) if isinstance(h.get("eval_loss"), float)]
    if len(hist) != EPOCHS or o.get("best_metric") is None or min(hist or [float("inf")]) != o.get("best_metric"):
        probs.append(f"evaluation losses {hist} do not match best_metric {o.get('best_metric')!r} over three epochs")
    final = rec.get("train_output/adapter_model.safetensors")
    ck = rec.get(f"train_output/checkpoint-{FULL_STEPS}/adapter_model.safetensors")
    if ck is None or ck != final:
        probs.append("the final adapter is not byte-identical to the best checkpoint adapter listed in checksums.json")
    if len(o.get("epoch_adapter_snapshots") or []) != EPOCHS or any("error" in r for r in (o.get("epoch_adapter_snapshot_records") or [])):
        probs.append("the three epoch adapter snapshots were not all saved without error")
    if (status or {}).get("total_steps") != FULL_STEPS:
        probs.append("status.json total_steps")
    return probs


# ------------------------------------------------------------------ record
def record_problems(rec):
    """Format, self hash, verdict, limitations. Never trusts the stored verdict alone."""
    r = rec if isinstance(rec, dict) else {}
    c = r.get("content")
    probs = []
    if r.get("format") != FORMAT or not isinstance(c, dict):
        return ["not a retrospective verification record of this format"]
    if r.get("record_sha256") != digest({"format": FORMAT, "content": c}) or not HEX64.match(str(r.get("record_sha256"))):
        probs.append("the record's sha256 does not match its content (modified or corrupted)")
    if c.get("verdict") != "PASS" or c.get("problems") != []:
        probs.append(f"the record's verdict is {c.get('verdict')!r}, problems {c.get('problems')}")
    if c.get("pattern_id") != PATTERN_ID or c.get("train_job") != TRAIN_JOB:
        probs.append("the record is for another pattern or training job")
    if list(c.get("limitations") or []) != list(LIMITATIONS):
        probs.append("the record does not carry the required limitation statements")
    return probs


def verifier_hashes():
    return {n: sha(os.path.join(HERE, n)) for n in VERIFIER_FILES}


def recheck_problems(rec, run_dir, adapter_dir):
    """Independent re-derivation from the run's own files (no tokenizer): used by the evaluation gate on every use of the record. [] means the historical failure pattern is the documented, harmless one and
    nothing changed since the verification. Everything not matching the pattern stays a problem."""
    probs = record_problems(rec)
    if probs:
        return probs
    c = rec["content"]
    try:
        status, checks, obs = (_load(os.path.join(run_dir, n)) for n in ("status.json", "checks.json", "observations.json"))
        meta, sums, gate = (_load(os.path.join(run_dir, n)) for n in ("run_metadata.json", "checksums.json", "gate.json"))
    except (OSError, ValueError) as e:
        return [f"cannot read the run artifacts: {e!r}"]
    audit = obs.get("aLoRA_forward_audit")
    probs += pattern_problems(status, checks, audit) + audit_integrity_problems(audit)
    cl = c.get("classification") or {}
    if not all(k in cl for k in ("train", "val")):
        return probs + ["the record has no classification block"]
    probs += classification_problems(cl) + reconcile_problems(audit, cl)
    if artifact_digests(run_dir, adapter_dir) != c.get("artifact_sha256"):
        probs.append("run artifacts or adapter files differ from the ones bound in the record")
    probs += checksum_problems(run_dir, sums) + code_identity_problems(meta, gate) + provenance_problems(obs, sums, status)
    if c.get("verifier_sha256") != verifier_hashes():
        probs.append("the verification code changed since the record was made")
    return probs


# ------------------------------------------------------------------ orchestration
def build_content(run_dir, adapter_dir, inputs_dir, cpu_summary_path, snapshot_dir, tok, tmam):
    run_dir, adapter_dir = os.path.realpath(run_dir), os.path.realpath(adapter_dir)
    status, checks, obs = (_load(os.path.join(run_dir, n)) for n in ("status.json", "checks.json", "observations.json"))
    meta, sums, gate = (_load(os.path.join(run_dir, n)) for n in ("run_metadata.json", "checksums.json", "gate.json"))
    manifest = _load(os.path.join(inputs_dir, "r1_manifest.json"))
    data_path = os.path.join(inputs_dir, manifest["data_file"])
    lines = C.read_lines(data_path)
    audit = obs.get("aLoRA_forward_audit")
    probs = []
    if len(lines) != FULL_N_TRAIN + FULL_N_VAL:
        probs.append(f"the data file has {len(lines)} rows, expected {FULL_N_TRAIN + FULL_N_VAL}")
    recs, mism = classify_rows(lines, FULL_N_TRAIN, tok, tmam)
    cl = {"train": summarise([r for r in recs if r["part"] == "train"]), "val": summarise([r for r in recs if r["part"] == "val"]), "digest": classification_digest(recs),
          "protocol_mismatches": len(mism), "first_protocol_mismatches": mism[:5], "rows_classified": len(recs), "invocation_ids": INV, "max_length": C.MAX_LENGTH}
    cpu = _load(cpu_summary_path)
    snap_files = {n: sha(os.path.join(snapshot_dir, n)) for n in C.SNAPSHOT_FILE_SHA256 if os.path.isfile(os.path.join(snapshot_dir, n))}
    probs += pattern_problems(status, checks, audit) + audit_integrity_problems(audit) + classification_problems(cl) + reconcile_problems(audit, cl) + cpu_summary_problems(cpu, cl) + manifest_problems(manifest, cl)
    probs += checksum_problems(run_dir, sums) + code_identity_problems(meta, gate) + provenance_problems(obs, sums, status)
    probs += inputs_problems(meta, manifest, sha(os.path.join(inputs_dir, "r1_manifest.json")), sha(data_path), snap_files, snapshot_dir)
    try:
        cfg = _load(os.path.join(adapter_dir, "adapter_config.json"))
        probs += [f"adapter_config.json: {p}" for p in S.saved_config_problems(cfg)]
    except (OSError, ValueError) as e:
        probs.append(f"adapter_config.json unreadable: {e!r}")
    return {"pattern_id": PATTERN_ID, "train_job": TRAIN_JOB, "run_name": os.path.basename(run_dir), "verdict": "PASS" if not probs else "FAIL", "problems": probs,
            "status_observed": {k: status.get(k) for k in ("status", "exit_code", "phases", "warnings", "evaluated", "n_train", "n_val", "total_steps")},
            "failed_checks_observed": [{"name": c["name"], "essential": c.get("essential"), "detail": c.get("detail")} for c in checks if c.get("ok") is not True],
            "audit_observed": audit, "expected_counters": expected_counters(cl) if "train" in cl else None, "classification": cl,
            "cpu_check": {"summary_sha256": sha(cpu_summary_path), "verdict": cpu.get("verdict"), "job_dir": os.path.basename(os.path.dirname(os.path.abspath(cpu_summary_path)))},
            "artifact_sha256": artifact_digests(run_dir, adapter_dir), "checksums_json_entries_verified": len((sums.get("sha256") or {})),
            "code": {"recorded_script_sha256": meta.get("script_sha256"), "historical_pinned_sha256": HISTORICAL_SHA256, "archive_sha256": sha(ARCHIVE) if os.path.isfile(ARCHIVE) else None,
                     "current_r2_full_sha256": sha(os.path.join(HERE, "r2_full.py")), "original_train_lora_sha256": meta.get("original_train_lora_sha256")},
            "inputs": {"manifest_sha256": sha(os.path.join(inputs_dir, "r1_manifest.json")), "data_sha256": sha(data_path), "snapshot_files_sha256": snap_files, "model_revision": C.REVISION},
            "verifier_sha256": verifier_hashes(), "limitations": list(LIMITATIONS)}


def make_record(content):
    import time
    return {"format": FORMAT, "content": content, "record_sha256": digest({"format": FORMAT, "content": content}), "created_unix": time.time()}


def _load_tokenizer(snapshot_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    tmam, _, _ = C.load_original(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))
    return tok, tmam


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "recheck"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--adapter-dir", required=True)
        p.add_argument("--inputs-dir", required=True)
        p.add_argument("--cpu-check-summary", required=True)
        p.add_argument("--snapshot-dir", default=None)
        if name == "verify":
            p.add_argument("--out-dir", required=True)
        else:
            p.add_argument("--record", required=True)
    a = ap.parse_args(argv)
    snap = a.snapshot_dir or C.default_snapshot_dir()
    ref = []
    if os.path.realpath(a.adapter_dir) != os.path.join(os.path.realpath(a.run_dir), "train_output"):
        ref.append("the adapter must be <run dir>/train_output")
    if not re.match(r"^r2-" + TRAIN_JOB + r"-r(0|[1-9][0-9]*)$", os.path.basename(os.path.realpath(a.run_dir))):
        ref.append(f"the run directory is not a run of job {TRAIN_JOB}")
    if a.cmd == "verify" and os.path.exists(a.out_dir):
        ref.append(f"output directory already exists: {a.out_dir}")
    if a.cmd == "verify" and os.path.realpath(a.out_dir).startswith(os.path.realpath(a.run_dir) + os.sep):
        ref.append("the record must not be written inside the historical run directory")
    if ref:
        print("R2 RETRO VERIFICATION REFUSED (nothing was written):\n  " + "\n  ".join(ref), file=sys.stderr)
        return 3
    tok, tmam = _load_tokenizer(snap)
    content = build_content(a.run_dir, a.adapter_dir, a.inputs_dir, a.cpu_check_summary, snap, tok, tmam)
    if a.cmd == "verify":
        os.makedirs(a.out_dir)
        P.write_json_exclusive(os.path.join(a.out_dir, RECORD_NAME), make_record(content))
        print(f"{content['verdict']} R2 retrospective verification of {content['run_name']}: record {os.path.join(a.out_dir, RECORD_NAME)}")
        for p in content["problems"]:
            print("  PROBLEM:", p)
        return 0 if content["verdict"] == "PASS" else 2
    rec = _load(a.record)
    probs = record_problems(rec) + recheck_problems(rec, a.run_dir, a.adapter_dir)
    if canonical(rec.get("content")) != canonical(content):
        probs.append("a fresh independent verification does not reproduce the record's content")
    print("PASS R2 retrospective record rechecked independently" if not probs else "FAIL R2 retrospective record recheck:\n  " + "\n  ".join(probs))
    return 0 if not probs else 2


if __name__ == "__main__":
    sys.exit(main())
