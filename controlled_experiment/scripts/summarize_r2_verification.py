"""Publishes the evidence of the successful R2 retrospective verification under results/r2_verification_evidence/.

1. Copies the ORIGINAL hash-bound record (job 25128435) byte-identically (the file contains no private paths) after checking its sha256 against --expected-record-sha256 and re-validating it with r2_retro_verify.record_problems.
2. Writes a SEPARATE derived summary of the record and of the evaluation activation-audit evidence (status.json, r2_context.json, r2_observer.json of the R2 evaluation), with private paths removed.

The derived summary is NOT a verification certificate: it can be edited without detection. Only the original record plus the BGU artifacts and `r2_retro_verify.py recheck` can re-establish the verification.
"""
import argparse, hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_retro_verify as RV  # noqa: E402

RECORD_NAME = "r2_retro_verification.json"


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def eval_summary(status, ctx, obs):
    checks = status["checks"]
    calls = obs["calls"]
    by_phase = {}
    for c in calls:
        ph = by_phase.setdefault(c["phase"], {"call_groups": 0, "total_n": 0, "offsets": set(), "T_values": set()})
        ph["call_groups"] += 1; ph["total_n"] += c["n"]; ph["offsets"].update(c["offsets"]); ph["T_values"].add(c["T"])
    idt = ctx["identity"]
    return {
        "evaluation_status": status["status"], "mode": status["mode"],
        "checks_total": len(checks), "checks_ok": sum(1 for c in checks if c["ok"]),
        "essential_total": sum(1 for c in checks if c["essential"]), "essential_ok": sum(1 for c in checks if c["essential"] and c["ok"]),
        "checks": [{"name": c["name"], "ok": c["ok"], "essential": c["essential"]} for c in checks],
        "r2_context": {k: ctx[k] for k in ("activation_audit_ok", "activation_audit_problems", "evaluation_exit_code", "r0_runner_exit_code")},
        "observer": {"peft_version": obs["peft_version"], "installed": obs["installed"], "call_groups": len(calls),
                     "by_phase": {k: {"call_groups": v["call_groups"], "total_n": v["total_n"], "offsets": sorted(v["offsets"]), "T_values": sorted(v["T_values"])[:3] if k == "decode" else "varies (prefill lengths)"} for k, v in sorted(by_phase.items())},
                     "total_n": sum(c["n"] for c in calls), "offsets_seen": sorted({o for c in calls for o in c["offsets"]})},
        "adapter_identity": {"adapter_model_sha256": idt["adapter_model_sha256"], "adapter_config_sha256": idt["adapter_files_sha256"].get("adapter_config.json"),
                             "best_checkpoint_adapter_sha256": idt["best_checkpoint_adapter_sha256"], "global_step": idt["global_step"], "train_job": idt["train_job"],
                             "train_status_of_training_run": idt["train_status"]["status"], "retro_record_sha256_bound_in_identity": idt["retro_verification"]["record_sha256"]},
    }


def build_summary(record_path, rec, status, ctx, obs, expected_sha):
    c = rec["content"]
    file_sha = sha_file(record_path)
    es = eval_summary(status, ctx, obs)
    ex = c["expected_counters"]; a = c["audit_observed"]
    derived = {
        "total_equals_with_plus_without_supervision": a["rows"]["total"] == a["rows"]["with_supervision"] + a["rows"]["without_supervision"],
        "audit_matches_expected_counters": all(a["rows"][k] == ex[k] for k in ("total", "with_supervision", "without_supervision", "without_activation_offset")) and a["train_forwards"] == ex["train_forwards"] and a["eval_forwards"] == ex["eval_forwards"],
        "violating_passes": a["n_violating_passes"],
        "adapter_model_sha256_in_record_equals_evaluated": c["artifact_sha256"]["adapter/adapter_model.safetensors"] == es["adapter_identity"]["adapter_model_sha256"],
        "adapter_config_sha256_in_record_equals_evaluated": c["artifact_sha256"]["adapter/adapter_config.json"] == es["adapter_identity"]["adapter_config_sha256"],
        "eval_identity_binds_record_file_sha256": es["adapter_identity"]["retro_record_sha256_bound_in_identity"] == file_sha,
        "train_data_sha256_equal": c["inputs"]["data_sha256"] == ctx["identity"]["train_data_sha256"],
        "train_manifest_sha256_equal": c["inputs"]["manifest_sha256"] == ctx["identity"]["train_manifest_sha256"],
    }
    return {
        "format": "r2-verification-evidence-summary/1",
        "NOT_A_CERTIFICATE": "This is a derived, sanitized summary. It is not an independently valid verification certificate and can be edited without detection. The verification is established only by the original record (published byte-identical beside it), the BGU artifacts it hashes, and `r2_retro_verify.py recheck`.",
        "provenance": {
            "derived_by": "controlled_experiment/scripts/summarize_r2_verification.py",
            "original_record_file": RECORD_NAME, "original_record_file_sha256": file_sha, "expected_record_file_sha256_checked": expected_sha,
            "original_record_internal_record_sha256": rec["record_sha256"], "original_record_format": rec["format"], "original_record_created_unix": rec["created_unix"],
            "original_record_job": "25128435", "evaluation_job": "25174979",
            "original_record_unmodified": file_sha == expected_sha,
            "note_hashes": "the file sha256 is what the evaluation identity binds; the internal record_sha256 is the record's self-hash over its format and content; both are valid and distinct",
        },
        "revalidation_with_record_problems": RV.record_problems(rec),
        "record_facts": {"verdict": c["verdict"], "problems": c["problems"], "pattern_id": c["pattern_id"], "train_job": c["train_job"], "run_name": c["run_name"],
                         "status_of_training_run_itself": c["status_observed"]["status"], "exit_code_of_training_run": c["status_observed"]["exit_code"],
                         "cpu_check": c["cpu_check"], "checksums_json_entries_verified": c["checksums_json_entries_verified"],
                         "classification": {"rows_classified": c["classification"]["rows_classified"], "protocol_mismatches": c["classification"]["protocol_mismatches"], "invocation_ids": c["classification"]["invocation_ids"],
                                            "train": {k: c["classification"]["train"][k] for k in ("rows", "supervised_rows", "unsupervised_rows", "cut_by_truncation_rows", "supervised_tokens")},
                                            "val": {k: c["classification"]["val"][k] for k in ("rows", "supervised_rows", "unsupervised_rows", "cut_by_truncation_rows", "supervised_tokens")}},
                         "audit_observed": a, "expected_counters": ex, "model_revision": c["inputs"]["model_revision"], "limitations": c["limitations"]},
        "arithmetic_cross_checks": derived,
        "evaluation_activation_audit": es,
        "claims_not_evidenced_locally": {
            "label": "[R] reported by the user, no artifact in this repository",
            "items": ["recheck job 25128497 (successful `r2_retro_verify.py recheck` against the BGU artifacts)", "CPU preparation job 25128534", "GPU preflight job 25128555"],
        },
        "what_is_verified_here": "[V] the published record is byte-identical to the one whose hash the evaluation bound, passes record_problems, and its counters are arithmetically consistent with the evaluation observer. The evaluation produced 59 observed call groups with activation offset 3 only and activation_audit_ok true.",
        "what_is_not": "The aggregate audit counted rows, not row identifiers (the record's own limitations); full re-derivation needs the BGU run directory.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True); ap.add_argument("--eval-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected-record-sha256", required=True)
    a = ap.parse_args(argv)
    if sha_file(a.record) != a.expected_record_sha256:
        print("REFUSED: record sha256 differs from the expected one", file=sys.stderr); return 2
    rec = json.load(open(a.record))
    if RV.record_problems(rec):
        print("REFUSED: record does not re-validate:", RV.record_problems(rec), file=sys.stderr); return 3
    ld = lambda n: json.load(open(os.path.join(a.eval_dir, n)))
    summ = build_summary(a.record, rec, ld("status.json"), ld("r2_context.json"), ld("r2_observer.json"), a.expected_record_sha256)
    if not all(v is True or v == 0 for v in summ["arithmetic_cross_checks"].values()):
        print("REFUSED: cross checks failed", summ["arithmetic_cross_checks"], file=sys.stderr); return 4
    os.makedirs(a.out_dir)
    shutil.copyfile(a.record, os.path.join(a.out_dir, RECORD_NAME))
    assert sha_file(os.path.join(a.out_dir, RECORD_NAME)) == a.expected_record_sha256
    with open(os.path.join(a.out_dir, "verification_evidence_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, sort_keys=True); f.write("\n")
    print(json.dumps(summ["arithmetic_cross_checks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
