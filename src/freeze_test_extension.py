"""Assembles and validates the frozen Benchson V2 extended test set (offline: no model, no network, no upload).

    python3 src/freeze_test_extension.py assemble --run-dir outputs/extended_test_v2/run1 --out-dir outputs/extended_test_v2/dataset
    python3 src/freeze_test_extension.py validate --dataset-dir outputs/extended_test_v2/dataset [--source-root <r1 inputs>]

`assemble` refuses an incomplete run and a non-empty output folder. `validate` exits 1 if any hard check fails.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data_generation import extension_check as chk
from data_generation import extension_plan as plan
from build_extension_manifests import known_exclusions, train_val_sets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("assemble", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--repo-root", default=os.getcwd())
        p.add_argument("--frozen-dir", default="outputs/extended_test_v2/frozen")
        p.add_argument("--release-dir", default="release/scale-only-7k")
    sub.choices["assemble"].add_argument("--run-dir", required=True)
    sub.choices["assemble"].add_argument("--out-dir", required=True)
    sub.choices["validate"].add_argument("--dataset-dir", required=True)
    sub.choices["validate"].add_argument("--source-root", default=None, help="R1 input tree (exact R0/R1 train+validation hashes); "
                                                   "REQUIRED for the real dataset, without it the 7K release train rows are used (superset)")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.repo_root)
    frozen, release = os.path.join(root, args.frozen_dir), os.path.join(root, args.release_dir)
    retained_doc = json.load(open(os.path.join(frozen, "retained_originals.json"), encoding="utf-8"))
    if args.cmd == "assemble":
        gen = json.load(open(os.path.join(frozen, "generation_candidates.json"), encoding="utf-8"))
        meta = {"jsb_revision": gen.get("jsb_revision"), "frozen_dir": args.frozen_dir,
                "frozen_sha256sums": open(os.path.join(frozen, "FROZEN_SHA256SUMS.txt"), encoding="utf-8").read()}
        manifest = chk.assemble(os.path.abspath(args.run_dir), retained_doc, release, os.path.abspath(args.out_dir), meta, root)
        print(json.dumps({"dataset_revision": manifest["dataset_revision"], "n_examples": manifest["n_examples"],
                          "per_family": manifest["per_family"], "n_original": manifest["n_original"], "n_new": manifest["n_new"]}, indent=1))
        return 0
    gen = json.load(open(os.path.join(frozen, "generation_candidates.json"), encoding="utf-8"))
    ext = json.load(open(os.path.join(frozen, "external_jsb_pool.json"), encoding="utf-8"))
    tv_hashes, _, tv_info = train_val_sets(args.source_root, root, release)
    known, _, _ = known_exclusions(root, release)
    target = retained_doc.get("target_per_family")
    report = chk.validate(os.path.abspath(args.dataset_dir), release, retained_doc, tv_hashes, ext, gen, known_hashes=known,
                          target=target, total_per_family=retained_doc.get("total_per_family", plan.TOTAL_PER_FAMILY))
    print(json.dumps({"train_val_source": tv_info}))
    print(json.dumps({"ok": report["ok"], "checks": {k: v["ok"] for k, v in report["checks"].items()}}, indent=1))
    for k, v in report["checks"].items():
        if not v["ok"]:
            print("FAILED", k, json.dumps(v["detail"], default=str)[:600])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
