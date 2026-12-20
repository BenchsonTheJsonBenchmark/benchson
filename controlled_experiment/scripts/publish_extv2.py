"""Check, upload and verify the Extended Test V2 release folder as a NEW branch of the private HF dataset repository.

  python controlled_experiment/scripts/publish_extv2.py check          --release-dir release/extended-test-v2
  python controlled_experiment/scripts/publish_extv2.py upload         --release-dir release/extended-test-v2   (interactive confirmation required)
  python controlled_experiment/scripts/publish_extv2.py verify-remote  --release-dir release/extended-test-v2 --commit <hash printed by upload>

Safety: the repository must be private; `main` must be at the verified baseline commit; the branch must not exist; ONE commit with exactly the files of
PROVENANCE.json is added on the new branch; `main` and every other branch are only read (their commit ids are compared before and after). Visibility and
organization permissions are never touched. Upload is refused while the credential scan has findings that no human has reviewed.
The token is read from HF_TOKEN (never printed): fine-grained, write access to this one repository only.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import build_extv2_publication as B  # noqa: E402

COMMIT_MESSAGE = "Add Benchson Extended Test V2 (evaluation only): 2,100 frozen examples, revision 472c60324c2b, with group labels and provenance"
COMMIT_DESCRIPTION = ("Evaluation-only dataset on a separate branch. Frozen files are byte-identical to the approved archive "
                      "(sha256 c865bcf97c4af0b9d8355b80778bc04c60ece149ed0788356767f4ac7395db07). No predictions, call logs, weights or credentials. See README.md and extended_test_v2/PROVENANCE.json.")


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def local_problems(rel):
    problems = [f"release folder: {p}" for p in B.check_release(rel)]
    rep = B.credential_report(rel)
    reviewed = os.path.join(os.path.abspath(rel).rstrip("/") + ".credential_review.json")
    if rep["blocking"]:
        ok = False
        if os.path.isfile(reviewed):
            r = json.load(open(reviewed))
            want = sorted((x["file"], x["line"], x["path"], x["group"]) for x in rep["blocking"])
            ok = r.get("approved_by_human") is True and sorted(map(tuple, r.get("findings", []))) == want
        if not ok:
            problems.append(f"{len(rep['blocking'])} credential-like finding(s) need a recorded human decision ({os.path.basename(reviewed)})")
    return problems


def cmd_check(a):
    problems = local_problems(a.release_dir)
    for p in problems:
        print("  -", p)
    print("check:", "FAILED" if problems else "PASSED")
    sys.exit(1 if problems else 0)


def _api(repo):
    import hf_baseline as hfb
    hfb._refuse_original(repo)
    hub = hfb._hub()
    return hfb, hub, hub.HfApi(token=hfb._token())


def _heads(api, repo):
    refs = api.list_repo_refs(repo, repo_type="dataset")
    return {b.name: b.target_commit for b in refs.branches}


def _main_problems(api, repo, heads):
    """main must be the baseline commit or a later commit whose history contains it (the evaluation/ upload); the baseline tree must be the six original data files plus cards."""
    ps = []
    head = heads.get("main")
    if head not in B.ACCEPTED_MAIN_HEADS:
        ps.append(f"main is at {head}, expected one of the reviewed heads {', '.join(B.ACCEPTED_MAIN_HEADS)}")
    hist = [c.commit_id for c in api.list_repo_commits(repo, repo_type="dataset", revision="main")]
    if B.BASE_COMMIT not in hist:
        ps.append(f"the baseline commit {B.BASE_COMMIT} is not in the history of main")
    base = {t.path for t in api.list_repo_tree(repo, repo_type="dataset", revision=B.BASE_COMMIT, recursive=True) if getattr(t, "size", None) is not None}
    missing = [f for f in B.INHERITED_DELETE if f not in base]
    if missing:
        ps.append(f"inherited data files not found in the baseline commit: {missing}")
    return ps


def cmd_upload(a):
    problems = local_problems(a.release_dir)
    if problems:
        sys.exit("local checks failed: " + "; ".join(problems))
    hfb, hub, api = _api(a.repo_id)
    ps = hfb._auth_problems(api, a.repo_id, a.allow_broad_token)
    info = api.dataset_info(a.repo_id)
    if not info.private:
        ps.append("the repository is PUBLIC; this tool never changes visibility")
    before = _heads(api, a.repo_id)
    ps += _main_problems(api, a.repo_id, before)
    if B.BRANCH in before:
        ps.append(f"branch {B.BRANCH} already exists; nothing is overwritten")
    hfb._report(ps, "pre-upload checks")
    prov = json.load(open(os.path.join(a.release_dir, B.ROOT, "PROVENANCE.json")))
    plan = sorted(set(prov["files"]) | {f"{B.ROOT}/PROVENANCE.json"})
    print(f"\nInherited files that this commit DELETES on the new branch only: {list(B.INHERITED_DELETE)}")
    print(f"About to create branch {B.BRANCH} from the verified baseline commit {B.BASE_COMMIT} (main is NOT the branch point) in {a.repo_id} (private) with ONE commit of {len(plan)} files:")
    for f in plan:
        print(f"   {f}  ({os.path.getsize(os.path.join(a.release_dir, f))} bytes)")
    print("Existing branches (read only):", {k: v[:12] for k, v in before.items()})
    if not sys.stdin.isatty():
        sys.exit("Interactive confirmation required (run this in a terminal).")
    want = f"{a.repo_id}:{B.BRANCH}"
    if input(f"Type '{want}' to upload: ").strip() != want:
        sys.exit("Not confirmed. Nothing was uploaded.")
    api.create_branch(a.repo_id, branch=B.BRANCH, repo_type="dataset", revision=B.BASE_COMMIT, exist_ok=False)
    try:
        commit = api.upload_folder(repo_id=a.repo_id, repo_type="dataset", folder_path=a.release_dir, revision=B.BRANCH,
                                   ignore_patterns=[".DS_Store", "**/.DS_Store"], delete_patterns=list(B.INHERITED_DELETE), commit_message=COMMIT_MESSAGE, commit_description=COMMIT_DESCRIPTION)
    except BaseException as e:
        print(f"\nUPLOAD FAILED after the branch was created ({hfb._err(e)}). Branch {B.BRANCH} exists as a copy of main and was NOT deleted.", file=sys.stderr)
        raise
    after = _heads(api, a.repo_id)
    sha = getattr(commit, "oid", None) or after[B.BRANCH]
    changed = {k for k in before if after.get(k) != before[k]}
    receipt = {"repo": a.repo_id, "branch": B.BRANCH, "commit": sha, "main_before": before["main"], "main_after": after["main"], "other_branches_changed": sorted(changed),
               "uploaded": _now(), "files": plan, "deleted_on_branch": list(B.INHERITED_DELETE)}
    with open(os.path.abspath(a.release_dir).rstrip("/") + ".upload_receipt.json", "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1)
    print(f"\nUploaded. Branch commit: {sha}\nbranches changed besides the new one: {sorted(changed) or 'none'}")
    print("Next: python controlled_experiment/scripts/publish_extv2.py verify-remote --release-dir", a.release_dir, "--commit", sha)


def cmd_verify_remote(a):
    local = local_problems(a.release_dir)
    hfb, hub, api = _api(a.repo_id)
    sha = a.commit or _heads(api, a.repo_id).get(B.BRANCH)
    problems = [f"local: {p}" for p in local]
    info = api.dataset_info(a.repo_id)
    if not info.private:
        problems.append("the repository is PUBLIC")
    heads = _heads(api, a.repo_id)
    if heads.get(B.BRANCH) != sha:
        problems.append(f"branch {B.BRANCH} is not at {sha}")
    problems += _main_problems(api, a.repo_id, heads)
    prov = json.load(open(os.path.join(a.release_dir, B.ROOT, "PROVENANCE.json")))
    want = set(prov["files"]) | {f"{B.ROOT}/PROVENANCE.json", "README.md"}
    tree = {t.path: t for t in api.list_repo_tree(a.repo_id, repo_type="dataset", revision=sha, recursive=True) if getattr(t, "size", None) is not None}
    base_tree = {t.path for t in api.list_repo_tree(a.repo_id, repo_type="dataset", revision=B.BASE_COMMIT, recursive=True) if getattr(t, "size", None) is not None}
    expected = (base_tree - set(B.INHERITED_DELETE)) | want
    expected_cmp = {p for p in expected if p != ".gitattributes"}
    got = {p for p in tree if p != ".gitattributes"}
    if got != expected_cmp:
        problems.append(f"file set of the branch differs from the plan: unexpected {sorted(got - expected_cmp)}, missing {sorted(expected_cmp - got)}")
    for f in B.INHERITED_DELETE:
        if f in tree:
            problems.append(f"inherited data file still on the branch: {f}")
    want = sorted(want)
    cache = tempfile.mkdtemp(prefix="extv2_verify_")
    try:
        for name in want:
            if name not in tree:
                continue
            got = hub.hf_hub_download(a.repo_id, name, repo_type="dataset", revision=sha, cache_dir=cache, token=hfb._token())
            h = B.sha256_file(got)
            if h != B.sha256_file(os.path.join(a.release_dir, name)):
                problems.append(f"{name}: sha256 differs from the release folder")
            else:
                print(f"  ok  {name}  {h[:16]}")
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    out = {"repo": a.repo_id, "branch": B.BRANCH, "commit": sha, "main": heads.get("main"), "private": bool(info.private), "checked": _now(),
           "result": "FAIL" if problems else "PASS", "problems": problems}
    with open(os.path.abspath(a.release_dir).rstrip("/") + ".verify_receipt.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    hfb._report(problems, "verify-remote")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("upload", cmd_upload), ("verify-remote", cmd_verify_remote)):
        p = sub.add_parser(name)
        p.add_argument("--release-dir", default="release/extended-test-v2")
        p.add_argument("--repo-id", default=B.REPO_ID)
        p.add_argument("--allow-broad-token", action="store_true")
        if name == "verify-remote":
            p.add_argument("--commit")
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
