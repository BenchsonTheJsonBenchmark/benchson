"""Model preparation helpers for the BGU extension generation (stdlib; huggingface_hub is imported only when needed).

    check          storage, permissions and any readable existing cache of the two models (read-only)
    latest         the CURRENT revision of each model repository on Hugging Face (network; compare with the pins)
    download       fetch the pinned revision into an approved persistent cache (network; run on a node with internet)
    verify         compare every downloaded file of the pinned revision with Hugging Face's own size and sha256 (network, reads all weights)
    resolve        print the local snapshot path of a role's pinned revision, or exit 11 if it is incomplete (used by sbatch)

Nothing here ever deletes anything or touches /storage/cluster/llm (it is not searched, and its permissions are not
bypassed). The pins below were read from stored web copies of the model pages, so `latest` must be run on BGU and any
difference decided by the user before the download.
"""
import argparse
import json
import os
import shutil
import stat
import sys

MODELS = {
    "generator": {"repo_id": "openai/gpt-oss-120b", "revision": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
                  "ignore_patterns": ["original/*", "metal/*"],   # duplicate weight copies for other runtimes
                  "approx_gb": 65, "env_revision": "GEN_REVISION"},
    "validator": {"repo_id": "Qwen/Qwen3.5-35B-A3B-FP8", "revision": "9d1823d2dee688a6b25e77009dc727688c44936e",
                  "ignore_patterns": [], "approx_gb": 43, "env_revision": "VAL_REVISION"},
}
FORBIDDEN_SEARCH_ROOT = "/storage/cluster/llm"
MARGIN_GB = 20


def revision_of(role):
    spec = MODELS[role]
    return os.environ.get(spec["env_revision"]) or spec["revision"]


def check_cache_dir(path, must_exist=True):
    """Same rules as the sbatch scripts: an existing real directory, owned by the caller, not group/world writable."""
    problems = []
    if not os.path.isabs(path):
        return ["not an absolute path"]
    if not os.path.exists(path):
        return ["does not exist (it is never created by these tools)"] if must_exist else []
    if os.path.islink(path) or not os.path.isdir(path):
        problems.append("must be a real directory, not a symlink")
    info = os.stat(path)
    if info.st_uid != os.getuid():
        problems.append("not owned by you")
    if not os.access(path, os.W_OK):
        problems.append("not writable")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        problems.append("group- or world-writable")
    return problems


def snapshot_problems(path, revision):
    out = []
    if os.path.basename(path.rstrip("/")) != revision:
        out.append("snapshot directory is not the pinned revision")
    for name in ("config.json", "tokenizer_config.json"):
        if not os.path.isfile(os.path.join(path, name)):
            out.append(f"{name} missing")
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        shards = set(json.load(open(index))["weight_map"].values())
    else:
        shards = {n for n in os.listdir(path) if n.endswith(".safetensors")} if os.path.isdir(path) else set()
        if not shards:
            out.append("no safetensors weights")
    for name in sorted(shards):
        f = os.path.join(path, name)
        if not os.path.exists(f) or os.path.getsize(f) == 0:   # exists() follows the cache symlink into blobs/
            out.append(f"weight file missing or empty: {name}")
    return out


def local_snapshot(role, cache_dir):
    from huggingface_hub import snapshot_download
    spec = MODELS[role]
    return snapshot_download(repo_id=spec["repo_id"], revision=revision_of(role), cache_dir=cache_dir,
                             local_files_only=True, ignore_patterns=spec["ignore_patterns"] or None)


def cmd_resolve(args):
    try:
        path = local_snapshot(args.role, args.cache_dir)
    except Exception as e:
        print(f"{args.role}: not in the cache ({type(e).__name__}); run the download step first", file=sys.stderr)
        return 11
    bad = snapshot_problems(path, revision_of(args.role))
    if bad:
        print(f"{args.role}: snapshot incomplete: " + "; ".join(bad[:4]), file=sys.stderr)
        return 11
    print(path)
    return 0


def verify_files(snapshot, siblings, ignore_patterns):
    """siblings: [(filename, size, sha256-or-None)] of the PINNED revision. Returns (checked, problems)."""
    import fnmatch
    import hashlib
    checked, problems = 0, []
    for name, size, sha in siblings:
        if any(fnmatch.fnmatch(name, pat) for pat in ignore_patterns):
            continue
        path = os.path.join(snapshot, name)
        if not os.path.exists(path):
            problems.append(f"missing: {name}")
            continue
        if size is not None and os.path.getsize(path) != size:
            problems.append(f"size differs: {name}")
            continue
        if sha:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            if h.hexdigest() != sha:
                problems.append(f"sha256 differs: {name}")
                continue
        checked += 1
    return checked, problems


def cmd_verify(args):
    from huggingface_hub import HfApi
    roles = list(MODELS) if args.role == "all" else [args.role]
    rc = 0
    for role in roles:
        spec, revision = MODELS[role], revision_of(role)
        info = HfApi().model_info(spec["repo_id"], revision=revision, files_metadata=True)
        if info.sha != revision:
            print(f"{role}: Hugging Face resolved {revision} to {info.sha}", file=sys.stderr)
            rc = 11
            continue
        siblings = [(f.rfilename, f.size, getattr(getattr(f, "lfs", None), "sha256", None)) for f in info.siblings]
        snapshot = local_snapshot(role, args.cache_dir)
        checked, problems = verify_files(snapshot, siblings, spec["ignore_patterns"])
        print(f"{role}: {checked} files verified against Hugging Face metadata at {revision}; problems: {problems[:5] or 'none'}")
        rc = rc or (11 if problems else 0)
    return rc


def cmd_latest(args):
    from huggingface_hub import HfApi
    out = {}
    for role, spec in MODELS.items():
        info = HfApi().model_info(spec["repo_id"])
        out[role] = {"repo_id": spec["repo_id"], "current_sha": info.sha, "pinned": revision_of(role),
                     "same": info.sha == revision_of(role)}
    print(json.dumps(out, indent=1))
    return 0


def cmd_download(args):
    problems = check_cache_dir(args.cache_dir)
    if problems:
        print("cache dir refused: " + "; ".join(problems), file=sys.stderr)
        return 10
    roles = list(MODELS) if args.role == "all" else [args.role]
    need = sum(MODELS[r]["approx_gb"] for r in roles) + MARGIN_GB
    free = shutil.disk_usage(args.cache_dir).free / 1e9
    print(f"free in cache dir: {free:.0f} GB; need about {need} GB (weights {need - MARGIN_GB} + margin {MARGIN_GB})")
    if free < need and not args.dry_run:
        print("not enough free space; nothing was downloaded", file=sys.stderr)
        return 10
    if args.dry_run:
        for r in roles:
            print(f"would download {MODELS[r]['repo_id']} @ {revision_of(r)} ignoring {MODELS[r]['ignore_patterns']}")
        return 0
    from huggingface_hub import snapshot_download
    for r in roles:
        spec = MODELS[r]
        path = snapshot_download(repo_id=spec["repo_id"], revision=revision_of(r), cache_dir=args.cache_dir,
                                 ignore_patterns=spec["ignore_patterns"] or None)
        bad = snapshot_problems(path, revision_of(r))
        if bad:
            print(f"{r}: INCOMPLETE: " + "; ".join(bad[:4]), file=sys.stderr)
            return 11
        print(f"{r}: complete at {path}")
    return 0


def cmd_check(args):
    report = {"cache_dir": args.cache_dir, "pins": {r: {"repo_id": s["repo_id"], "revision": revision_of(r),
                                                          "approx_gb": s["approx_gb"]} for r, s in MODELS.items()}}
    anchor = args.cache_dir if os.path.exists(args.cache_dir) else os.path.dirname(args.cache_dir.rstrip("/")) or "/"
    usage = shutil.disk_usage(anchor)
    report["free_gb_at_cache_dir_filesystem"] = round(usage.free / 1e9, 1)
    report["cache_dir_problems"] = check_cache_dir(args.cache_dir)
    report["required_gb"] = sum(s["approx_gb"] for s in MODELS.values()) + MARGIN_GB
    candidates = [args.cache_dir, os.environ.get("HF_HUB_CACHE"), os.path.join(os.environ.get("HF_HOME", ""), "hub") if os.environ.get("HF_HOME") else None,
                  os.path.expanduser("~/.cache/huggingface/hub")] + list(args.also or [])
    found = []
    for base in dict.fromkeys(c for c in candidates if c):
        if os.path.abspath(base).startswith(FORBIDDEN_SEARCH_ROOT):
            found.append({"cache": base, "skipped": "never searched (access must not be bypassed)"})
            continue
        for role, spec in MODELS.items():
            snap_root = os.path.join(base, "models--" + spec["repo_id"].replace("/", "--"), "snapshots")
            try:
                revisions = sorted(os.listdir(snap_root)) if os.path.isdir(snap_root) else []
            except PermissionError:
                found.append({"cache": base, "role": role, "unreadable": True})
                continue
            for rev in revisions:
                bad = snapshot_problems(os.path.join(snap_root, rev), rev)
                found.append({"cache": base, "role": role, "revision": rev, "is_pinned": rev == revision_of(role),
                              "complete": not bad, "problems": bad[:3]})
    report["existing_snapshots"] = found
    print(json.dumps(report, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("latest", cmd_latest), ("download", cmd_download), ("resolve", cmd_resolve), ("verify", cmd_verify)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name != "latest":
            p.add_argument("--cache-dir", required=True)
        if name in ("download", "resolve", "verify"):
            p.add_argument("--role", choices=(["all"] if name != "resolve" else []) + list(MODELS), required=True)
        if name == "download":
            p.add_argument("--dry-run", action="store_true")
        if name == "check":
            p.add_argument("--also", nargs="*", help="further cache directories to inspect (read-only)")
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
