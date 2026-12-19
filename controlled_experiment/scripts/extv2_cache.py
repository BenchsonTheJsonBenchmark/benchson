"""Persistent lm-eval response cache for the Extended Test Set V2 evaluation (base, r0, r1 only; NEVER r2).

Why: lm-eval writes its per-example samples only at the very end, so a preempted job loses all inference. lm-eval's own `--use_cache <prefix>` stores every generated response in a sqlite
file as soon as its batch finishes (CacheHook.add_partial, autocommit). A restarted run with the same command re-uses those responses and generates only the missing ones; the final
validation (all 2,100 example ids, prompt/target hashes, 21 tasks, decoding arguments) is unchanged because it reads the samples lm-eval writes at the end.

What lm-eval's cache key contains: sha256 of (the fully rendered chat prompt, the generation arguments). It does NOT contain the model, adapter, tokenizer or runtime. This module therefore binds
every cache directory to a complete identity record (model revision and snapshot files, tokenizer/chat-template files, adapter sha256, dataset revision, decoding configuration, runtime versions)
and refuses to use a directory whose identity differs. Caches are never shared between kinds or adapters. R2 is excluded because its activation audit needs a real forward pass for every document.

Single writer: an O_EXCL lock file in the cache directory (job id, host, pid). The lock is never auto-broken while its job is still known to Slurm.
Numerical note: after a resume the remaining requests are batched differently from an uninterrupted run (batch 8, bf16, left padding); responses taken from the cache are bit-identical to what the
interrupted run produced, responses generated after the resume can differ in rare tokens. This is recorded in the run status, never hidden.
"""
import hashlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import extv2_eval as X  # noqa: E402
import smoke_plan as P  # noqa: E402

FORMAT = "extv2-response-cache/1"
CACHE_KINDS = ("base", "r0", "r1")                   # r2 is deliberately absent
RUNTIME_PACKAGES = ("lm_eval", "transformers", "peft", "torch", "accelerate", "tokenizers", "sqlitedict")
TOKENIZER_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                   "chat_template.jinja", "chat_template.json")
DB_NAME = "responses_rank0.db"                       # lm-eval appends _rank<rank>.db to the --use_cache prefix
PREFIX_NAME = "responses"
COUNTS_RE = re.compile(r"Cached requests: (\d+), Requests remaining: (\d+)")


class CacheError(Exception):
    pass


def runtime_versions():
    from importlib import metadata
    out = {}
    for n in RUNTIME_PACKAGES:
        try:
            out[n] = metadata.version(n.replace("_", "-") if n == "lm_eval" else n)
        except metadata.PackageNotFoundError:
            try:
                out[n] = metadata.version(n)
            except metadata.PackageNotFoundError:
                out[n] = None
    return out


def identity(kind, adapter_dir, snapshot_dir, margs, versions=None):
    """Complete identity of the model + data + decoding + runtime a cached response belongs to. Raises CacheError when it cannot be established."""
    if kind not in CACHE_KINDS:
        raise CacheError(f"response caching is not allowed for kind {kind!r} (r2 needs real forward passes for its activation audit)")
    probs = P.snapshot_problems(snapshot_dir)
    if probs:
        raise CacheError("base model snapshot incomplete: " + "; ".join(probs[:3]))
    if (kind == "base") != (not adapter_dir):
        raise CacheError("an adapter is required for r0/r1 and forbidden for base")
    prov = E.model_provenance(snapshot_dir)
    small = {n: P.sha256_file(os.path.join(snapshot_dir, n)) for n in TOKENIZER_FILES if os.path.isfile(os.path.join(snapshot_dir, n))}
    return {"format": FORMAT, "kind": kind, "model": P.MODEL, "model_revision": P.REVISION,
            "snapshot": {"refs_main": prov["refs_main"], "files": {n: v["blob"] + ":" + str(v["size"]) for n, v in prov["files"].items()}, "tokenizer_and_config_sha256": small},
            "adapter_sha256": E.adapter_snapshot(adapter_dir) if adapter_dir else None,
            "dataset_revision": X.DATASET_REVISION, "dataset_frozen_sha256": X.FROZEN_SHA256,
            "decoding": {"generation_kwargs": X.V2_GEN_KWARGS, "batch_size": E.BATCH_SIZE, "model_args": margs, "apply_chat_template": True, "task_group": "benchson_tiers"},
            "runtime": versions if versions is not None else runtime_versions()}


def identity_sha(ident):
    return hashlib.sha256(json.dumps(ident, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()


def cache_dir_for(base, kind, ident):
    return os.path.join(base, f"{kind}-{identity_sha(ident)[:16]}")


def prefix(cache_dir):
    return os.path.join(cache_dir, PREFIX_NAME)


def open_cache_dir(base, kind, ident):
    """Creates (or re-opens) the identity-bound cache directory. A directory whose recorded identity differs byte for byte from `ident` is refused."""
    d = cache_dir_for(base, kind, ident)
    os.makedirs(base, exist_ok=True)
    rec = os.path.join(d, "identity.json")
    text = json.dumps(ident, sort_keys=True, indent=1) + "\n"
    try:
        os.mkdir(d)
    except FileExistsError:
        pass
    try:
        with open(rec, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        with open(rec, encoding="utf-8") as f:
            same = f.read() == text
        if not same:
            raise CacheError(f"cache directory {d} holds a different identity record (refusing to reuse it)")
    return d


# ---------------------------------------------------------------- single-writer lock
def _squeue_running(job_id):
    """True when Slurm still knows the job; True too when that cannot be determined (never break a lock on doubt)."""
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return True
    return r.returncode != 0 or bool(r.stdout.strip())


def acquire_lock(cache_dir, job_id, restart, run_id, still_running=_squeue_running):
    path = os.path.join(cache_dir, "LOCK")
    me = {"job_id": str(job_id), "restart": int(restart), "run_id": run_id, "host": socket.gethostname(), "pid": os.getpid(), "time_unix": time.time()}
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                with open(path, encoding="utf-8") as f:
                    holder = json.load(f)
            except (OSError, ValueError):
                raise CacheError(f"cache lock {path} exists and is unreadable; resolve by hand")
            if str(holder.get("job_id")) == str(job_id) and holder.get("restart") != me["restart"]:
                pass                                              # a requeued attempt of the same job: the previous attempt is dead
            elif still_running(holder.get("job_id")):
                raise CacheError(f"cache is locked by job {holder.get('job_id')} on {holder.get('host')} (still known to Slurm, or unknown); not writing")
            stale = f"{path}.stale.{int(time.time())}.{os.getpid()}"
            try:
                os.rename(path, stale)                            # only one contender wins this rename
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(me, f)
            f.flush()
            os.fsync(f.fileno())
        return {"path": path, "me": me}
    raise CacheError("could not take the cache lock")


def release_lock(lock):
    try:
        with open(lock["path"], encoding="utf-8") as f:
            mine = json.load(f) == lock["me"]
        if mine:
            os.remove(lock["path"])
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------- database
def inspect_db(cache_dir):
    """Opens the sqlite file normally (so SQLite rolls back an interrupted write itself), runs integrity_check and counts entries. Never modifies data."""
    p = os.path.join(cache_dir, DB_NAME)
    if not os.path.exists(p):
        return {"exists": False, "entries": 0, "integrity": "ok", "journal_leftover": False}
    con = sqlite3.connect(p, timeout=60)
    try:
        integ = con.execute("PRAGMA integrity_check").fetchone()[0]
        tab = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='unnamed'").fetchone()
        n = con.execute("SELECT COUNT(*) FROM unnamed").fetchone()[0] if tab else 0
    except sqlite3.DatabaseError as e:
        return {"exists": True, "entries": None, "integrity": f"error: {e}", "journal_leftover": os.path.exists(p + "-journal")}
    finally:
        con.close()
    return {"exists": True, "entries": n, "integrity": integ, "journal_leftover": os.path.exists(p + "-journal")}


def parse_counts(log_text):
    return [{"cached": int(a), "remaining": int(b)} for a, b in COUNTS_RE.findall(log_text)]


def append_attempt(cache_dir, rec):
    with open(os.path.join(cache_dir, "attempts.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def attempts(cache_dir):
    p = os.path.join(cache_dir, "attempts.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def accounting(counts, db_before, db_after, total_expected=X.TOTAL_ROWS):
    """Request-level numbers (lm-eval requests answered from the cache vs generated now) kept apart from the number of unique example ids, which only the final validation can state."""
    tot = sum(c["cached"] + c["remaining"] for c in counts) if counts else None
    out = {"requests_total": tot, "requests_from_cache": sum(c["cached"] for c in counts) if counts else None,
           "requests_generated_now": sum(c["remaining"] for c in counts) if counts else None,
           "db_entries_before": db_before.get("entries"), "db_entries_after": db_after.get("entries")}
    probs = []
    if counts and tot != total_expected:
        probs.append(f"lm-eval reports {tot} requests, expected {total_expected}")
    if not counts:
        out["warning"] = "lm-eval log has no cache request counts"
    return out, probs


# ---------------------------------------------------------------- filesystem suitability (CPU job)
def _fs_type(path):
    try:
        return subprocess.run(["stat", "-f", "-c", "%T", path], capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


_KILL_CHILD = r"""
import sqlite3, sys, time
con = sqlite3.connect(sys.argv[1], timeout=60)
con.execute("CREATE TABLE IF NOT EXISTS unnamed (key TEXT PRIMARY KEY, value BLOB)")
con.commit()
i = 0
while True:
    con.execute("INSERT OR REPLACE INTO unnamed VALUES (?, ?)", (f"k{i}", b"x" * 40000))
    con.commit()
    i += 1
    print(i, flush=True)
"""


def fs_check(base):
    """Suitability of the directory that will hold response caches: sqlite write/commit/reopen, SIGKILL during commits (the rolled-back file must pass integrity_check and keep every
    acknowledged commit), O_EXCL lock, and the journal mode (the default rollback journal; WAL is never used because it is unsafe on network filesystems)."""
    import shutil
    import signal
    os.makedirs(base, exist_ok=True)
    tmp = os.path.join(base, f"_fscheck_{os.getpid()}")
    os.mkdir(tmp)
    rep = {"directory": base, "filesystem_type": _fs_type(base), "sqlite_version": sqlite3.sqlite_version, "problems": []}
    try:
        db = os.path.join(tmp, "plain.db")
        con = sqlite3.connect(db, timeout=60)
        rep["journal_mode"] = con.execute("PRAGMA journal_mode").fetchone()[0]
        con.execute("CREATE TABLE unnamed (key TEXT PRIMARY KEY, value BLOB)")
        for i in range(300):
            con.execute("INSERT INTO unnamed VALUES (?, ?)", (f"k{i}", b"y" * 1000))
            con.commit()
        con.close()
        con = sqlite3.connect(db)
        rep["roundtrip_entries"] = con.execute("SELECT COUNT(*) FROM unnamed").fetchone()[0]
        con.close()
        if rep["roundtrip_entries"] != 300:
            rep["problems"].append("sqlite round trip lost entries")
        if str(rep["journal_mode"]).lower() == "wal":
            rep["problems"].append("journal mode is WAL (unsafe on network filesystems)")
        try:
            from sqlitedict import SqliteDict
            d = SqliteDict(os.path.join(tmp, "sd.db"), autocommit=True)
            for i in range(50):
                d[f"h{i}"] = f"response {i}"
            d.close()
            d = SqliteDict(os.path.join(tmp, "sd.db"))
            rep["sqlitedict_entries"] = len(d)
            d.close()
            if rep["sqlitedict_entries"] != 50:
                rep["problems"].append("sqlitedict round trip lost entries")
        except ImportError:
            rep["problems"].append("sqlitedict is not installed in this environment (lm-eval --use_cache needs it)")
        kdb = os.path.join(tmp, "killed.db")
        child = subprocess.Popen([sys.executable, "-I", "-c", _KILL_CHILD, kdb], stdout=subprocess.PIPE, text=True)
        acked = 0
        t0 = time.time()
        while acked < 60 and time.time() - t0 < 120:
            line = child.stdout.readline()
            if not line:
                break
            acked = int(line)
        child.send_signal(signal.SIGKILL)
        child.wait()
        child.stdout.close()
        con = sqlite3.connect(kdb, timeout=60)
        integ = con.execute("PRAGMA integrity_check").fetchone()[0]
        n = con.execute("SELECT COUNT(*) FROM unnamed").fetchone()[0]
        con.close()
        rep.update({"sigkill_acknowledged_commits": acked, "sigkill_entries_after_recovery": n, "sigkill_integrity": integ})
        if integ != "ok" or n < acked or acked < 1:
            rep["problems"].append("SIGKILL recovery check failed")
        lk = os.path.join(tmp, "LOCK")
        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        try:
            os.close(os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            rep["problems"].append("O_EXCL lock creation did not refuse a second creator")
        except FileExistsError:
            rep["exclusive_lock"] = "ok"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rep["ok"] = not rep["problems"]
    return rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Check that a directory is suitable for the V2 sqlite response caches")
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    rep = fs_check(a.dir)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
