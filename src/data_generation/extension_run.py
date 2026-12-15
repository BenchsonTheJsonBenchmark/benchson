"""Resumable, quota-driven generation of the NEW rows of the Benchson V2 extended test set.

It reuses `BenchmarkBuilder._process_schema` unchanged (same prompts, same deterministic gates, same round-trip gates),
and adds only what a fixed 2,100-row design needs:

* explicit (family x tier) quotas, filled by ACCEPTED rows (not by a number of attempts);
* partial acceptance: a schema may be accepted for Create but not for Fix / Modify; each family keeps its own open slots;
* deterministic candidate order from the frozen manifest, primary -> reserve -> fallback reserve (no random choice);
* one attempt per candidate, ever: the append-only ledger is the source of truth, a finished candidate is never re-sent;
* a candidate whose attempt was interrupted (process killed after `start`, before `finish`) is NOT retried unless
  `retry_interrupted` is set, so a crash cannot silently double the paid calls of that candidate;
* the fixed fallback policy of `extension_plan` when the `schemas` tier runs out of candidates;
* complete per-example provenance and per-(tier, family, stage) rejection statistics.

Run directory layout (all append-only except `checkpoint.json`, which is replaced atomically):
  run_state.json  ledger.jsonl  accepted.jsonl  checkpoint.json  run_summary.json  run.lock
"""
import concurrent.futures
import datetime
import hashlib
import json
import os
import random
import threading
from collections import Counter, defaultdict

from data_generation import extension_plan as plan
from data_generation.anchor import schema_size_bytes
from data_generation.published import canon_hash, encode_record, record_id

RUN_ORDER = ("schemas", "Kubernetes", "Github_hard", "Snowplow", "Glaiveai2K", "Github_medium", "Github_easy")
GATE_KEYS = ("deterministic_gates", "min_populated_fields", "grounding_threshold", "round_trip", "round_trip_threshold",
             "max_build_attempts", "naturalize_instruction", "naturalize_attempts")


class RunError(RuntimeError):
    pass


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row_identity(source_kind, tier, origin_id):
    """(source, subset, name) written into the new row, following the conventions of the 450 originals:
    JSB tiers use source 'jsonschemabench' + subset; the `schemas` tier uses source 'schemas', subset None and the
    SchemaStore name as `name` (so lm-eval groups it into the `schemas` tier). The true origin stays in the provenance."""
    if tier == "schemas":
        name = origin_id[len("schemas__"):] if origin_id.startswith("schemas__") else origin_id
        return "schemas", None, name
    return "jsonschemabench", tier, origin_id


def content_key(family, record):
    parts = {"create": ("reference_json", "description"), "fix": ("valid_json", "erroneous_json"),
             "modify": ("data", "instructions", "ground_truth")}[family]
    return family + ":" + _sha(json.dumps([record.get(k) for k in parts], sort_keys=True, default=str))


def example_id(family, tier, record):
    return f"bx2__{family}__{tier}__{record_id(record)}"


class Ledger:
    """Append-only JSONL event log (fsync per event)."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, event):
        line = json.dumps({"t": _now(), **event}, sort_keys=True, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read(self):
        if not os.path.isfile(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


class ExtensionRun:

    def __init__(self, run_dir, manifest, candidate_schemas, retained, builder, llm, gates, *, validator=None,
                 provenance=None, concurrency=1, seed=0, retry_interrupted=False,
                 max_fallback_per_family_tier=plan.DEFAULT_MAX_FALLBACK_PER_FAMILY_TIER, target=None,
                 total_per_family=plan.TOTAL_PER_FAMILY, stop_after_candidates=None, long_target=None):
        """manifest: frozen generation manifest; candidate_schemas: {candidate_id: schema};
        retained: {family: [row, ...]} the retained original rows (parsed); builder: a BenchmarkBuilder;
        llm / validator: providers (the validator may be None to use the builder model, as the builder does)."""
        self.dir = run_dir
        self.manifest = manifest
        self.schemas = candidate_schemas
        self.retained = retained
        self.builder = builder
        self.llm = llm
        self.validator = validator
        self.gates = dict(gates)
        self.concurrency = max(1, int(concurrency))
        self.seed = seed
        self.retry_interrupted = retry_interrupted
        self.max_fb = max_fallback_per_family_tier
        self.total_per_family = total_per_family
        self.target = plan.check_targets(target, total_per_family)
        self.stop_after = stop_after_candidates
        self.provenance = provenance or {}
        # the builder's round-trip gates call `_validator`; build() normally sets it, this runner does not call build()
        builder._validator = validator or llm
        os.makedirs(run_dir, exist_ok=True)
        self.ledger = Ledger(os.path.join(run_dir, "ledger.jsonl"))
        self.accepted_path = os.path.join(run_dir, "accepted.jsonl")
        self._lock = threading.Lock()

        self.by_ts = defaultdict(list)            # (tier, stratum) -> candidates in rank order
        for c in sorted(manifest["candidates"], key=lambda c: (c["tier"], c.get("stratum", "short"), c["rank"])):
            self.by_ts[(c["tier"], c.get("stratum", "short"))].append(c)
        self.cand = {c["candidate_id"]: c for c in manifest["candidates"]}
        self._check_schemas()

        # state rebuilt from the ledger / accepted rows
        self.quota = {f: dict(self.target) for f in plan.FAMILIES}
        self.have_retained = {f: Counter(plan.tier_of_row(r) for r in retained[f]) for f in plan.FAMILIES}
        # long stratum: rows above plan.LONG_THRESHOLD_BYTES. long_target counts ALL long rows of a family and tier
        # (retained + new); without it every candidate is treated as one short stratum (the original behaviour).
        self.long_target = {f: {t: (long_target or {}).get(t, 0) for t in plan.TIER_ORDER} for f in plan.FAMILIES}
        self.retained_long = {f: Counter(plan.tier_of_row(r) for r in retained[f] if _row_is_long(r)) for f in plan.FAMILIES}
        self.accepted_long = {f: Counter() for f in plan.FAMILIES}
        self.reserved_long = {f: Counter() for f in plan.FAMILIES}
        self.long_releases = []
        self.accepted = {f: Counter() for f in plan.FAMILIES}          # new rows per family and tier
        self.accepted_rows = []
        self.finished, self.interrupted = set(), set()
        self._last_unplaced = None
        self.reserved = {f: Counter() for f in plan.FAMILIES}
        self.fb_moved = Counter()
        self.fallback_events, self.rejections, self.dropped_quota_full = [], Counter(), Counter()
        self.calls, self.attempt_no = 0, Counter()
        self.seen_content = {f: set() for f in plan.FAMILIES}
        self.seen_ids = set()
        self._restore()

    # ---------------------------------------------------------------- integrity / state
    def _check_schemas(self):
        from data_generation.published import schema_hash
        missing = [cid for cid in self.cand if cid not in self.schemas]
        if missing:
            raise RunError(f"{len(missing)} candidates have no frozen schema content (e.g. {missing[:2]})")
        for cid, c in self.cand.items():
            if schema_hash(self.schemas[cid]) != c["schema_hash"]:
                raise RunError(f"candidate {cid}: schema content does not match its frozen hash")

    def _restore(self):
        for family in plan.FAMILIES:
            for row in self.retained[family]:
                self.seen_content[family].add(content_key(family, row))
                self.seen_ids.add(example_id(family, plan.tier_of_row(row), row))
        events = self.ledger.read()
        started, finished = set(), set()
        for ev in events:
            if ev["ev"] == "start":
                started.add(ev["cid"])
                self.attempt_no[ev["cid"]] = max(self.attempt_no[ev["cid"]], ev["attempt_no"])
            elif ev["ev"] == "finish":
                finished.add(ev["cid"])
                self.calls += ev.get("llm_calls", 0)
                for fam, stage in ev.get("failure_stages", []):
                    self.rejections[(ev["tier"], fam, stage)] += 1
                for fam in ev.get("dropped_quota_full", []):
                    self.dropped_quota_full[(ev["tier"], fam)] += 1
            elif ev["ev"] == "long_release":
                self.long_releases.append(ev)
                self.long_target[ev["family"]][ev["tier"]] = ev["to"]
            elif ev["ev"] == "fallback":
                self.fallback_events.append(ev)
                for fam, tier, n in ev["moves"]:
                    self.quota[fam]["schemas"] -= n
                    self.quota[fam][tier] += n
                    self.fb_moved[(fam, tier)] += n
        if os.path.isfile(self.accepted_path):
            with open(self.accepted_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        a = json.loads(line)
                        self.accepted_rows.append(a)
                        self.accepted[a["family"]][a["tier"]] += 1
                        if self.cand[a["candidate_id"]].get("stratum", "short") == "long":
                            self.accepted_long[a["family"]][a["tier"]] += 1
                        self.seen_ids.add(a["example_id"])
                        self.seen_content[a["family"]].add(a["content_key"])
                        # an accepted row proves the candidate finished, even if the crash hit before the ledger event
                        if a["candidate_id"] not in finished:
                            finished.add(a["candidate_id"])
        self.finished = finished
        self.interrupted = started - finished
        self.consumed = set(finished) | (set() if self.retry_interrupted else set(self.interrupted))

    # ---------------------------------------------------------------- scheduling
    def need(self, family, tier):
        return (self.quota[family][tier] - self.have_retained[family][tier] - self.accepted[family][tier]
                - self.reserved[family][tier])

    def need_long(self, family, tier):
        return max(0, self.long_target[family][tier] - self.retained_long[family][tier]
                   - self.accepted_long[family][tier] - self.reserved_long[family][tier])

    def need_stratum(self, family, tier, stratum):
        long_need = self.need_long(family, tier)
        return long_need if stratum == "long" else max(0, self.need(family, tier) - long_need)

    def open_families(self, tier, stratum=None):
        if stratum is None:
            return [f for f in plan.FAMILIES if self.need(f, tier) > 0]
        return [f for f in plan.FAMILIES if self.need_stratum(f, tier, stratum) > 0]

    def next_candidate(self, tier):
        """The next unconsumed candidate of the stratum with the larger outstanding need (a tie goes to `long`)."""
        best = None
        for stratum in plan.STRATA:
            if not self.open_families(tier, stratum):
                continue
            cand = next((c for c in self.by_ts[(tier, stratum)] if c["candidate_id"] not in self.consumed), None)
            if cand is None:
                continue
            key = (sum(self.need_stratum(f, tier, stratum) for f in plan.FAMILIES), stratum == "long")
            if best is None or key > best[0]:
                best = (key, cand)
        return best[1] if best else None

    def remaining(self, tier, stratum=None):
        strata = plan.STRATA if stratum is None else (stratum,)
        return sum(1 for s in strata for c in self.by_ts[(tier, s)] if c["candidate_id"] not in self.consumed)

    def useful_remaining(self, tier):
        """Unconsumed candidates of the strata that still have an open slot."""
        return sum(self.remaining(tier, s) for s in plan.STRATA if self.open_families(tier, s))

    def _release_long(self):
        """Called under the lock. When a tier has no long candidate left (none in flight), its unfilled long slots
        become short slots, so the family total stays exact. Recorded; never based on model quality."""
        for tier in plan.TIER_ORDER:
            if self.remaining(tier, "long") or any(self.reserved_long[f][tier] for f in plan.FAMILIES):
                continue
            for f in plan.FAMILIES:
                now = self.retained_long[f][tier] + self.accepted_long[f][tier]
                if self.long_target[f][tier] > now:
                    ev = {"ev": "long_release", "tier": tier, "family": f, "from": self.long_target[f][tier], "to": now,
                          "reason": "no long candidate left"}
                    self.long_target[f][tier] = now
                    self.long_releases.append(ev)
                    self.ledger.append(ev)

    def complete(self):
        return all(self.need(f, t) <= 0 and not self.reserved[f][t] for f in plan.FAMILIES for t in plan.TIER_ORDER)

    def _maybe_fallback(self):
        """Called under the lock. The `schemas` tier is exhausted when no candidate is left and none is in flight."""
        if self.useful_remaining("schemas") or any(self.reserved[f]["schemas"] for f in plan.FAMILIES):
            return
        open_slots = {f: self.need(f, "schemas") for f in plan.FAMILIES if self.need(f, "schemas") > 0}
        if not open_slots:
            return
        result = plan.plan_fallback(open_slots, {t: self.remaining(t, "short") for t in plan.FALLBACK_DESTINATIONS},
                                    self.max_fb, self.fb_moved)
        if not result["moves"] and result["unplaced"] == self._last_unplaced:
            return                       # nothing new to record (destinations full): do not repeat the same event
        self._last_unplaced = result["unplaced"]
        moved = {}
        for fam, tier, n in result["moves"]:
            self.quota[fam]["schemas"] -= n
            self.quota[fam][tier] += n
            self.fb_moved[(fam, tier)] += n
            moved[(fam, tier)] = n
        ev = {"ev": "fallback", "moves": [[f, t, n] for (f, t), n in sorted(moved.items())],
              "unplaced": result["unplaced"], "open_slots_before": open_slots,
              "reason": "schemas candidates exhausted"}
        self.fallback_events.append(ev)
        self.ledger.append(ev)

    # ---------------------------------------------------------------- one candidate
    def _submit(self, executor, cand):
        tier, cid = cand["tier"], cand["candidate_id"]
        stratum = cand.get("stratum", "short")
        families = self.open_families(tier, stratum)
        for f in families:
            self.reserved[f][tier] += 1
            if stratum == "long":
                self.reserved_long[f][tier] += 1
        self.consumed.add(cid)
        self.attempt_no[cid] += 1
        attempt = self.attempt_no[cid]
        self.ledger.append({"ev": "start", "cid": cid, "tier": tier, "stratum": stratum, "rank": cand["rank"], "role": cand["role"],
                            "families": families, "attempt_no": attempt})
        source, subset, name = row_identity(cand["source_kind"], tier, cand["origin_id"])
        seed_label = f"{self.seed}-test-{cid}-a{attempt}"
        needed = {f: "standard" for f in families}
        fut = executor.submit(self.builder._process_schema, self.schemas[cid], source, subset, name, needed, self.llm,
                              random.Random(seed_label), self.gates, "test", seed_label)
        return fut, (cand, families, attempt, seed_label)

    def _complete(self, cand, families, attempt, seed_label, result):
        """Applies one finished candidate under the lock: writes accepted rows, then the ledger event."""
        tier, cid = cand["tier"], cand["candidate_id"]
        stratum = cand.get("stratum", "short")
        for f in families:
            self.reserved[f][tier] -= 1
            if stratum == "long":
                self.reserved_long[f][tier] -= 1
        accepted, dropped, stages = {}, [], []
        reference = result.get("reference")
        ref_hash = canon_hash(reference) if reference is not None else None
        for family, record in result["produced"].items():
            if self.need_stratum(family, tier, stratum) <= 0:
                dropped.append(family)
                self.dropped_quota_full[(tier, family)] += 1
                continue
            eid = example_id(family, tier, record)
            key = content_key(family, record)
            if eid in self.seen_ids:
                stages.append((family, "duplicate_example_id"))
                continue
            if key in self.seen_content[family]:
                stages.append((family, "duplicate_content"))
                continue
            meta = result["meta"].get(family) or {}
            row = {"example_id": eid, "family": family, "tier": tier, "candidate_id": cid, "content_key": key,
                   "row": encode_record(record),
                   "provenance": self._provenance(cand, family, eid, attempt, seed_label, ref_hash, meta, result)}
            with open(self.accepted_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self.accepted[family][tier] += 1
            if stratum == "long":
                self.accepted_long[family][tier] += 1
            self.accepted_rows.append(row)
            self.seen_ids.add(eid)
            self.seen_content[family].add(key)
            accepted[family] = eid
        stages += [(fl["task"], fl["stage"]) for fl in result["failures"]]
        for fam, stage in stages:
            self.rejections[(tier, fam, stage)] += 1
        self.calls += result.get("llm_calls", 0)
        self.finished.add(cid)
        self.ledger.append({"ev": "finish", "cid": cid, "tier": tier, "attempt_no": attempt, "accepted": accepted,
                            "dropped_quota_full": dropped, "failure_stages": [list(s) for s in stages],
                            "failure_details": [{"family": fl["task"], "stage": fl["stage"],
                                                 "detail": _short(fl.get("detail"))} for fl in result["failures"]],
                            "llm_calls": result.get("llm_calls", 0), "reference_hash": ref_hash,
                            "schema_ineligible": result.get("schema_ineligible")})
        if tier == "schemas":
            self._maybe_fallback()

    def _provenance(self, cand, family, eid, attempt, seed_label, ref_hash, meta, result):
        g = self.provenance
        return {"example_id": eid, "family": family, "tier": cand["tier"], "origin": "new",
                "candidate_id": cand["candidate_id"], "candidate_role": cand["role"], "candidate_rank": cand["rank"],
                "stratum": cand.get("stratum", "short"), "schema_size_bytes": cand.get("size_bytes"),
                "source_kind": cand["source_kind"], "jsb_dataset": g.get("jsb_dataset"), "jsb_revision": g.get("jsb_revision"),
                "jsb_subset": cand["jsb_subset"], "jsb_split": cand["jsb_split"], "origin_id": cand["origin_id"],
                "schema_file_sha256": cand.get("file_sha256"), "schema_hash": cand["schema_hash"],
                "structure_hash": cand["structure_hash"], "reference_hash": ref_hash,
                "generator_model": getattr(self.llm, "model", None),
                "generator_provider": type(getattr(self.llm, "inner", self.llm)).__name__,
                "validator_model": getattr(self.validator or self.llm, "model", None),
                "validator_is_builder_model": self.validator is None, "gates": {k: self.gates.get(k) for k in GATE_KEYS},
                "seed_label": seed_label, "attempt_no": attempt, "acceptance_status": "accepted",
                "builder_llm_calls_for_schema": result.get("llm_calls"), "builder_sidecar": meta,
                "config_sha256": g.get("config_sha256"), "manifest_sha256": g.get("manifest_sha256"),
                "code_commit": g.get("code_commit"), "accepted_at": _now()}

    # ---------------------------------------------------------------- main loop
    def run(self):
        os.makedirs(self.dir, exist_ok=True)
        lock_path = os.path.join(self.dir, "run.lock")
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RunError(f"{lock_path} exists: another run may be active on this directory. "
                           "Remove it only after confirming no process uses the run directory.") from None
        os.write(fd, f"{os.getpid()} {_now()}\n".encode())
        os.close(fd)
        started = 0
        stop_reason = None
        stopping = False                 # first Ctrl-C / SIGTERM: finish what is in flight, start nothing new
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                pending = {}
                while True:
                    with self._lock:
                        self._release_long()
                        self._maybe_fallback()
                        while not stopping and len(pending) < self.concurrency and not self.complete():
                            if self.stop_after is not None and started >= self.stop_after:
                                break
                            cand = None
                            for tier in RUN_ORDER:
                                if self.open_families(tier):
                                    cand = self.next_candidate(tier)
                                    if cand is not None:
                                        break
                            if cand is None:
                                break
                            fut, ctx = self._submit(executor, cand)
                            pending[fut] = ctx
                            started += 1
                    if not pending:
                        break
                    try:
                        done, _ = concurrent.futures.wait(list(pending), return_when=concurrent.futures.FIRST_COMPLETED)
                    except KeyboardInterrupt:
                        if stopping:
                            raise                                # a second interrupt aborts immediately
                        stopping = True
                        self.ledger.append({"ev": "stop_requested", "in_flight": len(pending)})
                        continue
                    for fut in done:
                        cand, families, attempt, seed_label = pending.pop(fut)
                        try:
                            result = fut.result()
                        except Exception as e:   # one bad schema must not stop the run: recorded, never retried
                            result = {"produced": {}, "meta": {}, "llm_calls": 0, "reference": None,
                                      "failures": [{"task": f, "stage": "worker_error", "detail": f"{type(e).__name__}: {e}"}
                                                   for f in families]}
                        except BaseException:   # budget / provider failure: stop cleanly, resume later
                            for other in pending:
                                other.cancel()
                            stop_reason = "stopped_by_provider_or_budget"
                            self._checkpoint(stop_reason)
                            raise
                        with self._lock:
                            self._complete(cand, families, attempt, seed_label, result)
                        self._checkpoint("running")
        finally:
            try:
                os.remove(lock_path)
            except OSError:
                pass
        return self.finalize()

    # ---------------------------------------------------------------- reporting
    def counts(self):
        return {f: {t: self.have_retained[f][t] + self.accepted[f][t] for t in plan.TIER_ORDER} for f in plan.FAMILIES}

    def long_coverage(self):
        """Long rows (retained + new) per family and tier against the target, and the family share."""
        out = {}
        for f in plan.FAMILIES:
            have = {t: self.retained_long[f][t] + self.accepted_long[f][t] for t in plan.TIER_ORDER}
            out[f] = {"long_rows_by_tier": have, "long_target_by_tier": dict(self.long_target[f]),
                      "long_rows": sum(have.values()), "family_rows": sum(self.counts()[f].values()),
                      "long_share": round(sum(have.values()) / max(1, sum(self.counts()[f].values())), 4)}
        return out

    def _checkpoint(self, status):
        doc = {"status": status, "updated": _now(), "llm_calls": self.calls, "complete": self.complete(),
               "counts": self.counts(), "quota": self.quota, "consumed_candidates": len(self.consumed),
               "interrupted": sorted(self.interrupted), "fallback_moves": [[f, t, n] for (f, t), n in sorted(self.fb_moved.items())]}
        tmp = os.path.join(self.dir, "checkpoint.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
        os.replace(tmp, os.path.join(self.dir, "checkpoint.json"))

    def finalize(self):
        counts = self.counts()
        deviations = plan.deviation_report(counts, self.target, self.total_per_family)
        per_family = {f: sum(counts[f].values()) for f in plan.FAMILIES}
        exact = all(v == self.total_per_family for v in per_family.values())
        exhausted = {t: self.remaining(t) == 0 for t in plan.TIER_ORDER}
        status = "complete" if (exact and self.complete()) else "incomplete"
        stats = defaultdict(lambda: defaultdict(Counter))
        for (tier, fam, stage), n in sorted(self.rejections.items()):
            stats[tier][fam][stage] = n
        summary = {"status": status, "finished_at": _now(), "per_family_total": per_family,
                   "total_rows": sum(per_family.values()), "counts_by_family_tier": counts,
                   "new_accepted_by_family_tier": {f: dict(self.accepted[f]) for f in plan.FAMILIES},
                   "deviations_from_approved_target": deviations, "fallback_events": self.fallback_events,
                   "long_coverage": self.long_coverage(), "long_releases": self.long_releases,
                   "tier_candidates_exhausted": exhausted, "candidates_consumed": len(self.consumed),
                   "interrupted_candidates_not_retried": sorted(self.interrupted - self.finished) if not self.retry_interrupted else [],
                   "llm_calls": self.calls, "dropped_because_quota_full": {f"{t}|{f}": n for (t, f), n in self.dropped_quota_full.items()},
                   "rejection_stats": {t: {f: dict(c) for f, c in fam.items()} for t, fam in stats.items()}}
        with open(os.path.join(self.dir, "run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
        self._checkpoint(status)
        return summary


def _row_is_long(row):
    schema = row["schema"]
    schema = json.loads(schema) if isinstance(schema, str) else schema
    return plan.stratum_of(schema_size_bytes(schema)) == "long"


def _short(detail, limit=300):
    text = json.dumps(detail, default=str, ensure_ascii=False) if not isinstance(detail, str) else detail
    return text if text is None or len(text) <= limit else text[:limit] + "..."
