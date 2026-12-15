"""Frozen schema pools for the Benchson V2 extended test set.

Builds two disjoint manifests from the same inventory, before any generation:

* the GENERATION manifest: ranked candidate schemas per tier (primary, reserve, fallback reserve) for the new rows;
* the EXTERNAL manifest: schemas kept back for the future external JSONSchemaBench generalization experiment.

Equivalence classes
-------------------
Two schemas are the SAME CLASS when their structural fingerprint (`anchor.structure_hash`) is equal. The fingerprint
is the SHA-256 of the canonical JSON (sorted keys, compact separators, ensure_ascii=False) of the schema after
recursively removing the annotation keywords {title, description, examples, example, $comment, $id, id, $schema,
default, deprecated, readOnly, writeOnly} wherever a schema keyword can appear. Property / definition NAMES inside
`properties`, `patternProperties`, `definitions`, `$defs`, `dependentSchemas` are content and are kept, as are `required`,
`enum`, `const`, `type`, `$ref` targets, numeric bounds and the ORDER of every list (so `required: [a, b]` and
`required: [b, a]` are different classes). Two schemas differing only in titles, descriptions, examples, defaults or
key order are the same class. A canonical content hash match (`published.schema_hash`) is the stricter, exact test.
Every class carries all member hashes, so class-level and exact-hash overlap checks agree.

Selection is deterministic: classes are ranked by sha256(seed | tier | structure_hash); nothing random, nothing that
depends on model output or on R0/R1 evaluation results.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict

from data_generation.anchor import _ANNOTATIONS, _NAME_MAPS, schema_size_bytes, structure_hash
from data_generation.extension_plan import FALLBACK_DESTINATIONS, STRATA, TIER_ORDER, stratum_of
from data_generation.published import schema_hash

FORMAT = "benchson-extension-pools/1"
JSB_SUBSETS = ("Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "JsonSchemaStore")
SUBSET_TO_TIER = {s: s for s in JSB_SUBSETS if s != "JsonSchemaStore"}
SUBSET_TO_TIER["JsonSchemaStore"] = "schemas"
# A class that belongs to several tiers is assigned to the scarcest one first (so a scarce tier is never starved).
TIER_PRIORITY = ("schemas", "Kubernetes", "Github_hard", "Snowplow", "Glaiveai2K", "Github_medium", "Github_easy")
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2, "local": -1}
# Generation cap: just above the largest historical test schema (24,159 compact bytes). Larger schemas stay available to
# the external pool. The real context limit is enforced per model call by the context guard, not by this number.
DEFAULT_MAX_SCHEMA_BYTES = 25600


def fingerprint_definition():
    return {"function": "data_generation.anchor.structure_hash",
            "removed_keywords": sorted(_ANNOTATIONS), "name_map_keywords_kept_verbatim": sorted(_NAME_MAPS),
            "list_order": "preserved", "key_order": "ignored (sorted)", "exact_hash": "data_generation.published.schema_hash",
            "size_measure": "UTF-8 bytes of the canonical compact JSON (anchor.schema_size_bytes)"}


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rank_key(seed, tier, sh):
    return sha256_text(f"{seed}|{tier}|{sh}")


def describe_row(row):
    """Adds the hashes to an inventory row. row: {kind, subset, split, unique_id, schema (dict|None), ...}."""
    schema = row.get("schema")
    out = {k: v for k, v in row.items() if k != "schema"}
    out["tier"] = SUBSET_TO_TIER.get(row.get("subset"), "schemas")
    if not isinstance(schema, dict):
        out.update(schema_hash=None, structure_hash=None, size_bytes=None)
        return out, None
    out.update(schema_hash=schema_hash(schema), structure_hash=structure_hash(schema), size_bytes=schema_size_bytes(schema))
    return out, schema


def classify(rows, excluded_hashes, excluded_structures, max_bytes=DEFAULT_MAX_SCHEMA_BYTES):
    """Applies the exclusions and groups the surviving rows into structural classes.

    Returns (classes, stats, schemas): classes = {structure_hash: class dict}; schemas = {schema_hash: schema}.
    Reason order is fixed so every excluded row is counted once: not_an_object, exact_hash_overlap,
    structure_only_overlap. A row above `max_bytes` is NOT excluded: it is flagged `over_cap` and only leaves the
    generation candidates.
    """
    stats = {"rows_in": 0, "excluded": Counter(), "kept_rows": 0}
    by_class = {}
    schemas = {}
    for row in rows:
        stats["rows_in"] += 1
        meta, schema = describe_row(row)
        key = (meta["kind"], meta["tier"])
        if schema is None:
            stats["excluded"][("not_an_object",) + key] += 1
            continue
        if meta["schema_hash"] in excluded_hashes:
            stats["excluded"][("exact_hash_overlap",) + key] += 1
            continue
        if meta["structure_hash"] in excluded_structures:
            stats["excluded"][("structure_only_overlap",) + key] += 1
            continue
        meta["over_cap"] = meta["size_bytes"] > max_bytes     # kept for the external pool, never a generation candidate
        stats["kept_rows"] += 1
        schemas.setdefault(meta["schema_hash"], schema)
        cls = by_class.setdefault(meta["structure_hash"], {"structure_hash": meta["structure_hash"], "members": []})
        cls["members"].append(meta)
    stats["excluded"] = {"|".join(k): v for k, v in sorted(stats["excluded"].items())}
    return by_class, stats, schemas


def _member_order(m):
    return (SPLIT_PRIORITY.get(m.get("split"), 9), TIER_PRIORITY.index(m["tier"]) if m["tier"] in TIER_PRIORITY else 9,
            str(m.get("subset")), str(m.get("unique_id") or m.get("path")))


def finalize_classes(by_class):
    """Adds the per-class summary: tiers, assigned tier, official-test flag, representative member, all member hashes."""
    out = []
    for sh, cls in by_class.items():
        members = sorted(cls["members"], key=_member_order)
        tiers = {m["tier"] for m in members}
        assigned = next(t for t in TIER_PRIORITY if t in tiers)
        in_test = any(m["kind"] == "jsb" and m["split"] == "test" for m in members)
        in_assigned = [m for m in members if m["tier"] == assigned] or members
        # generation prefers a non-test member; an external (test) class is represented by its test member
        rep = next((m for m in in_assigned if m["split"] == "test"), in_assigned[0]) if in_test else in_assigned[0]
        out.append({"structure_hash": sh, "tier": assigned, "also_in_tiers": sorted(tiers - {assigned}),
                    "official_jsb_test": in_test, "representative": rep,
                    "member_hashes": sorted({m["schema_hash"] for m in members}),
                    "n_members": len(members), "over_cap": rep["over_cap"],
                    "member_origins": sorted({f"{m['kind']}:{m.get('subset')}:{m['split']}" for m in members})})
    return sorted(out, key=lambda c: c["structure_hash"])


def reconcile_schemas_tier(classes, rows_stats):
    """Explains the clean `schemas` inventory: JSS classes + local-pool classes - shared = union (and any duplicate-structure files)."""
    jss, local = set(), set()
    local_files = 0
    local_class_sizes = Counter()
    for c in classes:
        for m in _members_of(c):
            if m["kind"] == "jsb" and m["subset"] == "JsonSchemaStore":
                jss.add(c["structure_hash"])
            if m["kind"] == "local":
                local.add(c["structure_hash"])
                local_files += 1
                local_class_sizes[c["structure_hash"]] += 1
    dup_files = sum(v - 1 for v in local_class_sizes.values() if v > 1)
    return {"jss_clean_classes": len(jss), "local_clean_files": local_files, "local_clean_classes": len(local),
            "local_files_collapsed_by_structure": dup_files, "shared_classes": len(jss & local),
            "union_classes": len(jss | local),
            "arithmetic": f"{len(jss)} + {len(local)} - {len(jss & local)} = {len(jss | local)}"}


def _members_of(c):
    return c.get("_members") or [c["representative"]]


def build_manifests(rows, excluded_hashes, excluded_structures, budget, seed=0, max_bytes=DEFAULT_MAX_SCHEMA_BYTES,
                    allow_jss_test_for_schemas=False, meta=None):
    """Returns (generation_manifest, candidate_schemas, external_manifest, report).

    budget: {tier: {"primary", "reserve", "fallback_reserve", "total"}} from extension_plan.candidate_budget.
    """
    by_class, stats, schemas = classify(rows, excluded_hashes, excluded_structures, max_bytes)
    classes = finalize_classes(by_class)
    for c in classes:                                     # keep every member for the reconciliation
        c["_members"] = by_class[c["structure_hash"]]["members"]
    reconciliation = reconcile_schemas_tier(classes, stats)

    eligible = defaultdict(list)          # (tier, stratum) -> classes
    external = []
    over_cap = Counter()
    for c in classes:
        usable = not c["official_jsb_test"] or (allow_jss_test_for_schemas and c["tier"] == "schemas")
        if usable and c["over_cap"]:
            over_cap[c["tier"]] += 1
            usable = False
        stratum = stratum_of(c["representative"]["size_bytes"])
        (eligible[(c["tier"], stratum)] if usable else external).append(c)

    selected, leftover = {}, []
    for tier in TIER_ORDER:
        strata = budget[tier].get("strata") or {"short": budget[tier]}
        for stratum, sb in strata.items():
            ranked = sorted(eligible[(tier, stratum)], key=lambda c: rank_key(seed, tier, c["structure_hash"]))
            n = min(len(ranked), sb["total"])
            selected[(tier, stratum)] = ranked[:n]
            leftover.extend(ranked[n:])
        for stratum in STRATA:                         # a stratum without a budget entry contributes nothing
            if stratum not in strata:
                leftover.extend(eligible[(tier, stratum)])
    external.extend(leftover)

    gen_candidates, cand_schemas = [], {}
    for tier in TIER_ORDER:
        strata = budget[tier].get("strata") or {"short": budget[tier]}
        for stratum, sb in strata.items():
            chosen = selected[(tier, stratum)]
            total = len(chosen)
            fb_start = total - min(sb["fallback_reserve"], max(total - sb["primary"], 0))
            for rank, c in enumerate(chosen):
                role = "primary" if rank < sb["primary"] else ("fallback_reserve" if rank >= fb_start else "reserve")
                rep = c["representative"]
                cid = f"{tier}-{c['structure_hash'][:16]}"
                gen_candidates.append({
                    "candidate_id": cid, "tier": tier, "stratum": stratum, "rank": rank, "role": role,
                    "source_kind": rep["kind"], "jsb_subset": rep.get("subset") if rep["kind"] == "jsb" else None,
                    "jsb_split": rep.get("split") if rep["kind"] == "jsb" else None,
                    "origin_id": rep.get("unique_id") or rep.get("path"), "file_sha256": rep.get("file_sha256"),
                    "schema_hash": rep["schema_hash"], "structure_hash": c["structure_hash"],
                    "member_hashes": c["member_hashes"], "size_bytes": rep["size_bytes"],
                    "also_in_tiers": c["also_in_tiers"], "member_origins": c["member_origins"]})
                cand_schemas[cid] = schemas[rep["schema_hash"]]

    ext_entries = []
    for c in sorted(external, key=lambda c: (c["tier"], rank_key(seed, "external", c["structure_hash"]))):
        rep = c["representative"]
        ext_entries.append({"tier": c["tier"], "official_jsb_test": c["official_jsb_test"],
                            "source_kind": rep["kind"], "jsb_subset": rep.get("subset") if rep["kind"] == "jsb" else None,
                            "jsb_split": rep.get("split") if rep["kind"] == "jsb" else None,
                            "origin_id": rep.get("unique_id") or rep.get("path"),
                            "schema_hash": rep["schema_hash"], "structure_hash": c["structure_hash"],
                            "member_hashes": c["member_hashes"], "size_bytes": rep["size_bytes"],
                            "also_in_tiers": c["also_in_tiers"]})
    overlap = assert_disjoint(gen_candidates, ext_entries)

    def summary(entries, key):
        c = Counter((e["tier"], e.get(key)) for e in entries)
        return {f"{t}|{k}": v for (t, k), v in sorted(c.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))}

    common = {"format": FORMAT, "seed": seed, "max_schema_bytes": max_bytes, "fingerprint": fingerprint_definition(),
              "allow_jss_test_for_schemas": allow_jss_test_for_schemas, **(meta or {})}
    gen = {**common, "kind": "generation_candidates", "budget": budget, "candidates": gen_candidates,
           "counts_by_tier_role": summary(gen_candidates, "role"),
           "counts_by_tier_stratum": summary(gen_candidates, "stratum"), "n_candidates": len(gen_candidates)}
    ext = {**common, "kind": "external_jsb_evaluation_pool", "entries": ext_entries,
           "counts_by_tier_official_test": summary(ext_entries, "official_jsb_test"), "n_entries": len(ext_entries),
           "disjointness": overlap}
    report = {"classification": stats, "reconciliation_schemas_tier": reconciliation,
              "eligible_classes_by_tier": {t: len(eligible[t]) for t in TIER_ORDER},
              "eligible_classes_by_tier_stratum": {f"{t}|{s}": len(eligible[(t, s)]) for t in TIER_ORDER for s in STRATA},
              "over_generation_cap_classes_by_tier": {t: over_cap[t] for t in TIER_ORDER},
              "selected_by_tier": {t: sum(len(v) for (tt, _), v in selected.items() if tt == t) for t in TIER_ORDER},
              "selected_by_tier_stratum": {f"{t}|{s}": len(v) for (t, s), v in sorted(selected.items())},
              "shortfall_vs_budget": {f"{t}|{s}": max(sb["total"] - len(selected[(t, s)]), 0) for t in TIER_ORDER
                                      for s, sb in (budget[t].get("strata") or {"short": budget[t]}).items()}}
    return gen, cand_schemas, ext, report


def assert_disjoint(gen_candidates, ext_entries):
    """The two pools share no structural class and no exact schema hash (checked on ALL member hashes). Raises if they do."""
    gs, gh = {c["structure_hash"] for c in gen_candidates}, {h for c in gen_candidates for h in c["member_hashes"]}
    es, eh = {e["structure_hash"] for e in ext_entries}, {h for e in ext_entries for h in e["member_hashes"]}
    bad_s, bad_h = gs & es, gh & eh
    if bad_s or bad_h:
        raise ValueError(f"generation and external pools overlap: {len(bad_s)} structures, {len(bad_h)} hashes")
    return {"shared_structures": 0, "shared_schema_hashes": 0, "checked_generation_hashes": len(gh), "checked_external_hashes": len(eh)}


def manifest_sha256(manifest):
    return sha256_text(canonical_json(manifest))


def role_counts(manifest):
    out = defaultdict(Counter)
    for c in manifest["candidates"]:
        out[c["tier"]][c["role"]] += 1
    return {t: dict(v) for t, v in out.items()}
