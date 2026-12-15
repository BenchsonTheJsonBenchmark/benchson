"""Allocation plan for the Benchson V2 extended test set (pure functions, no model, no I/O except reading rows).

The approved design is 2,100 examples: 700 per family (Create / Fix / Modify), the same per-tier target in every family.
This module holds the approved targets, the rule that decides which of the 450 historical test rows are retained, and
the deterministic fallback policy for an insufficient acceptance rate in the `schemas` tier.

Nothing here looks at R0/R1/R2 evaluation outcomes. The only inputs are schema content hashes.
"""
import json
import math

FAMILIES = ("create", "fix", "modify")
TIER_ORDER = ("Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas")
HARD9_TIERS = ("Github_medium", "Github_hard", "schemas")      # lm_eval_tasks/benchson_hard.yaml

# Approved target per family and tier (the same in every family). Sum = 700 per family, 2,100 in total.
TARGET_PER_FAMILY = {"Github_easy": 40, "Github_medium": 210, "Github_hard": 200, "Glaiveai2K": 40,
                     "Kubernetes": 60, "Snowplow": 70, "schemas": 80}
TOTAL_PER_FAMILY = 700
TOTAL_ROWS = 2100

# Fallback policy (fixed before any generation, never derived from model performance):
#   only the `schemas` tier may transfer a shortfall, only inside the same family, only to Hard-9 tiers,
#   in this fixed priority order, each destination absorbing at most `max_fallback_per_family_tier` rows.
FALLBACK_SOURCE_TIER = "schemas"
FALLBACK_DESTINATIONS = ("Github_hard", "Github_medium")
DEFAULT_MAX_FALLBACK_PER_FAMILY_TIER = 40

# Length strata (decided from schema content only, never from model results). A schema is "long" when its canonical
# compact size exceeds the threshold used to describe the historical test set (45 of 450 rows). The per-tier long
# share of the historical rows is scaled by ONE common factor so that the long share of every family is the goal.
LONG_THRESHOLD_BYTES = 10240
DEFAULT_LONG_SHARE = 0.10
STRATA = ("short", "long")


def tier_of_row(row):
    """Same rule as lm_eval_tasks/utils.py: the subset (JSB rows), else the source (`schemas`)."""
    return row.get("subset") or row.get("source")


def check_targets(target=None, total_per_family=TOTAL_PER_FAMILY):
    """The approved table by default. `total_per_family` is overridden only by unit tests with a miniature design."""
    target = target or TARGET_PER_FAMILY
    if set(target) != set(TIER_ORDER):
        raise ValueError("target must cover exactly the 7 tiers")
    if sum(target.values()) != total_per_family:
        raise ValueError(f"per-family target must sum to {total_per_family}, got {sum(target.values())}")
    return target


def retained_split(original_rows, train_val_hashes, train_val_structures, hash_fn, structure_fn):
    """Decides which original test rows are retained.

    original_rows: {family: [row, ...]} (parsed rows, schema is a dict or a JSON string).
    A row is EXCLUDED when its canonical schema content hash occurs in the R0/R1 training or validation schemas.
    A row that matches only through the structural fingerprint is RETAINED and flagged `structure_only_match`
    (sensitivity analysis). Returns {"retained": {family: [(line_index, row, flag)]}, "excluded": [...]}.
    """
    retained = {f: [] for f in FAMILIES}
    excluded = []
    for family in FAMILIES:
        for line, row in enumerate(original_rows[family]):
            schema = row["schema"]
            schema = json.loads(schema) if isinstance(schema, str) else schema
            if hash_fn(schema) in train_val_hashes:
                excluded.append({"family": family, "line": line, "tier": tier_of_row(row), "name": row.get("name"),
                                 "reason": "canonical_schema_content_in_r0_r1_train_or_validation"})
                continue
            flag = "structure_only_match" if structure_fn(schema) in train_val_structures else None
            retained[family].append((line, row, flag))
    return {"retained": retained, "excluded": excluded}


def stratum_of(size_bytes, threshold=LONG_THRESHOLD_BYTES):
    return "long" if size_bytes > threshold else "short"


def long_targets(hist_total, hist_long, target=None, total_per_family=TOTAL_PER_FAMILY, share=DEFAULT_LONG_SHARE):
    """Number of long rows per tier and family (the same in every family).

    Rule (fixed before generation): the historical long rate of each tier is multiplied by the target of the tier and
    by ONE common factor so that the family total is round(share * total_per_family); the integer split uses the
    largest remainder (ties by tier order). Returns ({tier: n}, details).
    """
    target = check_targets(target, total_per_family)
    goal = round(share * total_per_family)
    rate = {t: (hist_long.get(t, 0) / hist_total[t]) if hist_total.get(t) else 0.0 for t in TIER_ORDER}
    base = {t: rate[t] * target[t] for t in TIER_ORDER}
    if sum(base.values()) <= 0:
        raise ValueError("no historical long rows: the long targets cannot be derived")
    factor = goal / sum(base.values())
    raw = {t: min(base[t] * factor, float(target[t])) for t in TIER_ORDER}
    out = {t: int(math.floor(raw[t])) for t in TIER_ORDER}
    order = sorted(TIER_ORDER, key=lambda t: (-(raw[t] - out[t]), TIER_ORDER.index(t)))
    while sum(out.values()) < goal:
        grown = False
        for t in order:
            if sum(out.values()) >= goal:
                break
            if out[t] < target[t] and raw[t] > 0:
                out[t] += 1
                grown = True
        if not grown:
            raise ValueError("long targets cannot reach the goal within the tier targets")
    return out, {"goal_per_family": goal, "share": share, "scale_factor": round(factor, 6),
                 "historical_rate": {t: round(rate[t], 6) for t in TIER_ORDER}}


def quota_table(retained, target=None, total_per_family=TOTAL_PER_FAMILY, size_fn=None, long_target=None):
    """Per family and tier: target, retained originals and new rows still needed.

    With `size_fn` (row -> canonical compact bytes) and `long_target` ({tier: n}) the table also splits the new rows
    into the long and short strata.
    """
    target = check_targets(target, total_per_family)
    table = {}
    for family in FAMILIES:
        have = {t: 0 for t in TIER_ORDER}
        have_long = {t: 0 for t in TIER_ORDER}
        for _, row, _ in retained[family]:
            have[tier_of_row(row)] += 1
            if size_fn is not None and stratum_of(size_fn(row)) == "long":
                have_long[tier_of_row(row)] += 1
        table[family] = {}
        for t in TIER_ORDER:
            need = target[t] - have[t]
            if need < 0:
                raise ValueError(f"{family}/{t}: {have[t]} retained originals exceed the target {target[t]}")
            entry = {"target": target[t], "retained": have[t], "new_needed": need}
            if size_fn is not None and long_target is not None:
                if have_long[t] > long_target[t]:
                    raise ValueError(f"{family}/{t}: {have_long[t]} retained long originals exceed the long target {long_target[t]}")
                entry.update(retained_long=have_long[t], long_target=long_target[t],
                             new_long_needed=long_target[t] - have_long[t],
                             new_short_needed=need - (long_target[t] - have_long[t]))
                if entry["new_short_needed"] < 0:
                    raise ValueError(f"{family}/{t}: the long target leaves a negative short need")
            table[family][t] = entry
    return table


def attempts_needed(new_needed, acceptance):
    """Schemas to attempt so that `new_needed` accepted rows are expected, at an assumed per-schema acceptance."""
    return math.ceil(new_needed / acceptance) if new_needed > 0 else 0


def _stratum_budget(need, p_central, p_floor, margin, fallback):
    primary = attempts_needed(need, p_central)
    base_total = max(primary, math.ceil(need / p_floor * margin)) if need else 0
    return {"max_family_need": need, "primary": primary, "reserve": base_total - primary,
            "fallback_reserve": fallback, "total": base_total + fallback}


def candidate_budget(table, p_central, p_floor, margin, fallback_reserve, p_central_long=None, p_floor_long=None):
    """Per tier: the number of frozen generation candidates (primary, reserve, fallback reserve).

    primary  = ceil(max family need / p_central)
    total    = ceil(max family need / p_floor * margin) (+ `fallback_reserve` for fallback destination tiers)
    The maximum over families is used because one schema serves all three families (partial acceptance per family).
    """
    out = {}
    if "new_long_needed" in table[FAMILIES[0]][TIER_ORDER[0]]:
        pl, fl = p_central_long or p_central, p_floor_long or p_floor
        for t in TIER_ORDER:
            fb = fallback_reserve if t in FALLBACK_DESTINATIONS else 0
            short = _stratum_budget(max(table[f][t]["new_short_needed"] for f in FAMILIES), p_central, p_floor, margin, fb)
            long_ = _stratum_budget(max(table[f][t]["new_long_needed"] for f in FAMILIES), pl, fl, margin, 0)
            out[t] = {"max_family_need": max(table[f][t]["new_needed"] for f in FAMILIES),
                      "primary": short["primary"] + long_["primary"], "reserve": short["reserve"] + long_["reserve"],
                      "fallback_reserve": fb, "total": short["total"] + long_["total"],
                      "strata": {"short": short, "long": long_}}
        return out
    for t in TIER_ORDER:
        need = max(table[f][t]["new_needed"] for f in FAMILIES)
        primary = attempts_needed(need, p_central)
        base_total = max(primary, math.ceil(need / p_floor * margin)) if need else 0
        fb = fallback_reserve if t in FALLBACK_DESTINATIONS else 0
        out[t] = {"max_family_need": need, "primary": primary, "reserve": base_total - primary,
                  "fallback_reserve": fb, "total": base_total + fb}
    return out


def plan_fallback(open_slots, remaining_candidates, max_per_family_tier=DEFAULT_MAX_FALLBACK_PER_FAMILY_TIER,
                  already_moved=None):
    """Deterministic fallback for the `schemas` tier.

    open_slots: {family: unfilled slots of the schemas tier} once its candidates are exhausted.
    remaining_candidates: {tier: unconsumed candidates} (a destination cannot absorb more than it can still attempt;
    this check is a capacity guard, not a performance criterion).
    already_moved: {(family, tier): rows already transferred} so a destination cap is never exceeded.
    Returns {"moves": [(family, tier, n)], "unplaced": {family: n}}.
    """
    moved = dict(already_moved or {})
    moves, unplaced = [], {}
    for family in FAMILIES:
        left = int(open_slots.get(family, 0))
        for tier in FALLBACK_DESTINATIONS:
            if left <= 0:
                break
            room = max_per_family_tier - moved.get((family, tier), 0)
            n = min(left, room, int(remaining_candidates.get(tier, 0)))
            if n > 0:
                moves.append((family, tier, n))
                moved[(family, tier)] = moved.get((family, tier), 0) + n
                left -= n
        if left > 0:
            unplaced[family] = left
    return {"moves": moves, "unplaced": unplaced}


def deviation_report(final_counts, target=None, total_per_family=TOTAL_PER_FAMILY):
    """final_counts: {family: {tier: n}} -> list of (family, tier, target, final) differing from the approved target."""
    target = check_targets(target, total_per_family)
    rows = []
    for family in FAMILIES:
        for t in TIER_ORDER:
            got = final_counts.get(family, {}).get(t, 0)
            if got != target[t]:
                rows.append({"family": family, "tier": t, "target": target[t], "final": got, "delta": got - target[t]})
    return rows
