"""Unit tests for the final JSONSchemaBench analysis utilities (synthetic data only; no downloaded results needed)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import jsb_diagnostics as D  # noqa: E402
import jsb_final_lib as L  # noqa: E402


def row(key, subset, content, **kw):
    r = {"example_key": key, "subset": subset, "content_hash": content, "json_validity": 1.0, "schema_compliance": 1.0, "generated_tokens": 10, "finish_reason_inferred": "stop_or_eos",
         "populations": {"official": True, "training_clean": True, "strict_unseen": True}}
    r.update(kw)
    return r


class Diagnostics(unittest.TestCase):
    def test_invalid_json_taxonomy(self):
        c = lambda p, f="stop_or_eos": D.classify_invalid_json(p, f)["primary"]  # noqa: E731
        self.assertEqual(c(""), "empty_or_whitespace")
        self.assertEqual(c("Here is the JSON: {}"), "non_json_text")
        self.assertEqual(c('{"a": 1'), "incomplete")
        self.assertEqual(c('{"a": "abc'), "incomplete")
        self.assertEqual(c('{"a": 1}}'), "extra_closing_delimiters")
        self.assertEqual(c('{"a": 1}\n{"b": 2}'), "multiple_json_values")
        self.assertEqual(c('{"a": 1} done'), "trailing_text")
        self.assertEqual(c("{'a': 1}"), "malformed_syntax")
        self.assertEqual(c('{"a": 1,}'), "malformed_syntax")
        self.assertIn("ends_at_length_limit", D.classify_invalid_json('{"a": 1', "length")["flags"])

    def test_classifier_never_returns_modified_text(self):
        out = D.classify_invalid_json('{"a": 1')
        self.assertEqual(set(out), {"primary", "flags", "detail"})

    def test_deep_nesting_is_handled(self):
        out = D.classify_invalid_json("[" * 100000)
        self.assertIn(out["primary"], D.INVALID_PRIMARY)

    def test_official_metrics_and_violation_classes(self):
        U = D.load_upstream()
        schema = '{"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}'
        self.assertTrue(D.official_validity(U, '```json\n{"a": 1}\n```'))
        self.assertFalse(D.official_validity(U, "[" * 100000))
        self.assertTrue(D.official_compliance(U, schema, '{"a": 1}'))
        self.assertFalse(D.official_compliance(U, schema, '{"b": 1}'))
        self.assertEqual(D.classify_schema_violation(U, schema, '{"b": 1}')["primary"], "missing_required")
        self.assertEqual(D.classify_schema_violation(U, schema, '{"a": "x"}')["primary"], "wrong_type")
        self.assertEqual(D.classify_schema_violation(U, '{"type": 12}', "{}")["primary"], "schema_invalid")


class Library(unittest.TestCase):
    def test_pp_conversion(self):
        self.assertEqual(L.pct(0.00992282), 0.99)
        self.assertEqual(L.pct(None), None)

    def test_aggregation_denominators_and_identical_selection(self):
        rows = [row("k1", "Github_easy", "c1"), row("k2", "Github_hard", "c2", schema_compliance=0.0),
                row("k3", "Github_hard", "c3", populations={"official": True, "training_clean": False, "strict_unseen": False})]
        self.assertEqual(len(L.sel_rows(rows, "official")), 3)
        self.assertEqual(len(L.sel_rows(rows, "strict_unseen")), 2)
        self.assertEqual(len(L.sel_rows(rows, "official", "Github_hard")), 2)
        est, lo, hi = L.mean_ci(L.sel_rows(rows, "official"), "schema_compliance", b=200)
        self.assertAlmostEqual(est, 2 / 3)
        self.assertLessEqual(lo, est)
        self.assertGreaterEqual(hi, est)

    def test_cluster_bootstrap_is_deterministic(self):
        rows = [row(f"k{i}", "Github_easy", f"c{i % 5}", schema_compliance=float(i % 2)) for i in range(40)]
        self.assertEqual(L.mean_ci(rows, "schema_compliance", b=300), L.mean_ci(rows, "schema_compliance", b=300))

    def test_standardized_difference_and_decomposition(self):
        a, b = {}, {}
        for i in range(60):
            s = L.SUBSETS[i % 3]
            a[f"k{i}"] = row(f"k{i}", s, f"c{i}", schema_compliance=1.0 if s != "Github_easy" else 0.0)
            b[f"k{i}"] = row(f"k{i}", s, f"c{i}", schema_compliance=0.0)
        w = {s: 1 / 3 for s in L.SUBSETS}
        est, lo, hi, per = L.standardized_difference(a, b, "schema_compliance", w, b=200)
        self.assertAlmostEqual(est, 2 / 3)
        self.assertAlmostEqual(per["Github_easy"], 0.0)
        d = L.composition_decomposition(a, b, a, b, "schema_compliance")
        self.assertEqual(d["total_pp"], 0.0)
        self.assertAlmostEqual(d["within_difficulty_pp"] + d["composition_pp"], d["total_pp"], places=1)

    def test_transitions_and_length_stop(self):
        a = {"x": row("x", "Github_easy", "c", schema_compliance=0.0), "y": row("y", "Github_easy", "d")}
        b = {"x": row("x", "Github_easy", "c"), "y": row("y", "Github_easy", "d")}
        self.assertEqual(L.transition_counts(a, b, "schema_compliance"), {"both": 1, "gained_with_larger_budget": 1, "lost_with_larger_budget": 0, "neither": 0})
        c = L.length_stop_counts([{"generated_tokens": g} for g in (254, 255, 256, 258, 10)], 256)
        self.assertEqual((c["runner_rule_ge_budget_minus_2"], c["ge_budget"], c["eq_budget"], c["gt_budget"]), (4, 2, 1, 1))

    def test_exclusive_groups_precedence(self):
        base = {"demonstration_content": False, "prior_eval_content": False, "train_r0_content": False, "train_r1_id": False}
        man = {"a": {"flags": {**base, "train_r0_content": True, "prior_eval_content": True}, "dup_of": None}, "b": {"flags": {**base, "prior_eval_content": True}, "dup_of": None},
               "c": {"flags": {**base, "demonstration_content": True}, "dup_of": None}, "d": {"flags": base, "dup_of": "x"}, "e": {"flags": base, "dup_of": None}}
        self.assertEqual(L.exclusive_groups(man), {"a": "train_overlap", "b": "prior_evaluation_only", "c": "demonstration", "d": "duplicate_of_clean", "e": "strict_unseen"})


@unittest.skipUnless(os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "jsonschemabench", "tables")), "package not built")
class Package(unittest.TestCase):
    PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "jsonschemabench")

    def test_table_figure_reconciliation_and_checksums(self):
        import csv
        import hashlib
        P = list(csv.DictReader(open(os.path.join(self.PKG, "tables", "A_performance_by_model_budget_population_subset.csv"))))
        r = [x for x in P if x["model"] == "R1" and x["budget"] == "4096" and x["population"] == "strict_unseen" and x["subset"] == "all"][0]
        s = [x for x in P if x["model"] == "R0" and x["budget"] == "4096" and x["population"] == "strict_unseen" and x["subset"] == "all"][0]
        self.assertEqual(r["n"], "907")
        self.assertAlmostEqual(float(r["schema_compliance"]) - float(s["schema_compliance"]), 0.99, delta=0.011)
        sums = os.path.join(self.PKG, "SHA256SUMS.txt")
        if os.path.exists(sums):
            for line in open(sums):
                h, name = line.split(None, 1)
                name = name.strip()
                if name != "SHA256SUMS.txt":
                    self.assertEqual(hashlib.sha256(open(os.path.join(self.PKG, name), "rb").read()).hexdigest(), h, name)
            listed = {l.split(None, 1)[1].strip() for l in open(sums)}
            on_disk = {os.path.relpath(os.path.join(d, f), self.PKG) for d, _, fs in os.walk(self.PKG) for f in fs}
            self.assertEqual(listed | {"SHA256SUMS.txt"}, on_disk | {"SHA256SUMS.txt"})
        self.assertTrue(__import__("json").load(open(os.path.join(self.PKG, "integrity_checks.json")))["all_ok"])


if __name__ == "__main__":
    unittest.main()
