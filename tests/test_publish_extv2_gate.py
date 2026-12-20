"""Tests for the main-branch gate of controlled_experiment/scripts/publish_extv2.py (fake API; no network, no token)."""
import os
import sys
import unittest
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "controlled_experiment", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import build_extv2_publication as B   # noqa: E402
import publish_extv2 as P             # noqa: E402

OTHER = "0" * 40


class FakeApi:
    def __init__(self, history, base_files=None):
        self.history = history
        self.base_files = B.INHERITED_DELETE if base_files is None else base_files

    def list_repo_commits(self, repo, repo_type=None, revision=None):
        return [NS(commit_id=c) for c in self.history]

    def list_repo_tree(self, repo, repo_type=None, revision=None, recursive=False):
        return [NS(path=p, size=1) for p in self.base_files]


class MainGate(unittest.TestCase):
    def check(self, head, history=None, **kw):
        history = history if history is not None else [head, B.BASE_COMMIT]
        return P._main_problems(FakeApi(history, **kw), "r", {"main": head})

    def test_accepts_exactly_the_reviewed_heads(self):
        self.assertEqual(B.ACCEPTED_MAIN_HEADS, (B.BASE_COMMIT, B.MAIN_AFTER_EVALUATION, B.MAIN_REVIEWED_HEAD))
        for head in B.ACCEPTED_MAIN_HEADS:
            self.assertEqual(self.check(head), [], head)

    def test_rejects_an_unreviewed_head(self):
        ps = self.check(OTHER)
        self.assertTrue(any("expected one of the reviewed heads" in p for p in ps), ps)

    def test_rejects_a_prefix_or_a_near_miss_of_the_reviewed_head(self):
        self.assertTrue(self.check(B.MAIN_REVIEWED_HEAD[:12]))
        self.assertTrue(self.check(B.MAIN_REVIEWED_HEAD[:-1] + "1"))

    def test_still_requires_the_baseline_in_history(self):
        ps = self.check(B.MAIN_REVIEWED_HEAD, history=[B.MAIN_REVIEWED_HEAD, OTHER])
        self.assertTrue(any("not in the history of main" in p for p in ps), ps)

    def test_still_requires_the_six_inherited_files_in_the_baseline(self):
        ps = self.check(B.MAIN_REVIEWED_HEAD, base_files=B.INHERITED_DELETE[:5])
        self.assertTrue(any("not found in the baseline commit" in p for p in ps), ps)

    def test_branch_is_created_from_the_baseline_not_from_main(self):
        self.assertEqual(B.BASE_COMMIT, "1e8aad270c7f0e1f82d139bbe1e32a345188b697")
        src = open(os.path.join(ROOT, "controlled_experiment", "scripts", "publish_extv2.py")).read()
        self.assertIn("B.BASE_COMMIT", src)
        self.assertIn("delete_patterns", src)


if __name__ == "__main__":
    unittest.main()
