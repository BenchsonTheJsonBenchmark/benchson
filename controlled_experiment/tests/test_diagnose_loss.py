"""Torch-free tests for diagnose_loss.py helpers and the read-only BGU check script.
The diagnostic itself needs torch/transformers/peft and is run in the training environment (not here)."""
import ast, os, re, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SC)
import diagnose_loss as D

ORIG = os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py")


def class_source(path, name):
    with open(path) as f:
        src = f.read()
    for n in ast.parse(src).body:
        if isinstance(n, ast.ClassDef) and n.name == name:
            return ast.get_source_segment(src, n)


class T(unittest.TestCase):
    def test_collator_is_original_up_to_lazy_torch_import(self):
        orig = class_source(ORIG, "PaddingCollator")
        mine = class_source(D.__file__, "PaddingCollator").replace("        import torch\n", "")
        self.assertEqual(orig, mine)

    def test_case_windows_and_expected_items(self):
        c = D.build_train_cases()
        self.assertTrue(all(len(r) == D.WINDOW == 16 for r in c.values()))
        exp = {k: D.shifted_supervised(v) for k, v in c.items()}
        self.assertEqual(list(exp.values()), [80, 48, 70, 0])
        self.assertEqual(sum(1 for r in c["4_entire_window_zero_valid_targets"] for x in r["labels"] if x != -100), 0)
        fm = c["3_one_fully_masked_microbatch_in_valid_window"]
        self.assertTrue(all(x == -100 for r in fm[:2] for x in r["labels"]))       # micro-batch 0 fully masked
        self.assertTrue(any(x != -100 for r in fm[2:4] for x in r["labels"]))      # next micro-batch has targets

    def test_eval_cases(self):
        e = D.build_eval_cases()
        self.assertEqual([len(v) for v in e.values()], [8, 16, 8])
        self.assertEqual(D.shifted_supervised(e["5a_eval_single_fully_masked_batch"]), 0)

    def test_supervised_rows_have_targets_after_shift(self):
        for i in range(4):
            self.assertGreater(D.shifted_supervised([D.make_row(i, True)]), 0)

    def test_verdict_logic(self):
        ok = {"micro_batch_losses": [1.0, 0.0], "training_step_returns_last": 0.5, "grads_finite_before_optimizer_step": True,
              "trainable_params_finite_after_step": True}
        self.assertTrue(D.verdict(ok)["optimizer_step_safe"])
        for k, v in (("micro_batch_losses", [float("nan")]), ("grads_finite_before_optimizer_step", False),
                     ("trainable_params_finite_after_step", False), ("grads_finite_before_optimizer_step", None)):
            self.assertFalse(D.verdict({**ok, k: v})["optimizer_step_safe"], k)

    def test_nan_is_never_filtered(self):
        with open(D.__file__) as f:
            src = f.read()
        self.assertIn("logging_nan_inf_filter=False", src)
        self.assertNotIn("nan_to_num", src)

    def test_bgu_script_is_read_only(self):
        with open(os.path.join(SC, "bgu_env_check.sh")) as f:
            s = f.read()
        code = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
        for bad in (r"\bpip\b", r"\bconda (install|create|update)", r"\brm\b", r"\bmv\b", r"\bsbatch\b", r"\bsrun\b", r"\bgit\b", r"\bcurl\b", r"\bwget\b", r"printenv", r"(^|[;&|(]\s*)env\b"):
            self.assertIsNone(re.search(bad, code), bad)
        self.assertNotIn(">>", code)


if __name__ == "__main__":
    unittest.main()
