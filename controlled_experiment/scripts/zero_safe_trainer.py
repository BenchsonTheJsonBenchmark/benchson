"""ZeroSafeTrainer = ZeroSafeMixin + transformers.Trainer. Needs transformers (training environment). See zero_safe_core.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import Trainer  # noqa: E402

from zero_safe_core import ZeroSafeMixin  # noqa: E402


class ZeroSafeTrainer(ZeroSafeMixin, Trainer):
    instances = []  # lets a wrapper read the counters after an unmodified train_lora.py main() returns

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ZeroSafeTrainer.instances.append(self)
