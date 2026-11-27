#!/usr/bin/env bash
# Bisect a process-exit SIGSEGV seen after test_zero_safe_trainer_torch finished. Read-only, CPU only, no installs, no downloads.
# Usage (BGU compute node, diagnostic env active, from the dir holding scripts/ and tests/):  bash scripts/diagnose_exit_segfault.sh 2>&1 | tee seg_$(date +%Y%m%d_%H%M%S).txt
# Exit code 139 = SIGSEGV. A segfault with every test passed is a native-library shutdown fault, not a test failure.
export CUDA_VISIBLE_DEVICES=""
PY="python -X faulthandler -W error::ResourceWarning"
run() { echo "=== $1"; shift; "$@" >/tmp/seg_out.$$ 2>&1; rc=$?; tail -n 3 /tmp/seg_out.$$; echo "exit=$rc"; }
run "A import torch only"                    $PY -c "import torch"
run "B torch + a tiny backward"              $PY -c "import torch; x=torch.randn(4,4,requires_grad=True); x.sum().backward()"
run "C import transformers+peft"             $PY -c "import torch, transformers, peft"
run "D torch import, 1 thread"               env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -c "import torch; x=torch.randn(64,64,requires_grad=True); (x@x).sum().backward()"
T=tests/test_zero_safe_trainer_torch.py
run "E whole module"                         $PY -m unittest discover -s tests -p "test_zero_safe_trainer_torch.py"
run "F whole module, 1 thread"               env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m unittest discover -s tests -p "test_zero_safe_trainer_torch.py"
run "G whole module, os._exit at end"        $PY -c "import sys,unittest,os; sys.path.insert(0,'tests'); r=unittest.main(module='test_zero_safe_trainer_torch',exit=False,verbosity=0).result; os._exit(0 if r.wasSuccessful() else 1)"
echo "=== H each test alone (exit code per test)"
for t in $($PY -c "
import sys,unittest; sys.path.insert(0,'tests')
s=unittest.defaultTestLoader.loadTestsFromName('test_zero_safe_trainer_torch')
def walk(x):
    for i in x:
        (walk(i) if isinstance(i,unittest.TestSuite) else print(i.id()))
walk(s)"); do
  $PY -m unittest "$t" >/tmp/seg_out.$$ 2>&1; echo "exit=$? $t"
done
echo "Interpretation: crash only in E/F/H after OK -> shutdown fault in torch/threads; fixed by G or 1 thread -> thread-pool teardown; crash already in A/C -> environment, unrelated to this code."
