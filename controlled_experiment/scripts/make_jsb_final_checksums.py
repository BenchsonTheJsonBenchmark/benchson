"""Write SHA256SUMS.txt for the JSONSchemaBench final package (every file except SHA256SUMS.txt itself)."""
import argparse
import hashlib
import os

ap = argparse.ArgumentParser()
ap.add_argument("--package", required=True)
a = ap.parse_args()
lines = []
for d, _, fs in sorted(os.walk(a.package)):
    for f in sorted(fs):
        p = os.path.join(d, f)
        rel = os.path.relpath(p, a.package)
        if rel == "SHA256SUMS.txt" or f.endswith(".pyc"):
            continue
        lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
open(os.path.join(a.package, "SHA256SUMS.txt"), "w").write("\n".join(lines) + "\n")
print(len(lines), "files")
