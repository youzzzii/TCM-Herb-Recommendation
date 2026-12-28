import sys, subprocess, hashlib
from pathlib import Path

for script in ["rerank", "export", "run", "stack", "w45"]:
    subprocess.run([sys.executable, script + ".py"], check=True)
digest = hashlib.sha256(Path("results/submission_W45.csv").read_bytes()).hexdigest()
print(digest)
assert digest == "6c5e39e111f39612416f872bd540966567b90b29ee69f03d6d99723ea22b30e5"
