"""Download the LEMON preprocessed resting EEG (EC/EO, 203 subjects, 11.9 GB) from the provider's
public S3 copy (fcp-indi), resuming partial files. Needs <dir>/keys.txt (keys from the S3 listing).
    python -I scripts/fetch_lemon.py ~/eeg_data/lemon_s3
"""
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
d = sys.argv[1]
keys = [k.strip() for k in open(os.path.join(d, "keys.txt")) if k.strip()]
def get(k):
    out = os.path.join(d, os.path.basename(k))
    for _ in range(4):
        r = subprocess.run(["curl", "-s", "--retry", "3", "--max-time", "900", "-C", "-", "-o", out,
                            "https://fcp-indi.s3.amazonaws.com/" + k])
        if r.returncode in (0, 33):
            return 0
    return 1
with ThreadPoolExecutor(8) as ex:
    fails = sum(ex.map(get, keys))
print("LEMON_DONE failures", fails, flush=True)
