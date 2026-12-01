"""Finish a partially downloaded file whose remainder is held in 8 ordered part files (parts/p0..p7, covering
[S, TOT) in equal chunks) by fetching each part's missing tail in sub-ranges in parallel, then assembling.
Run from the directory containing the file. Usage: python fetch_gaps.py URL FILE S TOT SUBPARTS"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

url, fn, S, TOT, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
assert os.path.getsize(fn) == S, "base file changed"
P = 8; CH = -(-(TOT - S) // P)
jobs = []
for i in range(P):
    st = S + i * CH; en = min(st + CH - 1, TOT - 1)
    have = os.path.getsize(f"parts/p{i}")
    g0 = st + have; n = en - g0 + 1
    if n <= 0:
        continue
    sub = -(-n // K)
    for j in range(K):
        a = g0 + j * sub; b = min(a + sub - 1, en)
        if a <= b:
            jobs.append((f"parts/p{i}_{j:02d}", a, b))


def fetch(job):
    path, a, b = job
    for _ in range(30):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= b - a + 1:
            return path
        with open(path, "ab") as f:
            subprocess.run(["curl", "-s", "--max-time", "900", "-r", f"{a + have}-{b}", url], stdout=f)
    raise RuntimeError(path)


with ThreadPoolExecutor(32) as ex:
    list(ex.map(fetch, jobs))
with open(fn, "ab") as out:
    for i in range(P):
        for name in [f"parts/p{i}"] + sorted(p for p in (f"parts/{x}" for x in os.listdir("parts")) if p.startswith(f"parts/p{i}_")):
            with open(name, "rb") as f:
                while chunk := f.read(1 << 24):
                    out.write(chunk)
print("final", os.path.getsize(fn), "expected", TOT)
