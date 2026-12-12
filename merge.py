"""Combine result files from any number of machines and audit them.
usage: python merge.py "results/**/*.jsonl*"   (plain or .gz files)"""
import glob, gzip, json, sys
from collections import Counter
PI = {10**9: 50847534, 10**10: 455052511, 10**11: 4118054813, 10**12: 37607912018, 10**13: 346065536839, 10**14: 3204941750802,
      10**15: 29844570422669, 10**16: 279238341033925, 10**17: 2623557157654233, 10**18: 24739954287740860}
DMAX_SAFE = 8120   # see the block argument in src/gilbreath.cpp
SAME = ("primes", "last_prime", "depth", "depth_value", "depth_at", "max_gap", "max_gap_at", "gap_hist")  # identical on CPU and GPU
R = {}
for pat in sys.argv[1:]:
    for f in glob.glob(pat, recursive=True):
        for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            try: r = json.loads(line)
            except ValueError: print("skipping incomplete line in", f); continue
            key = (r["from"], r["to"]); core = dict(r)
            if key in R and any(R[key][k] != core[k] for k in SAME): sys.exit(f"MISMATCH between two runs of {key}")
            R[key] = core
if not R: sys.exit("no results")
PI[0] = 0
pos = start = min(R)[0]; primes = 0; gap = depth = 0; gaps = Counter(); rows = []; ok = True
print("records (a chunk shows only its own maximum, so records inside one chunk may be skipped):")
for (a, b), r in sorted(R.items()):
    if a != pos: sys.exit(f"not contiguous: covered {start}..{pos}, next chunk starts at {a}")
    pos = b; primes += r["primes"]; gaps.update({int(k): v for k, v in r["gap_hist"].items()})
    for i, v in enumerate(r["row_max"]):
        if i < len(rows): rows[i] = max(rows[i], v)
        else: rows.append(v)
    if r["max_gap"] > gap: gap = r["max_gap"]; print(f"  gap   {gap:5} after {r['max_gap_at']}")
    if r["depth"] > depth: depth = r["depth"]; print(f"  depth {depth:5} ending at {r['depth_at']}")
    if start in PI and b in PI:  # known pi(b) - pi(start) checks a run that starts at any power of ten
        want = PI[b] - PI[start]; good = primes == want; ok &= good
        print(f"  --- 10^{len(str(b))-1}: primes {primes} {'= known count' if good else 'WRONG, expected ' + str(want)}, depth {depth}, max gap {gap}")
print(f"covered [{start}, {pos}) in {len(R)} chunks, {primes} primes, twin pairs {gaps[2]}")
print(f"commonest gaps: {gaps.most_common(5)}")
print("largest entry by order k:", {k: rows[k-1] for k in (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 800, 1000) if k <= len(rows)})
if depth >= DMAX_SAFE: ok = False
if not ok: print("AUDIT FAILED")
elif start == 0: print("VERIFIED: Gilbreath holds for all primes below", pos)
else: print(f"VERIFIED from {start} to {pos}: Gilbreath holds below {pos}, given an earlier verification below {start} with depth under {DMAX_SAFE}")
