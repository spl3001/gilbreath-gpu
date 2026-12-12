"""usage: compare.py CPU_FILE GPU_FILE   (plain or .gz)
Compare two result files chunk by chunk (CPU vs GPU): every invariant field, events, and row_max where the GPU promises exactness.
Only the GPU chunks that the CPU file covers completely are compared. The CPU file may use smaller chunks (the CPU engine runs one
chunk per thread, so for example 100 chunks of 1e11 keep 16 threads busy); they are added up first, which is exact because chunks
join exactly (see the block argument in src/gilbreath.cpp)."""
import gzip, json, sys

def load(f):
    rows = {}
    for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
        if line.strip():
            r = json.loads(line); rows[(r["from"], r["to"])] = r
    return rows

def combine(parts):
    """Combine consecutive chunks into one record for their union."""
    parts = sorted(parts, key=lambda r: r["from"])
    out = {"from": parts[0]["from"], "to": parts[-1]["to"], "primes": 0, "last_prime": parts[-1]["last_prime"],
           "depth": -1, "max_gap": -1, "gap_hist": {}, "row_max": [], "events": []}
    for r in parts:
        out["primes"] += r["primes"]
        if r["depth"] > out["depth"]: out.update(depth=r["depth"], depth_value=r["depth_value"], depth_at=r["depth_at"])
        if r["max_gap"] > out["max_gap"]: out.update(max_gap=r["max_gap"], max_gap_at=r["max_gap_at"])
        for k, v in r["gap_hist"].items(): out["gap_hist"][k] = out["gap_hist"].get(k, 0) + v
        rm = out["row_max"]
        for i, v in enumerate(r["row_max"]):
            if i < len(rm): rm[i] = max(rm[i], v)
            else: rm.append(v)
        out["events"] += r["events"]
    return out

A, B = load(sys.argv[1]), load(sys.argv[2])
pairs = []
for (lo, hi), b in sorted(B.items()):
    parts = [a for (x, y), a in A.items() if lo <= x and y <= hi]
    if parts and sum(a["to"] - a["from"] for a in parts) == hi - lo: pairs.append((combine(parts), b, len(parts)))
assert pairs, "the CPU file covers no GPU chunk completely"
for a, b, n in pairs:
    k = (b["from"], b["to"])
    for f in ("primes", "last_prime", "depth", "depth_value", "depth_at", "max_gap", "max_gap_at"): assert a[f] == b[f], (k, f, a[f], b[f])
    assert {int(x): v for x, v in a["gap_hist"].items()} == {int(x): v for x, v in b["gap_hist"].items()}, (k, "gap_hist")
    ra, rb = a["row_max"], b["row_max"]; assert len(ra) == len(rb), (k, "rows", len(ra), len(rb))
    exact = 0
    for i, (x, y) in enumerate(zip(ra, rb)):
        if i >= 400 or x > 508: assert x == y, (k, "row", i, x, y); exact += 1
        else: assert y <= x, (k, "row", i, x, y)
    ea, eb = ({(e[0], e[1]) for e in r["events"]} for r in (a, b)); assert ea == eb, (k, "events", ea ^ eb)
    print(k, f"same ({n} CPU chunks): primes", a["primes"], "depth", a["depth"], "gap", a["max_gap"],
          f"rows compared exactly {exact}/{len(ra)}", "events", len(ea))
print(f"{len(pairs)} GPU chunk(s) match the CPU run")
