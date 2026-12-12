"""Draws plots.html from the results so far. Usage: python plots.py   (CPU only, idle priority; safe while the GPU run is going)
Depths measured around single gaps are cached in results/spots.json, so a second run only measures what is new."""
import base64, gzip, json, math, os, re, struct, subprocess, sys, zlib
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
sys.path.insert(0, "tests")
IDLE = getattr(subprocess, "IDLE_PRIORITY_CLASS", 0)
EXE = os.path.join("build", "gilbreath.exe" if os.name == "nt" else "gilbreath")
CACHE = os.path.join("results", "spots.json")

# Record ("maximal") gaps from 4e16 on, public prime gap list; those ahead of the run are spot checks only.
RECORD_GAPS = [(1184, 43841547845541059), (1198, 55350776431903243), (1220, 80873624627234849), (1328, 352521223451364323),
               (1442, 804212830686677669), (1488, 5733241593241196731), (1572, 18571673432051830099),
               (1676, 20733746510561442863), (1724, 68068810283234182907), (1854, 101412319996363309069)]
# Continuous searches: limit, biggest gap below it, depth, source.
SEARCHED = [(1e6, 114), (1e7, 154), (1e8, 220), (1e9, 282), (1e10, 354), (1e11, 464), (1e12, 540), (1e13, 674)]
PUBLISHED = [(1e14, 766, 693, "Plouffe"), (1e15, 906, 800, "Colonna"), (1e16, 1132, 969, "Delaveau")]

def load(path):
    rows = {}
    if not os.path.exists(path) and os.path.exists(path + ".gz"): path += ".gz"
    for l in (gzip.open(path, "rt") if path.endswith(".gz") else open(path)):
        if l.endswith("]}\n"):
            r = json.loads(l); rows[r["from"]] = r
    out, at = [], min(rows)
    while at in rows: out.append(rows[at]); at = rows[at]["to"]
    return out

def measure(spots, primes):
    todo = [p for p in primes if str(p) not in spots]
    for i in range(0, len(todo), 400):
        out = subprocess.run([EXE, "near"] + [str(p) for p in todo[i:i + 400]], capture_output=True, text=True, creationflags=IDLE, check=True).stdout
        for m in re.finditer(r"^(\d+)  depth (\d+)", out, re.M): spots[m[1]] = int(m[2])
        json.dump(spots, open(CACHE, "w")); print("measured", min(i + 400, len(todo)), "of", len(todo), flush=True)

def triangle_png(P, gap, rows, half):
    """One pixel per entry, row k centred, so the big gap's influence spreads as a wedge. Entries above 2 drawn 3 px wide."""
    import deep_spot
    side = rows + half + 50
    off, _ = deep_spot.primes_around(P, gap, side, 4)
    a = np.abs(np.diff(np.array(off, np.int64))).astype(np.int32); g = side - 1
    img = np.zeros((rows, 2 * half + 1, 3), np.uint8)
    lo, hi = np.array([0x6b, 0x2f, 0x12]), np.array([0xff, 0xd9, 0xa0])
    for k in range(1, rows + 1):
        if k > 1: a = np.abs(a[1:] - a[:-1])
        s = g - half - k // 2
        pad = a[s - 1:s + 2 * half + 2]
        big = np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:]); mid = pad[1:-1]
        c = np.where((mid == 0)[:, None], [0x10, 0x16, 0x22], [0x2c, 0x55, 0x8c])
        t = np.clip(np.log(np.maximum(big, 3) / 3) / math.log(gap / 3), 0, 1)[:, None]
        img[k - 1] = np.where((big > 2)[:, None], lo + (hi - lo) * t ** .7, c)
    raw = b"".join(b"\0" + r.tobytes() for r in img)
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", img.shape[1], rows, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b"")).decode()

def main():
    R = load("results/from_1e16/pc.jsonl"); low = load("results/to_1e13.jsonl")
    reached = R[-1]["to"]
    spots = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    measure(spots, [r["max_gap_at"] for r in R])
    for gap, p in RECORD_GAPS:
        if str(p) not in spots:
            out = subprocess.run([sys.executable, "tests/deep_spot.py", str(p), str(gap), "4"], capture_output=True, text=True, check=True).stdout
            spots[str(p)] = int(re.search(r"depth (\d+)", out)[1]); json.dump(spots, open(CACHE, "w"))
    for x, _ in SEARCHED[:5]:
        if f"to{x:.0f}" not in spots:
            if x < 1e8: out = subprocess.run([EXE, "run", "--to", str(int(x)), "--threads", "1", "--chunk", "1e8"], capture_output=True, text=True, creationflags=IDLE, check=True).stdout
            else: out = subprocess.run([EXE, "run", "--to", str(int(x)), "--threads", "4", "--chunk", "1e8"], capture_output=True, text=True, creationflags=IDLE, check=True).stdout
            spots[f"to{x:.0f}"] = int(re.search(r"depth (\d+)", out)[1]); json.dump(spots, open(CACHE, "w"))

    blocks, gaps = Counter(), Counter(); events = []
    for r in R:
        for k, v in r["block_depth"].items(): blocks[int(k)] += v
        for k, v in r["gap_hist"].items(): gaps[int(k)] += v
        events += r["events"]
    primes, nblocks = sum(gaps.values()), sum(blocks.values())
    def quantile(q):
        c = 0
        for k in sorted(blocks):
            c += blocks[k]
            if c >= q * nblocks: return k
    deepest = max(R, key=lambda r: r["depth"]); widest = max(R, key=lambda r: r["max_gap"])
    scatter = [[r["max_gap"], spots[str(r["max_gap_at"])], str(r["max_gap_at"])] for r in R]
    size = [[x, g, spots[f"to{x:.0f}"] if x <= 1e10 else max(r["depth"] for r in low if r["to"] <= x), "our own run"] for x, g in SEARCHED]
    size += [[x, g, d, s] for x, g, d, s in PUBLISHED]
    size += [[reached, max(1132, widest["max_gap"]), max(969, deepest["depth"]), "this run"]]
    ahead = [[p, g, spots[str(p)], "spot check"] for g, p in RECORD_GAPS if p > reached]
    binned = Counter()
    for k, v in blocks.items(): binned[k // 20 * 20] += v
    ratio = np.array([d / g for g, d, _ in scatter])
    smallest_missing = next(g for g in range(2, 5000, 2) if not gaps[g])
    D = dict(scatter=scatter, size=size, ahead=ahead, blocks=sorted(binned.items()), nblocks=nblocks, gaps=[[g, gaps[g] / primes * 100, gaps[g]] for g in range(2, 122, 2)],
             reached=reached, primes=primes, median=quantile(.5), q99=quantile(.99), deepest=[deepest["depth"], str(deepest["depth_at"])], widest=[widest["max_gap"], str(widest["max_gap_at"])])
    print(json.dumps(dict(reached=reached, primes=primes, blocks=nblocks, per_block=primes / nblocks, median=D["median"], q99=D["q99"], ratio_median=float(np.median(ratio)), ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
          corr=float(np.corrcoef([s[0] for s in scatter], [s[1] for s in scatter])[0, 1]), above_line=int((ratio > 1).sum()), n=len(ratio), low=sorted(scatter, key=lambda s: s[1] / s[0])[:3], high=sorted(scatter, key=lambda s: -s[1] / s[0])[:3],
          twins=gaps[2], cousins=gaps[4], missing=smallest_missing, g6=gaps[6] / primes, size=size, ahead=ahead, events=len(events), tail=sorted(binned.items())[-8:]), indent=0))
    top = max(scatter, key=lambda s: s[1])
    D["pic"] = dict(gap=top[0], depth=top[1], at=top[2])
    png = triangle_png(int(top[2]), top[0], top[1] + 60, 560)
    html = open("plots_template.html", encoding="utf-8").read().replace("/*DATA*/null", json.dumps(D)).replace("PNGDATA", png).replace("PNGTWO", triangle_png(55350776431903243, 1198, 480, 560))
    open("plots.html", "w", encoding="utf-8").write(html)
    print("wrote plots.html", len(html) // 1024, "KB")

if __name__ == "__main__":
    main()
