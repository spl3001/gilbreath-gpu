"""Depth around one known big gap, for primes of any size (CPU only, idle priority).
usage: deep_spot.py "<prime, e.g. 7910896513 * 283# / 30 - 6480>" <gap> [processes] [columns each side]

Finds the consecutive primes on both sides of the gap and builds that piece of the triangle.
Every entry above 2 that it reports is a real entry of Gilbreath's triangle, so the depth is a true
local value as long as it stays below the columns kept on each side (checked).
Composites are proven composite; primes are strong probable primes to bases 2, 3, 5, 7."""
import ctypes, math, re, sys, time
from multiprocessing import Pool
import numpy as np

def small_primes(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n**.5) + 1):
        if s[i]: s[i * i::i] = False
    return np.nonzero(s)[0].tolist()

def parse(text):
    m = re.fullmatch(r"\s*(\d+)\s*(?:\*\s*(\d+)#\s*/\s*(\d+)\s*-\s*(\d+))?\s*", text)
    if not m: raise SystemExit("cannot read " + text)
    if not m[2]: return int(m[1])
    n = int(m[1]) * math.prod(small_primes(int(m[2])))
    assert n % int(m[3]) == 0
    return n // int(m[3]) - int(m[4])

def strong(n, base):
    d = n - 1; s = (d & -d).bit_length() - 1
    x = pow(base, d >> s, n)
    if x == 1 or x == n - 1: return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1: return True
    return False

def idle():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x40)

def test(job):
    P, offs = job
    return [o for o in offs if all(strong(P + o, b) for b in (2, 3, 5, 7))]

def primes_around(P, gap, side, procs):
    """Offsets from P of `side` primes up to P and `side` primes from P + gap."""
    q = small_primes(3_000_000)
    reach = int(1.06 * side * math.log(P)) + 4 * gap
    lo = -reach - (reach & 1)                       # even offset, P odd: candidates are P + lo + 2 i
    n = reach + 1
    ok = np.ones(n, bool)
    for p in q[1:]:
        i = (-(P + lo)) * ((p + 1) // 2) % p        # P + lo + 2 i = 0 mod p
        ok[i::p] = False
        if P + lo <= p: raise SystemExit("prime too small for this tool")
    cand = (lo + 2 * np.nonzero(ok)[0]).tolist()
    jobs = [(P, cand[i:i + 200]) for i in range(0, len(cand), 200)]
    with Pool(procs, idle) as pool:
        found = [o for part in pool.imap(test, jobs) for o in part]
    at = found.index(0)
    assert found[at + 1] == gap, f"gap is {found[at + 1]}, expected {gap}"
    assert at + 1 >= side and len(found) - at - 1 >= side, "window too short"
    return found[at + 1 - side:at + 1 + side], len(cand)

def main():
    idle()
    P, gap = parse(sys.argv[1]), int(sys.argv[2])
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    side = int(sys.argv[4]) if len(sys.argv) > 4 else int(1.5 * gap) + 1000
    t = time.time()
    off, tests = primes_around(P, gap, side, procs)
    t1 = time.time()
    a = np.diff(np.array(off, np.int64)).astype(np.int32)   # row 1; a[i] uses gap columns i .. i+k-1
    g = side - 1                                            # column of the big gap
    assert a[g] == gap
    deep = plain = 0; wit = None
    for k in range(1, side):
        if k > 1: a = np.abs(a[1:] - a[:-1])
        big = np.nonzero(a > 2)[0]
        if len(big):
            deep = k; wit = (int(a[big[-1]]), int(big[-1]))
            if plain < k and ((big + k - 1 < g) | (big > g)).any(): plain = k
        else: break                                         # all 0/2 from here on
    else: raise SystemExit("not settled inside the window: give more columns")
    v, i = wit
    print(f"{len(str(P))} digits, gap {gap}: depth {deep + 1}  (row {deep} still has a {v}, using primes P{off[i]:+d} .. P{off[i + deep]:+d})")
    print(f"   ordinary gaps beside it, without the big one: {plain + 1}; {2 * side} primes, {tests} tested, {t1 - t:.0f} s + {time.time() - t1:.0f} s triangle", flush=True)

if __name__ == "__main__":
    main()
