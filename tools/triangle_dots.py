"""Gilbreath's triangle for the first N primes, each number on a circle in the colours of the plots.html pictures:
0 dark, 1 and 2 blue, bigger values orange (brighter = bigger). Text colour is picked per circle for contrast.
Writes triangle_dots.svg and triangle_dots.png. Usage: python triangle_dots.py [N]"""
import math, os, subprocess, sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
HERE = os.path.dirname(os.path.abspath(__file__))
primes = [p for p in range(2, 100000) if all(p % d for d in range(2, int(p**.5) + 1))][:N]
rows = [primes]
while len(rows[-1]) > 1:
    r = rows[-1]; rows.append([abs(r[i + 1] - r[i]) for i in range(len(r) - 1)])
top = max(max(r) for r in rows[1:])

LO, HI = (0x6b, 0x2f, 0x12), (0xff, 0xd9, 0xa0)     # orange ramp from plots.py
def fill(v):
    if v == 0: return (0x10, 0x16, 0x22)
    if v <= 2: return (0x2c, 0x55, 0x8c)
    t = (math.log(v / 3) / math.log(top / 3)) ** .7 if top > 3 else 1
    return tuple(round(a + (b - a) * t) for a, b in zip(LO, HI))
def lum(c):
    f = [x / 255 for x in c]; f = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in f]
    return .2126 * f[0] + .7152 * f[1] + .0722 * f[2]
def ink(c):  # whichever of near-white / near-black contrasts more with the circle
    L = lum(c); return "#ffffff" if (1.05) / (L + .05) >= (L + .05) / (lum((0x14, 0x10, 0x0c)) + .05) else "#14100c"
hexc = lambda c: "#%02x%02x%02x" % c

R = 11; W = 2 * R + 2; H = round(W * .87)          # touching-hexagon spacing with a 2 px gap
PW = max(len(str(p)) for p in primes) * 8 + 10    # room for the vertical primes
PAD = 20
width = 2 * PAD + W * N; height = 2 * PAD + PW + H * (len(rows) - 1)
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       f'<rect width="100%" height="100%" fill="#05070b"/>',
       '<g font-family="Consolas, \'Cascadia Mono\', \'DejaVu Sans Mono\', monospace" font-size="10pt" text-anchor="middle">']
for i, p in enumerate(primes):                     # the primes, written upwards, centred on their column
    x = PAD + R + W * i; y = PAD + PW - 6
    out.append(f'<text x="{x}" y="{y}" transform="rotate(-90 {x} {y})" text-anchor="start" dominant-baseline="central" fill="#c9d3e3" font-weight="bold">{p}</text>')
for k in range(1, len(rows)):
    y = PAD + PW + R + H * (k - 1)
    for i, v in enumerate(rows[k]):
        x = PAD + R + W * (i + k / 2)              # centred below the two numbers it comes from
        c = fill(v)
        out.append(f'<circle cx="{x:g}" cy="{y}" r="{R}" fill="{hexc(c)}"/><text x="{x:g}" y="{y}" dominant-baseline="central" fill="{ink(c)}"{" font-weight=\"bold\"" if v != 0 else ""}>{v}</text>')
out += ['</g>', '</svg>']
svg = os.path.join(HERE, "triangle_dots.svg")
open(svg, "w", encoding="utf-8").write("\n".join(out))
png = os.path.join(HERE, "triangle_dots.png")
for b in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
    if os.path.exists(b):
        subprocess.run([b, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--user-data-dir=" + os.path.join(os.environ.get("TEMP", HERE), "tri-dots-profile"),
                        f"--window-size={width},{height}", "--screenshot=" + png, "file:///" + svg.replace("\\", "/")], capture_output=True)
        break
print(f"{width}x{height} px, largest entry below the primes {top};", "inks:", sorted({ink(fill(v)) + ' on ' + str(v) for v in (0, 1, 2, 3, 4, 6, 8, 10, 14, 18, 22) if v <= top}))
print("wrote", svg, "and", png if os.path.exists(png) else "(no PNG)")
