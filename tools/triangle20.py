"""Draws Gilbreath's triangle for the first N primes as triangle20.svg / .png (each entry centred below the two it comes from).
Usage: python triangle20.py [N]   (PNG via headless Chrome or Edge, if found)"""
import os, subprocess, sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
HERE = os.path.dirname(os.path.abspath(__file__))
primes = [p for p in range(2, 1000) if all(p % d for d in range(2, int(p**.5) + 1))][:N]
rows = [primes]
while len(rows[-1]) > 1:
    r = rows[-1]; rows.append([abs(r[i + 1] - r[i]) for i in range(len(r) - 1)])

W, H, PAD = 26, 20, 24                       # px per entry across, per row down
width = PAD * 2 + W * (N - 1) + 40
height = PAD * 2 + H * (len(rows) - 1) + 20
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       f'<rect width="100%" height="100%" fill="#ffffff"/>',
       '<g font-family="Consolas, \'Cascadia Mono\', \'DejaVu Sans Mono\', monospace" font-size="10pt" text-anchor="middle">']
for k, r in enumerate(rows):
    y = PAD + 14 + H * k
    for i, v in enumerate(r):
        x = PAD + 20 + W * (i + k / 2)        # halfway between the two entries above
        style = ' font-weight="bold"' if k == 0 else ' fill="#d4561a" font-weight="bold"' if i == 0 else ' fill="#191919"'
        out.append(f'<text x="{x:g}" y="{y}"{style}>{v}</text>')
out += ['</g>', '</svg>']
svg = os.path.join(HERE, "triangle20.svg")
open(svg, "w", encoding="utf-8").write("\n".join(out))

png = os.path.join(HERE, "triangle20.png")
for b in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
    if os.path.exists(b):
        subprocess.run([b, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--user-data-dir=" + os.path.join(os.environ.get("TEMP", HERE), "tri20-profile"),
                        f"--window-size={width},{height}", "--screenshot=" + png, "file:///" + svg.replace("\\", "/")], capture_output=True)
        break
print("leading entries:", [r[0] for r in rows[1:]])
print("wrote", svg, "and", png if os.path.exists(png) else "(no PNG: no browser found)")
