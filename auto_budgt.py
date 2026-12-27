"""Find the smallest setting where every map reaches the target PSNR.
Usage: python auto_budget.py --target 38 color.png normal.png roughness.png
Needs neural_texture_v3.py in the same folder.
"""
import argparse, re, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--target", type=float, default=38)
p.add_argument("--steps", type=int, default=30000)
a = p.parse_args()

# (down, channels, hi), smallest file first
SETTINGS = [(16, 12, 1),(12, 12, 1), (8, 12, 1), (4, 8, 1), (4, 12, 1), (4, 12, 3), (4, 24, 4)]

for down, channels, hi in SETTINGS:
    print(f"\n--down {down} --channels {channels} --hi {hi}", flush=True)
    cmd = [sys.executable, "neural_texture_v3.py", *a.images,
           "--down", str(down), "--channels", str(channels),
           "--hi", str(hi), "--steps", str(a.steps)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(out.stderr)
    print("\n".join(l for l in out.stdout.splitlines() if not l.startswith("step")))
    scores = [float(s) for s in re.findall(r"PSNR ([\d.]+) dB", out.stdout)]
    if min(scores) >= a.target:
        print(f"\nBEST: --down {down} --channels {channels} --hi {hi}")
        break
else:
    print("\nNo setting reached the target.")
