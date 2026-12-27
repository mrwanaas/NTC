"""Compress the maps of one material (same size) together.
Usage: python neural_texture_v3.py color.png normal.png roughness.png
"""
import argparse, math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--down", type=int, default=8, help="latent grid is this much smaller")
p.add_argument("--channels", type=int, default=12)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--hi", type=int, default=3, help="channels of the second, half-size grid")
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--normal-weight", type=float, default=1.0)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
maps = [np.array(Image.open(f).convert("RGB")) for f in a.images]
img = torch.from_numpy(np.concatenate(maps, axis=2)).float().to(dev) / 255
H, W, C = img.shape
h, w = max(1, H // a.down), max(1, W // a.down)

grid = torch.nn.Parameter(torch.zeros(1, a.channels, h, w, device=dev))
fine = torch.nn.Parameter(torch.zeros(1, a.hi, H // 2, W // 2, device=dev))
weight = torch.ones(C, device=dev)
for n, f in enumerate(a.images):
    if "normal" in f.lower():
        weight[3*n:3*n+3] = a.normal_weight
net = torch.nn.Sequential(
    torch.nn.Linear(a.channels + a.hi + 8, a.hidden), torch.nn.GELU(),
    torch.nn.Linear(a.hidden, a.hidden), torch.nn.GELU(),
    torch.nn.Linear(a.hidden, C),
).to(dev)
opt = torch.optim.Adam([{"params": [grid, fine], "lr": 0.05},
                        {"params": net.parameters(), "lr": 0.005}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
size = torch.tensor([w, h], device=dev)


def decode(x, y, train):
    uv = torch.stack([(x + 0.5) / W, (y + 0.5) / H], -1)
    feats = []
    for p_ in (grid, fine):
        g = torch.tanh(p_)
        if train:  # noise imitates 8-bit storage
            g = g + (torch.rand_like(g) - 0.5) / 127.5
        else:      # real 8-bit rounding
            g = torch.round(g * 127.5) / 127.5
        z = F.grid_sample(g, (uv * 2 - 1).view(1, 1, -1, 2), align_corners=False)
        feats.append(z[0, :, 0].T)
    for cells in (size, torch.tensor([W // 2, H // 2], device=dev)):
        f = (uv * cells % 1) * 2 * math.pi  # position inside one grid cell
        feats += [f.sin(), f.cos()]
    return net(torch.cat(feats, -1))

for step in range(a.steps):
    x = torch.randint(W, (16384,), device=dev)
    y = torch.randint(H, (16384,), device=dev)
    loss = ((decode(x, y, True) - img[y, x]).pow(2) * weight).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 500 == 0:
        print(f"step {step}  loss {loss.item():.5f}")

with torch.no_grad():
    yy, xx = torch.meshgrid(torch.arange(H, device=dev),
                            torch.arange(W, device=dev), indexing="ij")
    out = torch.cat([decode(x, y, False) for x, y in
                     zip(xx.flatten().split(65536), yy.flatten().split(65536))])
    out = out.clamp(0, 1).view(H, W, C)
    out = torch.round(out * 255) / 255

mine = h * w * a.channels + fine.numel() + sum(q.numel() for q in net.parameters()) * 2
bc7 = math.ceil(W / 4) * math.ceil(H / 4) * 16 * len(maps)
print(f"BC7: {bc7/1024:.0f} KB | yours: {mine/1024:.0f} KB | {bc7/mine:.1f}x smaller")
for n, f in enumerate(a.images):
    o, t = out[..., 3*n:3*n+3], img[..., 3*n:3*n+3]
    print(f"{f}: PSNR {-10 * math.log10(F.mse_loss(o, t).item() + 1e-12):.1f} dB")
    Image.fromarray((o * 255).round().byte().cpu().numpy()).save(f"result_{n}.png")
