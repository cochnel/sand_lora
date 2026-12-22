"""Volume, hauteur max et pente max aval de chaque dune (h > 0,2 m) d'une simulation à 128 cellules / 40 m."""
import sys, os, numpy as np
from scipy import ndimage
M = 40 / 128
xp = int(sys.argv[1]); d = f"results/sand_height_{xp}"
steps = sorted(int(f[5:10]) for f in os.listdir(d) if f.startswith("sand_") and f.endswith(".npy"))
for s in steps:
    h = np.load(f"{d}/sand_{s:05d}.npy")
    lab, n = ndimage.label(h * M > 0.2, structure=np.ones((3, 3)))
    gx = (np.roll(h, -1, 1) - h)                                   # pente en x (cellules/cellule)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        out.append((h[m].sum() * M ** 3, h[m].max() * M, (-gx[m]).max()))
    out.sort()
    print(s, " | ".join(f"vol {v:6.1f} m³, haut {hh:4.2f} m, pente aval {p:4.2f}" for v, hh, p in out), flush=True)
