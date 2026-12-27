"""Corrélation du dépôt -div(|w|^2 w) du vent au sol (wind2D_start.pt, après mise en régime) avec A et B de Stable Fluids. Usage : screen_dep.py SFXP GROUND XP..."""
import sys, numpy as np, torch
from scipy.ndimage import binary_erosion
sf, G = sys.argv[1], sys.argv[2]
d = torch.load(f"results/sand_height_{sf}/flux_stats.pt", map_location="cpu"); m = binary_erosion(np.load(f"heightmaps/256/{G}.npy") <= 0, iterations=2)
c = lambda a: a[..., -256:, -256:].astype(np.float64)
W, Q = c(d["w"].numpy()), c(d["q"].numpy())
def dep(f): return -(np.gradient(f[0], axis=1) + np.gradient(f[1], axis=0))
B = dep(Q); 
for xp in sys.argv[3:]:
    w = c(torch.load(f"results/sand_height_{xp}/wind2D_start.pt").numpy())[:2]
    D = dep((w ** 2).sum(0)[None] * w)
    print(xp, "corr dépôt / B =", round(np.corrcoef(D[m], B[m])[0, 1], 3))
