"""Après le test « garder la recirculation » : pour chaque sol Poppema et chaque variante du U-Net copié sur Stable Fluids,
part de vent à rebours au sol devant / dans le sillage (fin de simulation), dépôts devant / derrière, temps de vent,
et figure côte à côte avec les mesures de Poppema."""
import sys, re, glob, torch, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.colors import TwoSlopeNorm
sys.path.insert(0, "tools")
import nn_battery as NB, nn_wind_A as A
S, M = sys.argv[1], 14 / 128
G = ["g_0_33", "g_0_5", "g_0_67", "g_0_75"]
VAR = [("pas LoRA 1e-3, ré-opt. /100 pas (avant)", 1368), ("pas LoRA 1e-4, ré-opt. /100 pas", 1376), ("pas LoRA 1e-3, ré-opt. /500 pas", 1380)]
def zones(g, v, gr):
    u = A.ground(g, v)[0].cpu().numpy(); ys, xs = np.where(gr); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    X, Y = np.meshgrid(np.arange(128), np.arange(128)); band = (Y >= y0 - 3) & (Y <= y1 + 3) & ~gr
    return 100 * (u[band & (X >= x0 - 14) & (X < x0)] < 0).mean(), 100 * (u[band & (X > x1) & (X <= x1 + 28)] < 0).mean()
ref = mpimg.imread(f"{S}/popp_Im0.png"); W = ref.shape[1]
fig, ax = plt.subplots(1 + len(VAR), 4, figsize=(13.5, 3.4 * (1 + len(VAR)) + 0.8), gridspec_kw=dict(wspace=0.04, hspace=0.25))
norm = TwoSlopeNorm(vmin=-0.15, vcenter=0, vmax=0.15); cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#6a3d9a")
lines = []
for s, gn in enumerate(G):
    a = ax[0, s]; a.imshow(np.rot90(ref[:, int(s * W / 4) + 3:int((s + 1) * W / 4) - 3], k=-1)); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{gn} — mesures Poppema", fontsize=10)
    A.GROUND = None; A.configure(1340 + s); gr = A.GROUND.cpu().numpy() > 0
    for r, (name, x0) in enumerate(VAR):
        x = x0 + s; a = ax[r + 1, s]; a.set_xticks([]); a.set_yticks([])
        try:
            ck = torch.load(f"results/sand_height_{x}/checkpoint.pt", map_location=A.DEV, weights_only=False)
            h = ck["sand"].float().to(A.DEV); h = h[..., 1:-1, 1:-1] if h.shape[-1] != 128 else h
            f, w = zones(A.make_grid(h), ck["vel"].to(A.DEV), gr)
            d = (np.load(f"results/sand_height_{x}/sand_02000.npy") - np.load(f"results/sand_height_{x}/sand_00000.npy")) * M
            ys, xs = np.where(gr); X = np.arange(128); fr = np.nanmax(np.where(gr, np.nan, d)[:, X < xs.min() - 3]); bk = np.nanmax(np.where(gr, np.nan, d)[:, (X > xs.max() + 5) & (X < xs.max() + 32)])
            t = re.findall(r"vent : (\d+) s", open(f"results/logs/xp{x}.log", encoding="latin-1").read())[-1]
            a.imshow(np.ma.masked_where(gr, d), origin="lower", cmap=cm, norm=norm, extent=[0, 14, 0, 14])
            a.set_title(f"{name}\nà rebours devant {f:.1f} % / sillage {w:.1f} %", fontsize=8.5, color="#1a9850")
            lines.append(f"{gn} | {name:40s} | xp{x} | à rebours devant {f:4.1f} % | sillage {w:4.1f} % | dépôt devant {fr:.2f} m | derrière {bk:.2f} m | vent {t} s")
        except Exception as e:
            a.axis("off"); a.set_title(f"{name}\n(absent : {type(e).__name__})", fontsize=8)
fig.suptitle("U-Net copié sur Stable Fluids : garder la recirculation (pas 2000 ; rouge = dépôt, bleu = érosion)", fontsize=12)
plt.savefig("results/nn_poppema4/recirculation_test.png", dpi=95, bbox_inches="tight")
open("results/nn_poppema4/recirculation_test.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
