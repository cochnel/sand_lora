"""Figure Poppema 256 sur les 4 sols, même durée physique (pas 4000 en 256 = 2000 en 128) : mesures / énergie seule /
U-Net + LoRA avec proximité. Usage : poppema256_final_fig.py SCRATCH OUT.png"""
import sys, os, re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
S, out = sys.argv[1], sys.argv[2]
ref = mpimg.imread(f"{S}/popp_Im0.png"); W = ref.shape[1]
cols = ["0.33", "0.5", "0.67", "0.75"]
rows = [("Énergie seule\n(sans Stable Fluids)", [1437, 1438, 1432, 1439]),
        ("Stable Fluids + énergie\n(sans réseau)", [1416, 1419, 1412, 1422]),
        ("Stable Fluids + réseau LoRA\n(600 it., rappel SF μ=10)", [1453, 1455, 1456, 1454]),
        ("Stable Fluids + réseau LoRA\n(rappel SF seulement dans le sillage)", [1459, 1460, 1461, 1462])]
def wind_time(x):
    try: return float(re.findall(r"vent : (\d+) s", open(f"results/logs/xp{x}.log", encoding="latin-1").read())[-1])
    except Exception: return None
fig, ax = plt.subplots(len(rows) + 1, 4, figsize=(15, 3.75 * (len(rows) + 1)))
for s in range(4):
    ax[0, s].imshow(np.rot90(ref[:, int(s * W / 4) + 3:int((s + 1) * W / 4) - 3], k=-1)); ax[0, s].set_title(f"gap ratio {cols[s]}", fontsize=12)
    for r, (name, xs) in enumerate(rows, 1):
        a, x = ax[r, s], xs[s]; f = f"results/sand_height_{x}/sand_04000.npy"
        if not os.path.exists(f): a.text(0.5, 0.5, f"xp{x}\npas fini", ha="center", transform=a.transAxes); continue
        d = (np.load(f) - np.load(f"results/sand_height_{x}/sand_00000.npy")) * 14 / 256
        im = a.imshow(d, origin="lower", cmap="RdBu_r", vmin=-0.15, vmax=0.15, extent=[0, 14, 0, 14])
        t = wind_time(x); a.set_title(f"xp{x} — vent {t:.0f} s" if t else f"xp{x}", fontsize=9)
for r, lab in enumerate(["Mesures\n(Poppema et al. 2022)"] + [n for n, _ in rows]): ax[r, 0].set_ylabel(lab, fontsize=11)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax[1:, :], shrink=0.6, label="variation de hauteur (m)")
fig.suptitle("Poppema en 256 (5,5 cm), même durée physique — rouge = dépôt, bleu = érosion, vent →", fontsize=13)
plt.savefig(out, dpi=75, bbox_inches="tight"); print("ok", out)
