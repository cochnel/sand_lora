"""Tests Poppema g_0_67 en 256 (pas 4000 = 2000 pas en 128) : mesures + runs donnés. Usage : SCRATCH OUT.png xp:titre ..."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
S, out, runs = sys.argv[1], sys.argv[2], [a.split(":", 1) for a in sys.argv[3:]]
ref = mpimg.imread(f"{S}/popp_Im0.png"); W = ref.shape[1]; s = 2   # colonne 3 = g_0_67
fig, ax = plt.subplots(1, len(runs) + 1, figsize=(4.2 * (len(runs) + 1), 4.6))
ax[0].imshow(np.rot90(ref[:, int(s * W / 4) + 3:int((s + 1) * W / 4) - 3], k=-1)); ax[0].set_title("mesures (Poppema et al. 2022)", fontsize=10)
for a, (x, t) in zip(ax[1:], runs):
    f = f"results/sand_height_{x}/sand_04000.npy"
    if not os.path.exists(f): a.set_title(f"xp{x} : pas encore fini"); continue
    n = np.load(f).shape[-1]; m = 14 / n
    d = (np.load(f) - np.load(f"results/sand_height_{x}/sand_00000.npy")) * m
    a.imshow(d, origin="lower", cmap="RdBu_r", vmin=-0.15, vmax=0.15, extent=[0, 14, 0, 14]); a.set_title(f"xp{x} : {t}", fontsize=9)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.suptitle("g_0_67 en 256, même durée physique (pas 4000) — rouge = dépôt, bleu = érosion, vent →", fontsize=12)
plt.tight_layout(); plt.savefig(out, dpi=75); print("ok", out)
