"""Figure Poppema : mesures / U-Net copié Stable Fluids + LoRA en 128 (xp1368–1371) / même méthode en 256 (xp1399–1402)."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.colors import TwoSlopeNorm
S = sys.argv[1]
ref = mpimg.imread(f"{S}/popp_Im0.png"); W = ref.shape[1]
G128 = ["poppema_g_0_33", "poppema_g_0_5", "poppema_g_0_67", "poppema_g_0_75"]
G256 = ["poppema_g_0_33_up", "poppema_g_0_5", "poppema_g_0_67", "poppema_g_0_75"]; gaps = ["0.33", "0.5", "0.67", "0.75"]
rows = [("Measurements\n(Poppema et al. 2022)", None, None, None),
        ("U-Net fitted to SF\n128 (10.9 cm)", lambda s: 1368 + s, 128, G128),
        ("U-Net fitted to SF\n256 (5.5 cm)", lambda s: 1399 + s, 256, G256)]
fig, ax = plt.subplots(3, 4, figsize=(13.5, 10.2), gridspec_kw=dict(wspace=0.04, hspace=0.06))
norm = TwoSlopeNorm(vmin=-0.15, vcenter=0, vmax=0.15); cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#6a3d9a")
for r, (name, fx, res, G) in enumerate(rows):
    for s in range(4):
        a = ax[r, s]; a.set_xticks([]); a.set_yticks([])
        if fx is None:
            a.imshow(np.rot90(ref[:, int(s * W / 4) + 3:int((s + 1) * W / 4) - 3], k=-1))
        else:
            x = fx(s); M = 14 / res; f2 = f"results/sand_height_{x}/sand_02000.npy"
            if not os.path.exists(f2):
                a.axis("off"); a.text(0.5, 0.5, "not available", ha="center", transform=a.transAxes); continue
            g = np.load(f"heightmaps/{res}/{G[s]}.npy")
            d = (np.load(f2) - np.load(f"results/sand_height_{x}/sand_00000.npy")) * M
            a.imshow(np.ma.masked_where(g > 0, d), origin="lower", cmap=cm, norm=norm, extent=[0, 14, 0, 14])
        if r == 0: a.set_title(f"gap ratio {gaps[s]}", fontsize=13)
        if s == 0: a.set_ylabel(name, fontsize=11.5, color="#1a9850" if fx else "black", fontweight="bold" if fx else "normal")
cax = fig.add_axes([0.92, 0.12, 0.015, 0.5]); fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax).set_label("sand height change (m), step 0 → 2000")
fig.suptitle("Poppema: measurements vs U-Net (fitted to Stable Fluids + LoRA) at two resolutions\nred = deposition, blue = erosion, blocks in purple", fontsize=13, y=0.97)
plt.savefig("results/nn_poppema256/figure_poppema_128_vs_256.png", dpi=110, bbox_inches="tight"); print("ok")
