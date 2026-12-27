"""Figure 4 dispositions : mesure Poppema / avant (SF + LoRA mu=10) / SF visc x30 + LoRA sans mu. Variation de sable au dernier pas dispo.
Usage : fig_visc30.py SCRATCH OUT.png"""
import sys, os, numpy as np, matplotlib, matplotlib.image as mpimg; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = ["poppema_g_0_33_up", "poppema_g_0_5", "poppema_g_0_67", "poppema_g_0_75"]; lab = ["0,33", "0,5", "0,67", "0,75"]
rows = [("SF + LoRA sans μ + correction B\n(ré-opt. LoRA tous les 1000 pas)", [1503, 1504, 1505, 1502]), ("même chose, vent figé (sans ré-opt.)", [1498, 1499, 1500, 1501])]
ref = mpimg.imread(f"{sys.argv[1]}/popp_Im0.png"); W = ref.shape[1]
fig, ax = plt.subplots(3, 4, figsize=(16, 12))
for k in range(4):
    ax[0, k].imshow(np.rot90(ref[:, int(k * W / 4) + 3:int((k + 1) * W / 4) - 3], k=-1)); ax[0, k].set_title(f"mesure Poppema {lab[k]}")
    g = np.load(f"heightmaps/256/{G[k]}.npy")
    for r, (name, xs) in enumerate(rows):
        a = ax[r + 1, k]; d = f"results/sand_height_{xs[k]}"
        f = sorted(x for x in os.listdir(d) if x.startswith("sand_")) if os.path.isdir(d) else []
        if len(f) < 2: a.set_title(f"{name}\n(pas encore calculé)", fontsize=9); continue
        s = np.load(f"{d}/{f[-1]}") - np.load(f"{d}/sand_00000.npy"); s[g > 0] = np.nan
        a.imshow(s, origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5); a.set_title(f"{name}\nxp{xs[k]}, pas {int(f[-1][5:10])}", fontsize=9)
for a in ax.flat: a.set_xticks([]); a.set_yticks([])
fig.suptitle("Variation de hauteur de sable (rouge = dépôt, bleu = érosion), vent →")
plt.savefig(sys.argv[2], dpi=55, bbox_inches="tight"); print("ok")
