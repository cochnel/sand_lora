"""Carte A = dépôt -div q(<w>) (flux du vent moyen) vs carte B = -div <q(w)> (moyenne des flux instantanés), q = |w|^2 w,
à partir de results/sand_height_<xp>/flux_stats.pt (simulation_stable_fluids.py --flux_stats). Usage : flux_ab.py XP GROUND OUT.png [SCRATCH]"""
import sys, numpy as np, torch, matplotlib, matplotlib.image as mpimg
matplotlib.use("Agg"); import matplotlib.pyplot as plt
xp, gname, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = torch.load(f"results/sand_height_{xp}/flux_stats.pt", map_location="cpu")
w, q = d["w"].numpy(), d["q"].numpy()
g = np.load(f"heightmaps/256/{gname}.npy"); n = g.shape[0]
def crop(a): return a[..., -n:, -n:] if a.shape[-1] > n else a
w, q = crop(w), crop(q)
qa = (w ** 2).sum(0)[None] * w
def dep(f): return -(np.gradient(f[0], axis=1) + np.gradient(f[1], axis=0))
A, B = dep(qa), dep(q)
for X in (A, B): X[g > 0] = np.nan
v = np.nanpercentile(np.abs(B), 98)
k = 2 + (len(sys.argv) > 4)
fig, ax = plt.subplots(1, k, figsize=(5 * k, 4.8)); i = 0
if len(sys.argv) > 4:
    ref = mpimg.imread(f"{sys.argv[4]}/popp_Im0.png"); W = ref.shape[1]
    s = {"poppema_g_0_33_up": 0, "poppema_g_0_5": 1, "poppema_g_0_67": 2, "poppema_g_0_75": 3}[gname]
    ax[0].imshow(np.rot90(ref[:, int(s * W / 4) + 3:int((s + 1) * W / 4) - 3], k=-1)); ax[0].set_title("mesures (Poppema et al. 2022)", fontsize=10); i = 1
ax[i].imshow(A, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v); ax[i].set_title("A : flux du vent MOYEN (ce qu'on fait)", fontsize=10)
ax[i + 1].imshow(B, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v); ax[i + 1].set_title("B : moyenne des flux INSTANTANÉS", fontsize=10)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"{gname}, Stable Fluids xp{xp}, {d['K']} pas — dépôt instantané -div(q), rouge = dépôt, bleu = érosion, vent →")
plt.savefig(out, dpi=70, bbox_inches="tight"); print("ok", out)
