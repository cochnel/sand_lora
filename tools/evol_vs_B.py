"""Évolution du sable d'un run vs carte B (flux_stats SF) et mesure Poppema. Usage : evol_vs_B.py XP SFXP GROUND OUT.png SCRATCH"""
import sys, os, numpy as np, torch, matplotlib, matplotlib.image as mpimg; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); import transport_paper as tp
xp, sf, G, out, scr = sys.argv[1:6]
g = np.load(f"heightmaps/256/{G}.npy")
q = torch.load(f"results/sand_height_{sf}/flux_stats.pt")["q"][..., -256:, -256:].float()
fx, fy = tp._to_faces(q); B = (-((fx[:, 1:] - fx[:, :-1]) + (fy[1:] - fy[:-1]))).numpy(); B[g > 0] = np.nan
d0 = f"results/sand_height_{xp}"; fs = sorted(f for f in os.listdir(d0) if f.startswith("sand_"))[1:]
fs = fs[-4:]
ref = mpimg.imread(f"{scr}/popp_Im0.png"); W = ref.shape[1]
k = {"poppema_g_0_33_up": 0, "poppema_g_0_5": 1, "poppema_g_0_67": 2, "poppema_g_0_75": 3}[G]
fig, ax = plt.subplots(1, 2 + len(fs), figsize=(5 * (2 + len(fs)), 5))
ax[0].imshow(np.rot90(ref[:, int(k * W / 4) + 3:int((k + 1) * W / 4) - 3], k=-1)); ax[0].set_title("mesure Poppema")
v = np.nanpercentile(np.abs(B), 98); ax[1].imshow(B, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v); ax[1].set_title("B (cible au pas 0)")
s0 = np.load(f"{d0}/sand_00000.npy")
for a, f in zip(ax[2:], fs):
    d = np.load(f"{d0}/{f}") - s0; d[g > 0] = np.nan; m = ~np.isnan(d) & ~np.isnan(B)
    r = np.corrcoef(d[m], B[m])[0, 1]; vv = np.nanpercentile(np.abs(d), 98)
    a.imshow(d, origin="lower", cmap="RdBu_r", vmin=-vv, vmax=vv); a.set_title(f"xp{xp} pas {int(f[5:10])}, corr B = {r:.2f}"); print(xp, f, round(r, 2))
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.savefig(out, dpi=50, bbox_inches="tight")
