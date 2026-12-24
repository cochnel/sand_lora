"""Tourbillon devant le bloc central en 256 : coupe verticale au milieu du bloc, flèches par cellule, rouge = vent à rebours.
Usage : front_vortex256.py XP_GRILLE XP_COUPLE DOSSIER_SF SORTIE.png"""
import sys, torch, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "tools")
import nn_battery as NB, nn_wind_A as A
xi, xn, D, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
A.configure(xi); NB.XP, NB.SHAPE_DIR = xi, f"results/sand_height_{xi}"
n = A.P["res_x"]; M = 14 / n
gr = A.GROUND.cpu().numpy() > 0; ys, xs = np.where(gr)
yb = int(np.median(ys)); x0 = xs[ys == yb].min()
def load_h(x):
    ck = torch.load(f"results/sand_height_{x}/checkpoint.pt", map_location=A.DEV, weights_only=False)
    h = ck["sand"].float().to(A.DEV); h = h[..., 1:-1, 1:-1] if h.shape[-1] != n else h
    return ck, h
ck0, h0 = load_h(xi); ckn, hn = load_h(xn)
cases = [("Stable Fluids recalé (cible de copie), pas 0", torch.load(f"{D}/vel_opt_00000.pt").to(A.DEV), A.make_grid(h0), h0),
         ("U-Net + LoRA, pas 2000", ckn["vel"].to(A.DEV), A.make_grid(hn), hn)]
X0, X1 = x0 - 30, x0 + 6
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, (name, v, g, h) in zip(ax, cases):
    u, _, w, Zc = [t.detach().cpu().numpy() for t in g.centered(v)]
    surf = (h + A.GROUND).cpu().numpy()[yb]
    rev = 0; tot = 0
    for x in range(X0, X1):
        z = Zc[:, yb, x]; k = z < surf[x] + 30
        col = np.where(u[k, yb, x] < 0, "red", "k")
        a.quiver(np.full(k.sum(), x * M), z[k] * M, u[k, yb, x], w[k, yb, x], color=col, scale=12, width=0.003)
        if x < x0: rev += (u[k, yb, x] < 0).sum(); tot += k.sum()
    a.fill_between(np.arange(X0, X1) * M, 0, surf[X0:X1] * M, color="#8c6d46")
    a.set_xlim(X0 * M, X1 * M); a.set_ylim(surf[X0] * M - 0.05, (surf[X0] + 30) * M); a.set_aspect("equal")
    a.set_title(f"{name}\nvent à rebours devant le bloc : {100 * rev / max(tot, 1):.1f} % des cellules", fontsize=10)
    a.set_xlabel("x (m)"); a.set_ylabel("z (m)")
fig.suptitle(f"Tourbillon devant le bloc central (256, 5,5 cm) — flèches rouges = vent à rebours, vent →", fontsize=12)
plt.tight_layout(); plt.savefig(out, dpi=90); print("ok", out)
