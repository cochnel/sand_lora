"""Visualisation des tourbillons autour des blocs Poppema : coupe verticale (lignes de courant u, w) au milieu d'un bloc,
zoomée devant et derrière, et vue de dessus du vent au sol (u, v à epsilon). Usage : vortex_viz.py SOL_INDEX SORTIE.png"""
import sys, glob, torch, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "tools")
import nn_battery as NB, nn_wind_A as A
s = int(sys.argv[1]); out = sys.argv[2]; M = 14 / 128
G = ["g_0_33", "g_0_5", "g_0_67", "g_0_75"]; gn = G[s]
A.configure(1340 + s); NB.XP, NB.SHAPE_DIR = 1340 + s, f"results/sand_height_{1340 + s}"
gr = A.GROUND.cpu().numpy() > 0; ys, xs = np.where(gr)
h0 = NB.load_shape(0); g0 = A.make_grid(h0); D = f"results/nn_poppema4/poppema_{gn}"
def net_out(sub):
    net = NB.build("U", "normals"); NB.apply_lora(net, 16)
    net.load_state_dict(torch.load(glob.glob(f"{D}/{sub}/online_fit_*/net_00000.pt")[0])["net"])
    with torch.no_grad(): return net(NB.raw_input(h0, "normals"), g0)
def final(x):
    ck = torch.load(f"results/sand_height_{x}/checkpoint.pt", map_location=A.DEV, weights_only=False)
    h = ck["sand"].float().to(A.DEV); h = h[..., 1:-1, 1:-1] if h.shape[-1] != 128 else h
    return ck["vel"].to(A.DEV), A.make_grid(h), h
cases = [("Stable Fluids (cible de copie), pas 0", torch.load(f"{D}/sf/vel_opt_00000.pt").to(A.DEV), g0, h0),
         ("U-Net copié Stable Fluids, pas 0", net_out("sf_U6000"), g0, h0),
         ("U-Net copié Stable Fluids, pas 2000", *final(1368 + s)),
         ("énergie seule, pas 2000", *final(1329 if s == 0 else 1352 + s))]
# bloc du milieu (y) et fenêtre de zoom
lab = np.unique(ys); rows = sorted(set(ys)); yb = int(np.median(ys))
x0, x1 = xs.min(), xs.max(); X0, X1 = max(0, x0 - 25), min(127, x1 + 35)
fig, ax = plt.subplots(len(cases), 2, figsize=(15, 3.6 * len(cases)), gridspec_kw=dict(width_ratios=[1.6, 1]))
for r, (name, v, g, h) in enumerate(cases):
    u, vv, w, Zc = g.centered(v)
    u, vv, w, Zc = [t.detach().cpu().numpy() for t in (u, vv, w, Zc)]
    surf = (h + A.GROUND).cpu().numpy()
    # coupe verticale au milieu du bloc central
    zg = np.linspace(0, 32, 160); xg = np.arange(X0, X1 + 1)
    U = np.full((zg.size, xg.size), np.nan); Wz = U.copy()
    for j, x in enumerate(xg):
        z = Zc[:, yb, x]; U[:, j] = np.interp(zg, z, u[:, yb, x], left=np.nan); Wz[:, j] = np.interp(zg, z, w[:, yb, x], left=np.nan)
        U[zg < surf[yb, x], j] = np.nan; Wz[zg < surf[yb, x], j] = np.nan
    a = ax[r, 0]; sp = np.hypot(U, Wz)
    a.imshow(sp, origin="lower", extent=[X0 * M, X1 * M, 0, 32 * M], aspect="auto", cmap="viridis", vmin=0, vmax=1.3)
    a.streamplot(xg * M, zg * M, np.nan_to_num(U), np.nan_to_num(Wz), color="w", density=2.2, linewidth=0.7, arrowsize=0.8)
    a.fill_between(xg * M, 0, surf[yb, xg] * M, color="#8c6d46")
    a.set_xlim(X0 * M, X1 * M); a.set_ylim(0, 32 * M); a.set_ylabel("z (m)")
    a.set_title(f"{gn} — {name} : coupe verticale au milieu d'un bloc (vent →)", fontsize=10)
    # vue de dessus, vent au sol
    gw = A.ground(g, v)[:2].cpu().numpy(); Y0, Y1 = max(0, ys.min() - 15), min(127, ys.max() + 15)
    ug, vg = gw[0][Y0:Y1, X0:X1], gw[1][Y0:Y1, X0:X1]; m = gr[Y0:Y1, X0:X1]
    a = ax[r, 1]; a.imshow(np.where(m, np.nan, np.hypot(ug, vg)), origin="lower", extent=[X0 * M, X1 * M, Y0 * M, Y1 * M], cmap="viridis", vmin=0, vmax=0.9)
    a.streamplot(np.arange(X0, X1) * M, np.arange(Y0, Y1) * M, np.where(m, 0, ug), np.where(m, 0, vg), color="w", density=1.6, linewidth=0.7, arrowsize=0.8)
    a.imshow(np.where(m, 1, np.nan), origin="lower", extent=[X0 * M, X1 * M, Y0 * M, Y1 * M], cmap="Purples", vmin=0, vmax=1.2)
    a.set_title("vue de dessus : vent au sol (u, v à ε)", fontsize=10)
fig.suptitle(f"Tourbillons autour des blocs ({gn}) : couleur = vitesse, lignes blanches = lignes de courant", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=80)
