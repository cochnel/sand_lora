"""Écart SIGNÉ du vent au sol (u à epsilon) contre la référence convergée, méthode actuelle (300 it. par forme depuis
le vent précédent) et réseau LoRA 30 it. (poids sauvés à chaque forme), sur les formes 11000..20000 de 1301.
Question : lequel des deux vents sous-estime le vent au sol, donc la vitesse des dunes (1323 avance 24 % moins vite
que 1301). Sortie : results/nn_couple/biais_sol.json + biais_sol.png."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_battery as NB, nn_wind_A as A
NB.XP = 1301
REF, NET = "results/nn_transverse", "results/nn_transverse/online_fit_A2_normals_lr1e-04_lora16_lr2_1e-03_it30"
OUT = "results/nn_couple"; os.makedirs(OUT, exist_ok=True)
net = NB.build("A2", "normals"); NB.apply_lora(net, 16)
vel_opt = torch.load(f"{REF}/sans_reseau_init/vel_opt_10000.pt").to(NB.DEV)
rows = []
for n in range(11000, 20001, 1000):
    h = NB.load_shape(n); g = A.make_grid(h)
    ref = A.ground(g, torch.load(f"{REF}/vel_ref_{n:05d}.pt").to(NB.DEV))[0, :, :g.nx]
    vel_opt, res, t, _ = A.optimize(g, vel_opt, 300)
    net.load_state_dict(torch.load(f"{NET}/net_{n:05d}.pt")["net"])
    with torch.no_grad():
        v_net = net(NB.raw_input(h, "normals"), g)
    dhdx = (torch.roll(h, -1, 1) - torch.roll(h, 1, 1)) / 2           # pente en x (périodique)
    stoss = dhdx > 0.02                                             # dos de la dune (face au vent)
    row = dict(step=n, res_opt=res, t_opt=t)
    for name, v in (("sans_reseau", vel_opt), ("reseau", v_net)):
        u = A.ground(g, v)[0, :, :g.nx]
        row[name] = dict(
            biais_moyen=float(100 * (u - ref).mean() / ref.mean()),                         # %
            biais_dos=float(100 * (u - ref)[stoss].mean() / ref[stoss].mean()),            # %
            biais_u3=float(100 * ((u.clamp(min=0) ** 3).mean() / (ref.clamp(min=0) ** 3).mean() - 1)))  # flux ~ u^3
    rows.append(row)
    print(n, {k: {kk: round(vv, 2) for kk, vv in row[k].items()} for k in ("sans_reseau", "reseau")}, flush=True)
    json.dump(rows, open(f"{OUT}/biais_sol.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, key, tt in zip(axes, ("biais_moyen", "biais_dos", "biais_u3"),
                       ("vent au sol, moyenne", "vent au sol, dos des dunes", "u³ moyen (≈ flux de sable)")):
    for name, col, lab in (("sans_reseau", "#555555", "méthode actuelle (300 it.)"), ("reseau", "#0033ff", "réseau LoRA (30 it.)")):
        ax.plot([r["step"] for r in rows], [r[name][key] for r in rows], "-o", color=col, ms=4, label=lab)
    ax.axhline(0, color="k", lw=0.8); ax.set_title(tt + "\nécart à la référence convergée (%)", fontsize=10)
    ax.set_xlabel("forme (pas de 1301)"); ax.grid(alpha=0.3)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Qui sous-estime le vent au sol ? (> 0 : trop de vent, dunes trop rapides ; < 0 : pas assez)", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/biais_sol.png", dpi=110)
