# Diagnostic du plafond du réseau A : même réseau de départ, même forme, 3 pas d'Adam.
# Si un pas plus petit descend nettement sous le plafond -> le plafond vient du pas (oscillation) ;
# si le plafond reste le même -> il vient du réseau (capacité / champ de vue).
# usage (racine du dépôt) : tools/nn_wind_A_lr.py <xp reliefs> <pas de la forme> <net.pt de départ> <dossier>
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import nn_wind_A as A

xp, step, ckpt, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
LRS, ITERS = (1e-3, 3e-4, 1e-4), 2000
os.makedirs(out, exist_ok=True)
h = torch.tensor(np.load(f"results/sand_height_{xp}/sand_{step:05d}.npy").astype(np.float32), device=A.DEV)
g = A.make_grid(h)
res = {}
for lr in LRS:
    ck = torch.load(ckpt, map_location=A.DEV)
    net = A.NetA(A.P["res_z"]).to(A.DEV); net.load_state_dict(ck["net"])
    opt = torch.optim.Adam(net.parameters(), lr=lr); opt.load_state_dict(ck["opt"])
    for grp in opt.param_groups:
        grp["lr"] = lr                                           # état d'Adam gardé, seul le pas change
    _, r, it, t, c = A.train_until(net, opt, h, g, lambda: None, ITERS)
    last = [p[2] for p in c[-200:]]
    res[str(lr)] = dict(curve=c, min=min(p[2] for p in c), mean_last200=float(np.mean(last)), t=t)
    print(f"lr {lr:.0e} : min {res[str(lr)]['min']:.2f}  moyenne 200 dernières {res[str(lr)]['mean_last200']:.2f}  ({t:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(out, "lr_test.json"), "w"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5))
for lr, d in res.items():
    ax.semilogy([p[0] for p in d["curve"]], [p[2] for p in d["curve"]], lw=0.8, label=f"pas Adam {float(lr):.0e}")
opt_ref = json.load(open(os.path.join(os.path.dirname(ckpt), "opt.json")))
k = opt_ref["steps"].index(step)
ax.axhline(min(p[2] for p in opt_ref["curves"][k]), color="k", ls=":", label="minimum de la méthode sans réseau (même forme)")
ax.axhline(12.15, color="0.5", ls="--", label="plafond du réseau au pas 1e-3 (test en ligne)")
ax.set_xlabel("itérations d'entraînement du réseau"); ax.set_ylabel("résidu (norme du gradient)")
ax.set_title(f"Réseau A, forme du pas {step} : le plafond vient-il du pas d'Adam ?")
ax.legend(); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(out, "lr_test.png"), dpi=110)
