"""Test de copie (phase 1) sur la forme 0 d'une scène Poppema : le réseau apprend un vent cible (perte = écart
quadratique, comme online_fit). Mesures aux paliers : écart au sol à la cible, petites échelles près des bords x
(bandes), erreur 3D relative. Usage : copy_test.py ARCH ITERS XP_INIT CIBLE.pt SORTIE"""
import sys, time, torch, numpy as np, json, os
from scipy import ndimage
sys.path.insert(0, "tools")
import nn_battery as NB, nn_wind_A as A
arch, iters, xp, tgt_f, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
os.makedirs(out, exist_ok=True)
A.configure(xp); NB.XP, NB.SHAPE_DIR = xp, f"results/sand_height_{xp}"
h = NB.load_shape(0); g = A.make_grid(h); gr = A.GROUND.cpu().numpy() > 0
tgt = torch.load(tgt_f).to(A.DEV)
u_t = A.ground(g, tgt)[0].cpu().numpy()
X = np.arange(g.nx); edge = (X < 25) | (X > 90)
hp = lambda a: a - ndimage.gaussian_filter(a, 3, mode="nearest")
torch.manual_seed(0)
net = NB.build(arch, "normals"); opt = torch.optim.Adam(net.parameters(), lr=1e-4)
x = NB.raw_input(h, "normals"); T = tgt[:, :, :g.ny, :g.nx]
print(arch, "poids", sum(p.numel() for p in net.parameters()), flush=True)
rows = []; t0 = time.time()
for i in range(iters + 1):
    v = net(x, g); loss = ((v[:, :, :g.ny, :g.nx] - T) ** 2).mean()
    if i in (2000, 6000, 12000, 20000, iters):
        with torch.no_grad():
            u = A.ground(g, v)[0].cpu().numpy(); e = hp(u); e[gr] = np.nan; d = u - u_t; d[gr] = np.nan
            r3 = float(((v[:, :, :g.ny, :g.nx] - T).norm() / T.norm()) * 100)
        rows.append(dict(it=i, t=time.time() - t0, bandes=float(np.nanstd(e[:, edge])), ecart_sol=float(np.nanstd(d)), err3d=r3))
        print(f"{arch} it {i:6d} | {rows[-1]['t']:5.0f} s | erreur 3D {r3:5.2f} % | écart au sol {rows[-1]['ecart_sol']:.4f} | bandes {rows[-1]['bandes']:.4f}", flush=True)
        torch.save(dict(net=net.state_dict()), f"{out}/net_{arch}_{i}.pt")
    if i < iters:
        opt.zero_grad(); loss.backward(); opt.step()
json.dump(rows, open(f"{out}/copy_{arch}.json", "w"), indent=1)
