# usage : python tools/export_streamlines.py <xp> [--steps all|8000,...] [--ny 24] [--heights 1.5,4,10]
# Lignes de courant du vent 3D (grille sigma) pour Blender (tools/blender_wind.py).
# Entrées : results/sand_height_<xp>/wind3d_<pas>.pt (option --save_wind_every / --save_wind_steps)
#           ou, à défaut, checkpoint.pt (dernier vent seulement).
# Sortie  : results/sand_height_<xp>/wind_lines_<pas>.npz
#           pts (N, 4) = colonne x, ligne y, z (cellules, mêmes unités que sand_*.npy), vitesse |u|
#           start (L,) = indice du 1er point de chaque ligne ; seed_z (L,) hauteur de départ au-dessus du sol
import argparse, glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigma_grid import SigmaGrid

ap = argparse.ArgumentParser()
ap.add_argument("xp", type=int)
ap.add_argument("--steps", default="all", help="all (tous les wind3d_*.pt) ou liste de pas")
ap.add_argument("--ny", type=int, default=24, help="nombre de lignes sur la largeur")
ap.add_argument("--heights", default="1.5,4,10", help="hauteurs de départ au-dessus du sol (cellules)")
ap.add_argument("--x0", type=float, default=2.0, help="colonne de départ (amont)")
ap.add_argument("--ds", type=float, default=0.5, help="pas d'intégration (cellules)")
ap.add_argument("--max_pts", type=int, default=3000)
a = ap.parse_args()

d = f"results/sand_height_{a.xp}"
P = json.load(open(f"{d}/params.json"))


def load_states():
    files = sorted(glob.glob(f"{d}/wind3d_*.pt"))
    if files:
        for f in files:
            s = int(os.path.basename(f)[7:12])
            if a.steps == "all" or str(s) in a.steps.split(","):
                yield s, torch.load(f, map_location="cpu", weights_only=False)
        return
    k = torch.load(f"{d}/checkpoint.pt", map_location="cpu", weights_only=False)
    g = np.zeros(k["sand"].shape, np.float32)
    if P.get("ground"):
        g = np.load(f"heightmaps/{P['res_x']}/{P['ground']}.npy").astype(np.float32)
    print(f"pas de wind3d_*.pt : checkpoint.pt (pas {k['step']})")
    yield k["step"], {"vel": k["vel"], "surface": torch.as_tensor(g) + k["sand"].float(),
                      "top": P["top"] if P.get("top") is not None else float(P["res_z"]),
                      "res_z": P["res_z"], "stretch": P.get("z_stretch", 1.0),
                      "wind_bc": P["wind_bc"], "inflow_speed": P["inflow_speed"]}


def centres(st):
    """vitesses et hauteurs aux centres des cellules : U (3, nz, ny, nx), Zc (nz, ny, nx)."""
    surf = st["surface"].double()
    g = SigmaGrid(surf, st["res_z"], st["top"], st["inflow_speed"], st["wind_bc"], stretch=st["stretch"])
    u, v, w = g.unpack(st["vel"].double())[:3]
    nz, ny, nx = g.nz, g.ny, g.nx
    uc = 0.5 * (u[:nz, :ny, :nx] + u[:nz, :ny, 1:nx + 1])
    vc = 0.5 * (v[:nz, :ny, :nx] + v[:nz, 1:ny + 1, :nx])
    wc = 0.5 * (w[:nz, :ny, :nx] + w[1:nz + 1, :ny, :nx])
    return np.stack([uc.numpy(), vc.numpy(), wc.numpy()]), g.Zc.numpy(), surf.numpy()


def sample(U, Zc, p):
    """vitesse (3, N) aux points p (3, N) = (x, y, z) ; nan hors domaine."""
    nz, ny, nx = Zc.shape
    x, y, z = p
    ok = (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
    xc, yc = np.clip(x, 0, nx - 1.001), np.clip(y, 0, ny - 1.001)
    i0, j0 = xc.astype(int), yc.astype(int); fx, fy = xc - i0, yc - j0
    wts = [((1 - fx) * (1 - fy), j0, i0), (fx * (1 - fy), j0, i0 + 1), ((1 - fx) * fy, j0 + 1, i0), (fx * fy, j0 + 1, i0 + 1)]
    col = sum(wt * Zc[:, jj, ii] for wt, jj, ii in wts)                      # (nz, N) hauteurs de la colonne
    k = np.clip((col < z[None]).sum(0) - 1, 0, nz - 2)
    n = np.arange(len(z))
    fk = np.clip((z - col[k, n]) / (col[k + 1, n] - col[k, n]), 0, 1)
    ok &= z >= col[0] - 0.5
    out = np.zeros((3, len(z)))
    for wt, jj, ii in wts:
        out += wt * ((1 - fk) * U[:, k, jj, ii] + fk * U[:, k + 1, jj, ii])
    out[:, ~ok] = np.nan
    return out


for step, st in load_states():
    U, Zc, surf = centres(st)
    nz, ny, nx = Zc.shape
    hs = [float(h) for h in a.heights.split(",")]
    ys = np.linspace(2, ny - 3, a.ny)
    seeds = [(a.x0, y, h) for h in hs for y in ys]
    p = np.array([[s[0] for s in seeds], [s[1] for s in seeds],
                  [surf[int(round(s[1])), int(a.x0)] + s[2] for s in seeds]], float)
    alive = np.ones(p.shape[1], bool)
    lines = [[] for _ in seeds]
    for it in range(a.max_pts):
        v1 = sample(U, Zc, p)
        sp = np.linalg.norm(v1, axis=0)
        alive &= np.isfinite(sp) & (sp > 1e-6)
        if not alive.any():
            break
        for n in np.where(alive)[0]:
            lines[n].append((p[0, n], p[1, n], p[2, n], sp[n]))
        dt = a.ds / np.where(alive, sp, 1.0)
        pm = p + 0.5 * dt * np.nan_to_num(v1)                                 # RK2 (point milieu)
        v2 = sample(U, Zc, pm)
        alive &= np.isfinite(v2).all(0)
        p = np.where(alive, p + dt * np.nan_to_num(v2), p)
    pts, start = [], []
    for L in lines:
        if len(L) > 2:
            start.append(sum(len(q) for q in pts)); pts.append(np.array(L, np.float32))
    pts = np.concatenate(pts)
    out = f"{d}/wind_lines_{step:05d}.npz"
    np.savez(out, pts=pts, start=np.array(start), shape=np.array([ny, nx]), step=step,
             cell_m=P["domain_size"] / P["res_x"])
    print(f"pas {step} : {len(start)} lignes, {len(pts)} points -> {out}  "
          f"(|u| {pts[:, 3].min():.3f}..{pts[:, 3].max():.3f})")
