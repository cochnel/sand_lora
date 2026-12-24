# Réseau de vent « A » (thèse ch. 5) : CNN 2D, carte de hauteur -> vent 3D sur la grille sigma,
# couches verticales en canaux (3 x (nz+1)), entraîné SANS données sur l'énergie du vent,
# EN LIGNE sur le relief courant d'une seule simulation (pas de reliefs aléatoires).
#
# Coût : même gradient que l'optimiseur de la simulation (opti_vel_deformed) :
#   dL/dvel = dE_stokes/dvel + alpha * (u.grad u)    (advection injectée, pas dérivée d'une énergie)
# obtenu avec L = E_stokes(vel) + alpha * <adv.detach(), vel>, rétropropagé dans les poids du réseau.
# Résidu = norme de ce gradient total (0 à l'équilibre).
#
# Protocole (reliefs de la simulation sauvés tous les 100 pas, ex. xp 1321) :
#   optimiseur seul : relief 0 -> 6000 it. depuis le profil log ; puis à chaque relief n : 300 it. depuis
#                     le vent précédent (Adam neuf, comme la simulation) -> résidu cible r(n), temps t_opt(n)
#   réseau          : entraîné sur le relief 0 jusqu'à r(0), puis à chaque relief n ré-entraîné (Adam des
#                     poids GARDÉ d'un relief à l'autre) jusqu'à r(n), réseau seul -> temps t_net(n)
#
# usage (racine du dépôt), deux calculs en parallèle : tools/nn_wind_A.py opt 1321 <out>  et  tools/nn_wind_A.py net 1321 <out>
# Réglages = xp 1286 (128 cellules / 40 m, top 80, res_z 96, z_stretch 1.0217, mixing_prandtl, periodic_xy).
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from sigma_grid import SigmaGrid

P = dict(res_x=128, domain=40.0, res_z=96, top=80.0, stretch=1.0217, U=1.25, nu=0.5, lambda_p=10.0,
         alpha=1.0, lr_wind=0.005, mixing_z0=0.001, epsilon=0.1, n_init=6000, n_reopti=300,
         wind_bc="periodic_xy", volume_weight=True, prandtl=True, h0_mean=None)
M = P["domain"] / P["res_x"]                     # taille d'une cellule (m)
GROUND = None                                    # [configure] sol non érodable (cellules), ajouté au sable


def configure(xp):
    """Réglages du vent repris de results/sand_height_<xp>/params.json (grille, bords, sol fixe), au lieu de ceux
    des scènes de dunes (40 m, périodique). Même construction que make_grid de simulation_rans_opti.py."""
    global M, GROUND
    import json
    import numpy as np
    p = json.load(open(f"results/sand_height_{xp}/params.json"))
    res_z = p.get("res_z", 40)
    P.update(res_x=p["res_x"], domain=p["domain_size"], res_z=res_z,
             top=p["top"] if p.get("top") is not None else float(res_z), stretch=p.get("z_stretch", 1.0),
             U=p["inflow_speed"], nu=p["nu_wind"] * p.get("visc_scale", 1.0), lambda_p=p["lambda_p"],
             alpha=p.get("alpha_adv", 1.0), lr_wind=p["lr_wind"], mixing_z0=p.get("mixing_z0", 0.0),
             epsilon=p["epsilon"], wind_bc=p["wind_bc"], volume_weight=bool(p.get("volume_weight", False)),
             prandtl=bool(p.get("mixing_prandtl", False)))
    hm = np.load(f"heightmaps/{p['res_x']}/{p['heightmap']}.npy").astype(np.float32)
    P["h0_mean"] = float(hm.mean())                # comme la simulation : l_ref fixé par la carte initiale
    M = P["domain"] / P["res_x"]
    if p.get("ground"):
        GROUND = torch.tensor(np.load(f"heightmaps/{p['res_x']}/{p['ground']}.npy").astype(np.float32), device=DEV)
    for k in ("mixing_absolute", "mixing_wall", "inflow_profile_ckpt", "wind_angle"):
        if p.get(k):
            raise ValueError(f"configure({xp}) : option {k} non reprise dans les tests du réseau")
    return p
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIGMAS = (0, 1, 2, 4, 8, 16)                     # pyramide gaussienne de l'entrée (cellules), comme la thèse


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def make_grid(h):
    """Grille sigma identique à make_grid de la simulation (réglages de 1286 par défaut, sinon ceux de configure).
    h : sable (ny, nx) en cellules ; le sol fixe GROUND éventuel est ajouté."""
    hs = h if GROUND is None else h + GROUND
    g = SigmaGrid(hs, P["res_z"], P["top"], P["U"], P["wind_bc"], stretch=P["stretch"])
    if P["mixing_z0"] > 0:
        z0 = P["mixing_z0"] / M
        H = P["top"] - (float(h.mean()) if P["h0_mean"] is None else P["h0_mean"])
        g.set_mixing_length(z0, P["nu"] * math.log((H + z0) / z0) / (0.41 ** 2 * P["U"]) if P["prandtl"] else 0.5 * H)
    return g


def ground(g, vel):
    """Vent à epsilon au-dessus du sable (ce que lit le transport) : (3, ny, nx) u, v, w."""
    return g.ground_wind(vel, P["epsilon"] / M, with_w=True)[:, :g.ny, :g.nx]


def gpu_jobs():
    """Nombre de calculs GPU en cours (conditions de mesure des temps)."""
    import subprocess
    ps = ("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { $_.CommandLine -match "
          "'simulation_rans_opti|nn_wind_A|nn_battery|growth_instant|bubble_test' }).Count")
    try:
        return int(subprocess.run(["powershell", "-NoProfile", "-c", ps], capture_output=True, text=True,
                                  timeout=20).stdout.strip())
    except Exception:
        return -1


def git_commit():
    import subprocess
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "tools/nn_wind_A.py"], capture_output=True,
                               text=True).stdout.strip()
        return c + ("+modifié" if dirty else "")
    except Exception:
        return "?"


def optimize(g, vel0, iters, live=None, lr=None, avg_last=0):
    """Optimiseur de la simulation (Adam neuf, lr_wind) ; renvoie vent, résidu final, temps, courbe.
    live(curve) est appelé toutes les 50 itérations (écriture des courbes en direct).
    avg_last > 0 : renvoie la moyenne du vent sur les avg_last dernières itérations (vent de référence)."""
    sync(); t0 = time.time()
    vel = vel0.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([vel], lr=lr or P["lr_wind"])
    acc, nacc = None, 0
    curve = []                                                   # (itération, temps, résidu, énergie)
    for i in range(iters + 1):
        opt.zero_grad()
        e = g.energy(*g.fields(vel), P["nu"], P["lambda_p"], P["volume_weight"])
        e.backward()
        with torch.no_grad():
            vel.grad += P["alpha"] * g.advection_grad(vel.detach(), P["volume_weight"])
        curve.append((i, time.time() - t0, vel.grad.norm().item(), e.item()))
        if live and i % 50 == 0:
            live(curve)
        if avg_last and i > iters - avg_last:
            with torch.no_grad():
                acc = vel.detach().clone() if acc is None else acc + vel.detach()
                nacc += 1
        if i < iters:
            opt.step()
    sync()
    out = acc / nacc if avg_last and nacc else vel.detach()
    return out, curve[-1][2], time.time() - t0, curve


# ---------------------------------------------------------------------------
# Réseau A : CNN 2D simple (thèse : pyramide gaussienne en entrée, 5 couches 32/64/128/256/sortie)
# ---------------------------------------------------------------------------
def pyramid(h):
    """h (ny, nx) -> (1, len(SIGMAS), ny, nx) : hauteur lissée à plusieurs échelles, normalisée."""
    x = (h - h.mean())[None, None] / 5.0
    out = []
    for s in SIGMAS:
        if s == 0:
            out.append(x)
            continue
        r = int(3 * s)
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=h.device, dtype=h.dtype) / s) ** 2)
        k = k / k.sum()
        y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="circular"), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="circular"), k.view(1, 1, -1, 1))
        out.append(y)
    return torch.cat(out, 1)


class NetA(nn.Module):
    def __init__(self, nz, widths=(32, 64, 128, 256)):
        super().__init__()
        c, layers = len(SIGMAS), []
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, padding_mode="circular"), nn.GELU()]
            c = w
        layers += [nn.Conv2d(c, 3 * (nz + 1), 3, padding=1, padding_mode="circular")]
        self.body = nn.Sequential(*layers)
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)                          # départ = profil log (correction nulle)

    def forward(self, h, g):
        """Vent = profil log d'équilibre de la grille + correction du réseau (x U)."""
        d = self.body(pyramid(h))[0].view(3, g.nz + 1, g.ny, g.nx) * P["U"]
        corr = torch.zeros((3, g.nz + 1, g.ny + 1, g.nx + 1), device=d.device, dtype=d.dtype)
        corr[:, :, :g.ny, :g.nx] = d
        corr[:, :, g.ny, :g.nx] = d[:, :, 0, :]                  # faces périodiques (non utilisées)
        corr[:, :, :, g.nx] = corr[:, :, :, 0]
        return g.log_profile() + corr



def train_until(net, opt, h, g, target_fn, max_it, live=None):
    """Ré-entraîne le réseau (Adam opt gardé) sur le relief h, réseau seul. S'arrête quand le résidu passe
    sous la cible de l'optimiseur seul (target_fn() : None tant que l'optimiseur n'a pas fini ce relief),
    ou au plafond max_it. live(curve) toutes les 50 itérations."""
    sync(); t0 = time.time()
    curve, target = [], None
    for i in range(max_it + 1):
        vel = net(h, g)
        vel.retain_grad()
        e = g.energy(*g.fields(vel), P["nu"], P["lambda_p"], P["volume_weight"])
        adv = P["alpha"] * g.advection_grad(vel.detach(), P["volume_weight"])
        loss = e + (adv * vel).sum()                             # dL/dvel = gradient de l'optimiseur
        opt.zero_grad(); loss.backward()
        res = vel.grad.norm().item()
        curve.append((i, time.time() - t0, res, e.item()))
        if i % 50 == 0:
            target = target_fn() if target is None else target
            if live:
                live(curve)
        if (target is not None and res <= target) or i == max_it:
            break
        opt.step()
    sync()
    return vel.detach(), res, i, time.time() - t0, curve


def load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def plot(out):
    """Résidu de chaque itération, les deux méthodes, reliefs mis bout à bout (en haut : itérations ; en bas :
    temps). Les deux méthodes démarrent au même x pour chaque relief ; tirets = résidu cible du relief."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {k: load_json(os.path.join(out, f"{k}.json")) for k in ("opt", "net")}
    curves = {k: (d["curves"] if d else []) for k, d in data.items()}
    steps = (data["opt"] or data["net"] or {}).get("steps", [])
    targets = (data["opt"] or {}).get("targets", {})
    nrel = max(len(curves["opt"]), len(curves["net"]))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    styles = (("opt", "#1f77b4", "optimiseur seul (sans réseau)"),
              ("net", "#d62728", "réseau A seul, ré-entraîné (Adam gardé)"))
    for ax, col, xlabel in ((axes[0], 0, "itérations (reliefs mis bout à bout)"),
                            (axes[1], 1, "temps de calcul (s, reliefs mis bout à bout)")):
        start = 0.0
        for k in range(nrel):
            ends = [curves[key][k][-1][col] for key in ("opt", "net") if k < len(curves[key]) and curves[key][k]]
            width = max(ends + [1]) + (1 if col == 0 else 0)
            for key, color, label in styles:
                if k < len(curves[key]) and curves[key][k]:
                    c = curves[key][k]
                    ax.semilogy(start + np.array([p[col] for p in c]), [p[2] for p in c], color=color, lw=1,
                                label=label if k == 0 else None)
            n = steps[k] if k < len(steps) else k * 100
            if str(n) in targets:
                ax.hlines(targets[str(n)], start, start + width, colors="k", linestyles="--", lw=0.8,
                          label="résidu cible (fin de l'optimiseur seul)" if k == 0 else None)
            ax.axvline(start, color="0.75", lw=0.6)
            ax.annotate(f"pas {n}", (start, 1), xycoords=("data", "axes fraction"), fontsize=7, color="0.4", va="top")
            start += width
        ax.set_xlabel(xlabel); ax.set_ylabel("résidu (norme du gradient)")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Vent sur les reliefs successifs de la simulation (1321 = début de 1286, tous les 100 pas)\n"
                      "bleu : méthode actuelle ; rouge : réseau ; il s'arrête quand il passe sous la cible (tirets)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "residus.png"), dpi=110); plt.close(fig)


def compare(out, thresholds=(5.0, 2.0)):
    """Tableau final : par forme, temps de premier passage sous chaque cible fixe (les deux méthodes), et
    erreur relative du vent à epsilon (u, v, w) par rapport au vent de référence (mode ref), si disponible."""
    data = {k: load_json(os.path.join(out, f"{k}.json")) for k in ("opt", "net")}
    rows = []
    for k, n in enumerate((data["opt"] or {}).get("steps", [])):
        row = dict(step=n)
        for key in ("opt", "net"):
            d = data[key]
            if not d or k >= len(d["curves"]):
                continue
            c = d["curves"][k]
            for thr in thresholds:
                f = next((p for p in c if p[2] <= thr), None)
                row[f"{key}_t<{thr}"] = f[1] if f else None          # None = non atteint
                row[f"{key}_it<{thr}"] = f[0] if f else None
            ref = os.path.join(out, f"ground_ref_{n:05d}.npy")
            mine = os.path.join(out, f"ground_{key}_{n:05d}.npy")
            if os.path.exists(ref) and os.path.exists(mine):
                gr, gm = np.load(ref), np.load(mine)
                for ci, cn in enumerate("uvw"):
                    row[f"{key}_err_{cn}"] = float(np.linalg.norm(gm[ci] - gr[ci]) / max(np.linalg.norm(gr[ci]), 1e-12))
        rows.append(row)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for r in rows:
        print(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["opt", "net", "ref", "plot", "compare"],
                    help="opt : optimiseur seul (cibles) ; net : réseau seul, attend la cible de chaque forme ; "
                         "ref : vent de référence bien convergé (après opt) ; plot / compare : analyse")
    ap.add_argument("xp", type=int, help="xp dont on lit les reliefs sand_*.npy (tous les 100 pas)")
    ap.add_argument("out")
    ap.add_argument("--lr", type=float, default=1e-3, help="pas d'Adam des poids du réseau")
    ap.add_argument("--max_init", type=int, default=20000)
    ap.add_argument("--max_reopti", type=int, default=3000)
    ap.add_argument("--target_fixed", type=float, default=None,
                    help="cible de résidu fixe commune pour le réseau (sinon : résidu final de l'optimiseur seul)")
    ap.add_argument("--ref_iters", type=int, default=20000, help="[ref] itérations par forme")
    ap.add_argument("--ref_avg", type=int, default=1000, help="[ref] moyenne du vent sur les dernières itérations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=100, help="pas entre deux reliefs (= reopti_every)")
    ap.add_argument("--last", type=int, default=1000, help="dernier pas testé")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "plot":
        plot(a.out)
        return
    if a.mode == "compare":
        compare(a.out)
        return
    torch.manual_seed(a.seed)
    xp_params = json.load(open(f"results/sand_height_{a.xp}/params.json"))
    state = dict(steps=[], curves=[], rows=[], targets={}, P=P, args=vars(a), git=git_commit(),
                 gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
    path = os.path.join(a.out, f"{a.mode}.json")

    def save(cur=None):
        s = dict(state)
        if cur is not None:
            s["curves"] = state["curves"] + [cur]
        tmp = path + ".tmp"
        json.dump(s, open(tmp, "w")); os.replace(tmp, path)
        try:
            plot(a.out)
        except Exception as ex:
            print("plot :", ex, flush=True)

    if a.mode == "net":
        net = NetA(P["res_z"]).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        state["n_params"] = sum(p.numel() for p in net.parameters())
        state["arch"] = dict(name="A", input="pyramide gaussienne de h", sigmas=SIGMAS, widths=(32, 64, 128, 256))
    vel_b = None
    for n in range(0, a.last + 1, a.every):
        # relief 0 = carte de hauteur initiale (le transport ne commence qu'au pas 30, sand_00000 est identique)
        f = f"results/sand_height_{a.xp}/sand_{n:05d}.npy"
        if n == 0 and not os.path.exists(f):
            f = os.path.join("heightmaps", str(P["res_x"]), xp_params["heightmap"] + ".npy")
        while not os.path.exists(f):
            time.sleep(30)
        h = torch.tensor(np.load(f).astype(np.float32), device=DEV)
        g = make_grid(h)
        state["steps"].append(n)
        jobs = gpu_jobs()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if a.mode == "opt":
            vel_b, r, t, c = optimize(g, g.log_profile() if vel_b is None else vel_b,
                                      P["n_init"] if n == 0 else P["n_reopti"], live=save)
            state["targets"][str(n)] = r
            row = dict(step=n, res=r, t=t, it=len(c) - 1)
            vel = vel_b
        elif a.mode == "ref":
            # référence : part du vent final de l'optimiseur seul sur cette forme, beaucoup d'itérations,
            # moyenne sur les dernières (l'oscillation d'Adam à pas fixe est ainsi lissée)
            fo = os.path.join(a.out, f"vel_opt_{n:05d}.pt")
            while not os.path.exists(fo):
                time.sleep(30)
            vel, r, t, c = optimize(g, torch.load(fo).to(DEV), a.ref_iters, live=save, avg_last=a.ref_avg)
            row = dict(step=n, res=r, t=t, it=len(c) - 1)
        else:
            if a.target_fixed is not None:
                tgt = a.target_fixed
            else:
                # cible = résidu final de l'optimiseur seul ; le réseau ne commence une forme que quand elle est
                # connue (pas d'entraînement « en attendant » : biais de sur-entraînement en faveur du réseau)
                while True:
                    d = load_json(os.path.join(a.out, "opt.json"))
                    if d and str(n) in d["targets"]:
                        tgt = d["targets"][str(n)]
                        break
                    time.sleep(20)
            sync(); t_inf = time.time()
            with torch.no_grad():
                net(h, g)
            sync(); t_inf = time.time() - t_inf
            print(f"[net] pas {n}: cible {tgt:.3e}, entraînement", flush=True)
            vel, r, it, t, c = train_until(net, opt, h, g, lambda: tgt, a.max_init if n == 0 else a.max_reopti,
                                           live=save)
            row = dict(step=n, res=r, t=t, it=it, target=tgt, t_inference=t_inf)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=n),
                       os.path.join(a.out, f"net_{n:05d}.pt"))
        row.update(gpu_jobs_start=jobs, gpu_jobs_end=gpu_jobs(),
                   peak_mem_MB=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else 0)
        state["curves"].append(c); state["rows"].append(row)
        torch.save(vel.cpu(), os.path.join(a.out, f"vel_{a.mode}_{n:05d}.pt"))
        np.save(os.path.join(a.out, f"ground_{a.mode}_{n:05d}.npy"), ground(g, vel).cpu().numpy())
        print(f"[{a.mode}] pas {n:5d} | résidu {r:.3e} | {row['it']:6d} it. | {t:7.1f} s | "
              f"GPU {jobs} calcul(s), {row['peak_mem_MB']:.0f} Mo", flush=True)
        save()


if __name__ == "__main__":
    main()
