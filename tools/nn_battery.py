# Batterie de tests du réseau de vent (validée le 2026-12-18) : architecture A ou C, entrée hauteur ou normales,
# pas d'Adam. Même coût que tools/nn_wind_A.py (énergie de la simulation, advection injectée en gradient,
# thèse p. 81 Eq. 5.9), même grille sigma (réglages de 1286), sans données.
#
# Protocole d'une variante (un test à la fois, seul sur le GPU) : réseau neuf, forme 0 pendant 3000 itérations,
# puis forme 100 pendant 2000 itérations (Adam gardé). Nombre fixe d'itérations ; tout est enregistré :
# résidu, énergie, temps à chaque itération ; vent à epsilon ; poids ; mémoire GPU ; nombre de calculs GPU ;
# temps d'inférence ; configuration complète. L'analyse (premier passage sous des cibles fixes, erreur à
# epsilon contre la référence) se fait ensuite avec le mode summary.
#
# usage (racine du dépôt) :
#   tools/nn_battery.py ref     <dossier>                         référence convergée, formes 0 et 100
#   tools/nn_battery.py variant <dossier> --arch C --input normals --lr 1e-4
#   tools/nn_battery.py summary <dossier>                         tableau + figure de toutes les variantes
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import nn_wind_A as A

DEV, P, SIGMAS = A.DEV, A.P, A.SIGMAS
XP = 1321                                        # formes du tas (début de 1286), sauvées tous les 100 pas
SHAPES, ITERS = (0, 100), (3000, 2000)
OPT_DIR = "results/nn_A_1321"                    # vents de la méthode sans réseau (vel_opt_*.pt, opt.json)


# ---------------------------------------------------------------------------
# Entrées
# ---------------------------------------------------------------------------
def pad_mode():
    """Bords vus par le réseau : périodiques pour les scènes périodiques (dunes, comme avant), sinon prolongés
    (domaine ouvert, ex. Poppema : un raccord périodique y crée des ondes parasites aux bords)."""
    return "circular" if P["wind_bc"] in ("periodic", "periodic_xy") else "replicate"


def normals(h):
    """Normales de la carte de hauteur (cellules, différences centrées ; bords selon pad_mode) : (3, ny, nx)."""
    hp = F.pad(h[None, None], (1, 1, 1, 1), mode=pad_mode())[0, 0]
    dx = 0.5 * (hp[1:-1, 2:] - hp[1:-1, :-2])
    dy = 0.5 * (hp[2:, 1:-1] - hp[:-2, 1:-1])
    n = torch.stack([-dx, -dy, torch.ones_like(h)])
    return n / n.norm(dim=0, keepdim=True)


def raw_input(h, kind):
    """(C, ny, nx) centré : hauteur / 5 (comme le réseau A) ou les 3 composantes de la normale.
    Surface vue par le réseau = sable + sol fixe éventuel (A.GROUND)."""
    if A.GROUND is not None:
        h = h + A.GROUND
    if kind == "h":
        return ((h - h.mean()) / 5.0)[None]
    n = normals(h)
    return n - n.mean(dim=(1, 2), keepdim=True)


def pyramid(x):
    """Pyramide gaussienne de chaque canal (réseau A) : (1, C x len(SIGMAS), ny, nx)."""
    x = x[None]
    out = []
    for s in SIGMAS:
        if s == 0:
            out.append(x); continue
        r = int(3 * s)
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / s) ** 2)
        k = (k / k.sum())
        C = x.shape[1]
        y = F.conv2d(F.pad(x, (r, r, 0, 0), mode=pad_mode()), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode=pad_mode()), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
        out.append(y)
    return torch.cat(out, 1)


def to_vel(d, g):
    """Sortie (3, nz+1, ny, nx) du réseau -> vent = profil log d'équilibre + correction (x U)."""
    corr = torch.zeros((3, g.nz + 1, g.ny + 1, g.nx + 1), device=d.device, dtype=d.dtype)
    corr[:, :, :g.ny, :g.nx] = d * P["U"]
    corr[:, :, g.ny, :g.nx] = corr[:, :, 0 if g.periodic_y else g.ny - 1, :g.nx]   # périodique : face recopiée ;
    corr[:, :, :, g.nx] = corr[:, :, :, 0 if g.periodic_x else g.nx - 1]          # sinon bord libre prolongé
    return g.log_profile() + corr


# ---------------------------------------------------------------------------
# Réseau A (thèse ch. 5, mes notes ; même architecture que tools/nn_wind_A.py), entrée au choix
# ---------------------------------------------------------------------------
class NetA(nn.Module):
    def __init__(self, nz, cin, widths=(32, 64, 128, 256)):
        super().__init__()
        c, layers = cin * len(SIGMAS), []
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, padding_mode="circular"), nn.GELU()]
            c = w
        layers += [nn.Conv2d(c, 3 * (nz + 1), 3, padding=1, padding_mode="circular")]
        self.body = nn.Sequential(*layers)
        nn.init.zeros_(layers[-1].weight); nn.init.zeros_(layers[-1].bias)

    def forward(self, x, g):
        return to_vel(self.body(pyramid(x))[0].view(3, g.nz + 1, g.ny, g.nx), g)


class NetU(nn.Module):
    """U-Net (encodeur-décodeur à 4 niveaux, liens directs) : chaque point de sortie voit tout le domaine
    (sillage derrière un obstacle). Même entrée (pyramide) et même sortie (correction du profil log) que A."""
    def __init__(self, nz, cin, widths=(64, 128, 256, 512)):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, padding_mode="circular"), nn.GELU(),
                                 nn.Conv2d(b, b, 3, padding=1, padding_mode="circular"), nn.GELU())
        c0 = cin * len(SIGMAS)
        self.enc = nn.ModuleList(); c = c0
        for w in widths:
            self.enc.append(block(c, w)); c = w
        self.mid = block(c, c)
        self.dec = nn.ModuleList()
        for w in reversed(widths):
            self.dec.append(block(c + w, w)); c = w
        self.out = nn.Conv2d(c, 3 * (nz + 1), 3, padding=1, padding_mode="circular")
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, g):
        f = pyramid(x); skips = []
        for e in self.enc:
            f = e(f); skips.append(f); f = F.avg_pool2d(f, 2)
        f = self.mid(f)
        for d, sk in zip(self.dec, reversed(skips)):
            f = F.interpolate(f, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            f = d(torch.cat([f, sk], 1))
        return to_vel(self.out(f)[0].view(3, g.nz + 1, g.ny, g.nx), g)


# ---------------------------------------------------------------------------
# Réseau C : encodeur 2D global (attention par tranches, inspirée de Transolver, Wu et al. 2024 — mécanisme
# repris de mémoire, non vérifié dans l'article) + branche convolutive locale ; décodeur MLP continu en z.
# ---------------------------------------------------------------------------
class SliceAttention(nn.Module):
    """Chaque point de la carte est réparti (softmax) sur M tranches ; les M jetons de tranche s'échangent
    l'information par attention (coût linéaire en nombre de points), puis sont redistribués aux points."""
    def __init__(self, d, m=32, heads=4):
        super().__init__()
        self.assign = nn.Linear(d, m)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.temp = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):                                        # x (N, d)
        w = torch.softmax(self.assign(x) / self.temp.clamp(min=0.05), dim=-1)          # (N, M)
        s = (w.t() @ x) / (w.sum(0)[:, None] + 1e-6)                                   # (M, d)
        s = self.attn(s[None], s[None], s[None], need_weights=False)[0][0]
        return w @ s                                                                    # (N, d)


class BlockC(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.att = nn.LayerNorm(d), SliceAttention(d)
        self.n2, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.conv = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, padding_mode="circular"), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1, padding_mode="circular"))   # branche locale

    def forward(self, f):                                        # f (d, ny, nx)
        d, ny, nx = f.shape
        x = f.reshape(d, -1).t()
        x = x + self.att(self.n1(x))
        x = x + self.mlp(self.n2(x))
        f = x.t().reshape(d, ny, nx)
        return f + self.conv(f[None])[0]


class NetC(nn.Module):
    def __init__(self, nz, cin, d=64, blocks=4, hidden=64, nfreq=8):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, d, 3, padding=1, padding_mode="circular"), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1, padding_mode="circular"))
        self.blocks = nn.ModuleList(BlockC(d) for _ in range(blocks))
        self.nz, self.nfreq = nz, nfreq
        self.col = nn.Linear(d, hidden)                          # décodeur : couche 1 séparable colonne + hauteur
        self.lev = nn.Linear(2 * nfreq + 1, hidden)
        self.dec = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.dec[-1].weight); nn.init.zeros_(self.dec[-1].bias)   # départ = profil log

    def level_features(self, device, dtype):
        s = torch.linspace(0, 1, self.nz + 1, device=device, dtype=dtype)[:, None]  # indice de couche sigma
        k = 2.0 ** torch.arange(self.nfreq, device=device, dtype=dtype)[None] * math.pi
        return torch.cat([s, torch.sin(k * s), torch.cos(k * s)], 1)                  # (nz+1, 2 nfreq + 1)

    def forward(self, x, g):
        f = self.stem(x[None])[0]
        for b in self.blocks:
            f = b(f)
        d, ny, nx = f.shape
        hc = self.col(f.reshape(d, -1).t())                                             # (N, hidden)
        hl = self.lev(self.level_features(f.device, f.dtype))                           # (nz+1, hidden)
        out = self.dec(hc[None, :, :] + hl[:, None, :])                                  # (nz+1, N, 3)
        return to_vel(out.permute(2, 0, 1).reshape(3, self.nz + 1, ny, nx), g)


class NetAF(nn.Module):
    """Encodeur de A (pyramide gaussienne + 4 couches conv 32/64/128/256) -> 64 caractéristiques par colonne,
    puis neural field : MLP(caractéristiques de la colonne, hauteur sigma de la couche) -> (u, v, w)."""
    def __init__(self, nz, cin, widths=(32, 64, 128, 256), d=64, hidden=64, nfreq=8):
        super().__init__()
        c, layers = cin * len(SIGMAS), []
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, padding_mode="circular"), nn.GELU()]
            c = w
        layers += [nn.Conv2d(c, d, 1)]
        self.enc = nn.Sequential(*layers)
        self.nz, self.nfreq = nz, nfreq
        self.col = nn.Linear(d, hidden)
        self.lev = nn.Linear(2 * nfreq + 1, hidden)
        self.dec = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.dec[-1].weight); nn.init.zeros_(self.dec[-1].bias)   # départ = profil log

    level_features = NetC.level_features

    def forward(self, x, g):
        f = self.enc(pyramid(x))[0]
        d, ny, nx = f.shape
        hc = self.col(f.reshape(d, -1).t())
        hl = self.lev(self.level_features(f.device, f.dtype))
        out = self.dec(hc[None, :, :] + hl[:, None, :])
        return to_vel(out.permute(2, 0, 1).reshape(3, self.nz + 1, ny, nx), g)


def build(arch, inp):
    cin = 1 if inp == "h" else 3
    if arch == "A2":                                             # A plus grand : largeurs doublées
        net = NetA(P["res_z"], cin, widths=(64, 128, 256, 512))
    else:
        net = {"A": NetA, "C": NetC, "AF": NetAF, "U": NetU}[arch](P["res_z"], cin)
    for m in net.modules():                                      # bords des convolutions : voir pad_mode
        if isinstance(m, nn.Conv2d) and m.padding_mode != "zeros":
            m.padding_mode = pad_mode()
    return net.to(DEV)


SHAPE_DIR = None                                 # sinon : formes lues dans ce dossier (ex. grille 256)


def load_shape(n):
    f = (os.path.join(SHAPE_DIR, f"sand_{n:05d}.npy") if SHAPE_DIR else f"results/sand_height_{XP}/sand_{n:05d}.npy")
    return torch.tensor(np.load(f).astype(np.float32), device=DEV)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def run_ref(out, iters, avg, lr):
    """Référence : part du vent final de la méthode sans réseau (OPT_DIR), Adam à pas réduit pour limiter
    l'oscillation, vent moyenné sur les avg dernières itérations."""
    os.makedirs(out, exist_ok=True)
    rows = []
    for n in SHAPES:
        h = load_shape(n); g = A.make_grid(h)
        v0 = torch.load(os.path.join(OPT_DIR, f"vel_opt_{n:05d}.pt")).to(DEV)
        vel, r, t, c = A.optimize(g, v0, iters, lr=lr, avg_last=avg)
        G, _ = grad_total(g, vel)
        np.save(os.path.join(out, f"ground_ref_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
        torch.save(vel.cpu(), os.path.join(out, f"vel_ref_{n:05d}.pt"))
        rows.append(dict(step=n, iters=iters, avg=avg, lr=lr, res_last=r, res_of_mean=G, t=t, curve=c))
        print(f"[ref] forme {n}: résidu final {r:.3f}, résidu du vent moyenné {G:.3f}, {t:.0f} s", flush=True)
        json.dump(dict(rows=rows, git=A.git_commit()), open(os.path.join(out, "ref.json"), "w"))


class RefEval:
    """Erreurs contre le vent de référence d'une forme : champ 3D entier (u, v, w aux centres, pondéré par
    l'épaisseur des cellules) et vent au sol (u à epsilon). None si pas de référence pour cette forme."""
    def __init__(self, g, n, out):
        f = os.path.join(out, f"vel_ref_{n:05d}.pt")
        self.ok = os.path.exists(f)
        if not self.ok:
            return
        self.g = g
        Zn = g.Zn
        dz = Zn[1:] - Zn[:-1]
        self.dz = 0.25 * (dz[:, :-1, :-1] + dz[:, 1:, :-1] + dz[:, :-1, 1:] + dz[:, 1:, 1:])
        self.ref = self.fields(torch.load(f).to(DEV))
        self.ref_u0 = A.ground(g, torch.load(f).to(DEV))[0]

    def fields(self, v):
        u, vv, w, _ = self.g.centered(v)
        return [x.detach() for x in (u, vv, w)]

    @torch.no_grad()
    def __call__(self, vel):
        f = self.fields(vel)
        num = sum((self.dz * (a - b) ** 2).sum() for a, b in zip(f, self.ref))
        den = sum((self.dz * b ** 2).sum() for b in self.ref)
        u0 = A.ground(self.g, vel)[0]
        return 100 * float(torch.sqrt(num / den)), 100 * float((u0 - self.ref_u0).norm() / self.ref_u0.norm())


def train_eval(fwd, opt, g, iters, ev, every=50, params=None):
    """Boucle d'entraînement (réseau : fwd() renvoie le vent ; sans réseau : fwd() renvoie le vent optimisé
    directement). Courbe : (itération, temps de calcul SANS les évaluations, résidu, énergie, err3D %, err sol %)."""
    A.sync(); t0, t_eval = time.time(), 0.0
    curve = []
    for i in range(iters + 1):
        vel = fwd()
        vel.retain_grad()
        e = g.energy(*g.fields(vel), P["nu"], P["lambda_p"], P["volume_weight"])
        adv = P["alpha"] * g.advection_grad(vel.detach(), P["volume_weight"])
        loss = e + (adv * vel).sum()
        opt.zero_grad(); loss.backward()
        res = vel.grad.norm().item()
        e3, es = (None, None)
        if ev.ok and i % every == 0:
            A.sync(); te = time.time()
            e3, es = ev(vel.detach())
            A.sync(); t_eval += time.time() - te
        curve.append((i, time.time() - t0 - t_eval, res, e.item(), e3, es))
        if i < iters:
            opt.step()
    A.sync()
    return vel.detach(), curve


def run_refine(out, n=0, iters=10000, avg=2000, lr=2e-4):
    """Continue la convergence du vent sans réseau sur la forme n, à partir de la référence actuelle
    (vel_ref), pas encore réduit, moyenne sur les avg dernières itérations. Enregistre le résidu du vent
    moyenné et l'écart (3D, au sol) avec l'ancienne référence."""
    h = load_shape(n); g = A.make_grid(h)
    old = torch.load(os.path.join(out, f"vel_ref_{n:05d}.pt")).to(DEV)
    G0, _ = grad_total(g, old)
    vel, r, t, c = A.optimize(g, old, iters, lr=lr, avg_last=avg)
    G, _ = grad_total(g, vel)
    ev = RefEval(g, n, out)                                     # écart à l'ancienne référence
    d3, ds = ev(vel)
    torch.save(vel.cpu(), os.path.join(out, f"vel_ref2_{n:05d}.pt"))
    np.save(os.path.join(out, f"ground_ref2_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
    res = dict(step=n, iters=iters, avg=avg, lr=lr, res_old=G0, res_new=G, diff3d_vs_old=d3, diff_sol_vs_old=ds, t=t)
    json.dump(res, open(os.path.join(out, f"refine_{n:05d}.json"), "w"), indent=1)
    print(f"[refine] forme {n}: résidu {G0:.3f} -> {G:.3f}, écart à l'ancienne réf. 3D {d3:.2f} %, sol {ds:.2f} %, {t:.0f} s", flush=True)


def grad_total(g, vel):
    v = vel.detach().clone().requires_grad_(True)
    e = g.energy(*g.fields(v), P["nu"], P["lambda_p"], P["volume_weight"]); e.backward()
    with torch.no_grad():
        return (v.grad + P["alpha"] * g.advection_grad(v.detach(), P["volume_weight"])).norm().item(), e.item()


def run_variant(out, arch, inp, lr, seed, shapes=SHAPES, iters=ITERS, tag=""):
    name = f"{arch}_{inp}_lr{lr:.0e}_s{seed}{tag}"
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    torch.manual_seed(seed)
    net = build(arch, inp)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    state = dict(name=name, arch=arch, input=inp, lr=lr, seed=seed, shapes=list(shapes), iters=list(iters),
                 n_params=sum(p.numel() for p in net.parameters()), git=A.git_commit(), P=P,
                 gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", rows=[], curves=[])
    for n, it in zip(shapes, iters):
        h = load_shape(n); g = A.make_grid(h); x = raw_input(h, inp); ev = RefEval(g, n, out)
        jobs = A.gpu_jobs()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        A.sync(); t_inf = time.time()
        with torch.no_grad():
            net(x, g)
        A.sync(); t_inf = time.time() - t_inf

        vel, c = train_eval(lambda: net(x, g), opt, g, it, ev)
        r, i, t = c[-1][2], c[-1][0], c[-1][1]
        state["rows"].append(dict(step=n, iters=i, res_last=r, res_min=min(p[2] for p in c), t=t,
                                  t_inference=t_inf, gpu_jobs_start=jobs, gpu_jobs_end=A.gpu_jobs(),
                                  peak_mem_MB=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else 0))
        state["curves"].append(c)
        np.save(os.path.join(d, f"ground_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict()), os.path.join(d, f"net_{n:05d}.pt"))
        json.dump(state, open(os.path.join(d, "run.json"), "w"))
        print(f"[{name}] forme {n}: min {state['rows'][-1]['res_min']:.2f}, fin {r:.2f}, {t:.0f} s, "
              f"{state['rows'][-1]['peak_mem_MB']:.0f} Mo, {jobs} calcul(s) GPU", flush=True)


def run_opt(out, shapes=(0,), iters=(6000,)):
    """Méthode sans réseau (celle de la simulation : Adam lr_wind sur le vent, départ profil d'équilibre),
    avec les mêmes courbes d'erreur que les réseaux."""
    d = os.path.join(out, "sans_reseau"); os.makedirs(d, exist_ok=True)
    state = dict(name="sans_reseau", shapes=list(shapes), iters=list(iters), git=A.git_commit(), P=P, rows=[], curves=[])
    vel = None
    for n, it in zip(shapes, iters):
        h = load_shape(n); g = A.make_grid(h); ev = RefEval(g, n, out)
        v = (g.log_profile() if vel is None else vel).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([v], lr=P["lr_wind"])
        jobs = A.gpu_jobs()
        vel, c = train_eval(lambda: v, opt, g, it, ev)
        state["rows"].append(dict(step=n, iters=it, t=c[-1][1], gpu_jobs_start=jobs))
        state["curves"].append(c)
        np.save(os.path.join(d, f"ground_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
        json.dump(state, open(os.path.join(d, "run.json"), "w"))
        print(f"[sans_reseau] forme {n}: {c[-1][1]:.0f} s, err3D {[p for p in c if p[4] is not None][-1][4]}", flush=True)


STEPS_ALL = tuple(range(0, 1001, 100))         # les 11 formes successives de 1321


def run_ref_cold(out, n_init=6000, iters=10000, avg=1000, lr=1e-3):
    """1re forme : vent sans réseau depuis le profil d'équilibre (6000 it., pas lr_wind, comme la simulation ;
    sauvé vel_opt_<n> dans OPT_DIR = départ sans réseau et cible de copie), puis référence comme run_ref."""
    n = STEPS_ALL[0]
    os.makedirs(OPT_DIR, exist_ok=True)
    h = load_shape(n); g = A.make_grid(h)
    v6, r6, t6, _ = A.optimize(g, g.log_profile(), n_init)
    torch.save(v6.cpu(), os.path.join(OPT_DIR, f"vel_opt_{n:05d}.pt"))
    vel, r, t, c = A.optimize(g, v6, iters, lr=lr, avg_last=avg)
    G, _ = grad_total(g, vel)
    np.save(os.path.join(out, f"ground_ref_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
    torch.save(vel.cpu(), os.path.join(out, f"vel_ref_{n:05d}.pt"))
    json.dump([dict(step=n, n_init=n_init, iters=iters, avg=avg, lr=lr, res_of_mean=G, t=t6 + t)],
              open(os.path.join(out, "ref_cold.json"), "w"), indent=1)
    print(f"[ref] forme {n} (depuis zéro) : résidu du vent moyenné {G:.3f}, {t6 + t:.0f} s", flush=True)
    if G > 0.2:
        print(f"ARRÊT : résidu de la référence {G:.3f} > 0,2 (critère d'échec)", flush=True); sys.exit(3)


REF_MAX = 0.2                                    # critère d'échec d'une référence (résidu du vent moyenné)


def run_ref_from_init(out, init_dir, iters=3000, avg=1000, lr=1e-3):
    """Référence de chaque forme à partir d'un vent de départ fourni (ex. référence à 128 interpolée sur 256)."""
    rows = []
    for n in STEPS_ALL:
        h = load_shape(n); g = A.make_grid(h)
        v0 = torch.load(os.path.join(init_dir, f"vel_init_{n:05d}.pt")).to(DEV)
        G0, _ = grad_total(g, v0)
        vel, r, t, c = A.optimize(g, v0, iters, lr=lr, avg_last=avg)
        G, _ = grad_total(g, vel)
        np.save(os.path.join(out, f"ground_ref_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
        torch.save(vel.cpu(), os.path.join(out, f"vel_ref_{n:05d}.pt"))
        rows.append(dict(step=n, iters=iters, avg=avg, lr=lr, res_init=G0, res_of_mean=G, t=t))
        json.dump(rows, open(os.path.join(out, "ref_from_init.json"), "w"), indent=1)
        print(f"[ref] forme {n}: résidu départ {G0:.3f} -> vent moyenné {G:.3f}, {t:.0f} s", flush=True)
        if G > REF_MAX:
            print(f"ARRÊT : résidu de la référence {G:.3f} > {REF_MAX} (critère d'échec)", flush=True); sys.exit(3)


def run_refseq(out, iters=3000, avg=1000, lr=1e-3):
    """Références des formes 100..1000 : chacune part de la référence de la forme précédente (déjà proche),
    même méthode que run_ref (Adam pas réduit, vent moyenné sur les avg dernières itérations)."""
    rows = []
    for k, n in enumerate(STEPS_ALL[1:]):
        prev = os.path.join(out, f"vel_ref_{STEPS_ALL[k]:05d}.pt")
        h = load_shape(n); g = A.make_grid(h)
        vel, r, t, c = A.optimize(g, torch.load(prev).to(DEV), iters, lr=lr, avg_last=avg)
        G, _ = grad_total(g, vel)
        np.save(os.path.join(out, f"ground_ref_{n:05d}.npy"), A.ground(g, vel).cpu().numpy())
        torch.save(vel.cpu(), os.path.join(out, f"vel_ref_{n:05d}.pt"))
        rows.append(dict(step=n, iters=iters, avg=avg, lr=lr, res_of_mean=G, t=t))
        json.dump(rows, open(os.path.join(out, "refseq.json"), "w"), indent=1)
        print(f"[ref] forme {n}: résidu du vent moyenné {G:.3f}, {t:.0f} s", flush=True)
        if G > REF_MAX:
            print(f"ARRÊT : résidu de la référence {G:.3f} > {REF_MAX} (critère d'échec)", flush=True); sys.exit(3)


def run_online(out, method, arch="A", inp="normals", lr=1e-4, n_init_net=6000, n_reopti=300, every=25):
    """Ré-optimisation pendant l'évolution : les 11 formes à la suite.
    sans réseau : comme la simulation (6000 it. au départ, puis 300 it. par forme depuis le vent précédent,
    Adam neuf) ; réseau : n_init_net it. sur la forme 0, puis n_reopti it. par forme, poids et Adam gardés.
    Erreur 3D et au sol contre la référence de CHAQUE forme, toutes les `every` itérations."""
    name = "online_sans_reseau" if method == "opt" else f"online_{arch}_{inp}_lr{lr:.0e}"
    if n_reopti != 300:                                          # budget réduit : dossier à part
        name += f"_it{n_reopti}"
    every_r = every if n_reopti % every == 0 else 10             # dernière itération toujours évaluée
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    state = dict(name=name, method=method, steps=list(STEPS_ALL), n_reopti=n_reopti, git=A.git_commit(), P=P,
                 rows=[], curves=[])
    # reprise de calculs déjà faits sur le tas initial (identiques) : sans réseau = vent après 6000 it.
    # (results/nn_A_1321/vel_opt_00000.pt, même code et réglages) ; réseau = poids + état d'Adam après 3000 it.
    # (variante *_f0 de la batterie), complétés jusqu'à n_init_net it.
    done0 = 0
    if method == "net":
        net = build(arch, inp); opt = torch.optim.Adam(net.parameters(), lr=lr)
        ck = os.path.join(out, f"{arch}_{inp}_lr{lr:.0e}_s0_f0", "net_00000.pt")
        if os.path.exists(ck):
            st = torch.load(ck, map_location=DEV)
            net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); done0 = 3000
        state.update(arch=arch, input=inp, lr=lr, n_init=n_init_net, init_resumed_at=done0,
                     n_params=sum(p.numel() for p in net.parameters()))
    vel = None
    v0 = os.path.join(OPT_DIR, f"vel_opt_{STEPS_ALL[0]:05d}.pt")
    if method == "opt" and os.path.exists(v0):
        vel, done0 = torch.load(v0).to(DEV), P["n_init"]
        state["init_resumed_at"] = done0
    for n in STEPS_ALL:
        h = load_shape(n); g = A.make_grid(h); ev = RefEval(g, n, out)
        jobs = A.gpu_jobs()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if method == "opt":
            if n == STEPS_ALL[0] and done0:                                 # init déjà faite : on l'évalue seulement
                e3, es = ev(vel) if ev.ok else (None, None)
                c = [(P["n_init"], 0.0, float("nan"), float("nan"), e3, es)]
            else:
                v = (g.log_profile() if vel is None else vel).detach().clone().requires_grad_(True)
                o = torch.optim.Adam([v], lr=P["lr_wind"])
                vel, c = train_eval(lambda: v, o, g, P["n_init"] if n == STEPS_ALL[0] else n_reopti, ev,
                                    every=every if n == STEPS_ALL[0] else every_r)
                if n == STEPS_ALL[0] and not os.path.exists(v0):     # init sans réseau = cible de copie du réseau
                    os.makedirs(OPT_DIR, exist_ok=True); torch.save(vel.cpu(), v0)
        else:
            x = raw_input(h, inp)
            it = (n_init_net - done0) if n == STEPS_ALL[0] else n_reopti
            vel, c = train_eval(lambda: net(x, g), opt, g, it, ev, every=every if n == STEPS_ALL[0] else every_r)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict()), os.path.join(d, f"net_{n:05d}.pt"))
        last = ([p for p in c if p[4] is not None] or [(None,) * 6])[-1]
        state["rows"].append(dict(step=n, iters=c[-1][0], t=c[-1][1], err3d=last[4], err_sol=last[5], ref=ev.ok,
                                  gpu_jobs_start=jobs,
                                  peak_mem_MB=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else 0))
        state["curves"].append(c)
        json.dump(state, open(os.path.join(d, "run.json"), "w"))
        print(f"[{name}] forme {n}: err3D {last[4]}, sol {last[5]}, {c[-1][1]:.0f} s", flush=True)
        try:
            online_fig(out)                                      # figure mise à jour après chaque forme
        except Exception as ex:
            print("figure :", ex, flush=True)


class LoRAConv(nn.Module):
    """Correction de rang faible d'une couche conv gelée (Truong et al. 2025, arXiv 2504.15933, §4 Eq. 2-3, §6) :
    W' = W + (1/r) B A, W vue comme matrice (sorties x entrées*k*k), A ~ N(0, 1/d_in), B = 0 au départ."""
    def __init__(self, base, r):
        super().__init__()
        self.base, self.r = base, r
        for p in base.parameters():
            p.requires_grad_(False)
        d_out = base.weight.shape[0]
        d_in = base.weight[0].numel()
        self.A = nn.Parameter(torch.randn(r, d_in, device=base.weight.device) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=base.weight.device))

    def forward(self, x):
        W = self.base.weight + (self.B @ self.A).view_as(self.base.weight) / self.r
        return self.base._conv_forward(x, W, self.base.bias)


def apply_lora(net, r):
    """Remplace chaque couche conv par sa version LoRA (base gelée) ; renvoie les paramètres entraînables."""
    for name, mod in list(net.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(mod, cname, LoRAConv(child, r))
    for p in net.parameters():
        p.requires_grad_(False)
    params = [p for m in net.modules() if isinstance(m, LoRAConv) for p in (m.A, m.B)]
    for p in params:
        p.requires_grad_(True)
    return params


def run_online_fit(out, arch="A", inp="normals", lr=1e-4, n_fit=6000, n_reopti=300, every=25,
                   phase2="full", lora_rank=16, lr2=None, phase1="copy"):
    """Phase 1 (forme 0) : le réseau copie le vent de la méthode sans réseau après 6000 it. (perte = écart
    quadratique sur tout le champ, pas d'énergie). Phase 2 (formes 100..1000) : énergie, n_reopti it. par forme,
    Adam neuf au début de la phase 2 puis gardé. Erreurs contre la référence de chaque forme."""
    name = (f"online_fit_{arch}_{inp}_lr{lr:.0e}" + (f"_lora{lora_rank}" if phase2 == "lora" else "")
            + (f"_lr2_{lr2:.0e}" if lr2 else "") + (f"_it{n_reopti}" if n_reopti != 300 else "")
            + ("_direct" if phase1 == "energy" else ""))
    every_r = every if n_reopti % every == 0 else 10             # dernière itération toujours évaluée
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    net = build(arch, inp); opt = torch.optim.Adam(net.parameters(), lr=lr)
    state = dict(name=name, method="net", arch=arch, input=inp, lr=lr, n_fit=n_fit, n_reopti=n_reopti,
                 fit_target=(f"{OPT_DIR}/vel_opt_{STEPS_ALL[0]:05d}.pt (sans réseau, 6000 it.)" if phase1 == "copy" else
                             f"aucune : énergie directe, {n_fit} it. sur la forme 0"), phase1=phase1, steps=list(STEPS_ALL),
                 git=A.git_commit(), P=P, n_params=sum(p.numel() for p in net.parameters()), rows=[], curves=[])
    for n in STEPS_ALL:
        h = load_shape(n); g = A.make_grid(h); ev = RefEval(g, n, out); x = raw_input(h, inp)
        jobs = A.gpu_jobs()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if n == STEPS_ALL[0] and phase1 == "energy":
            # phase 1 « réseau direct » : le réseau minimise l'énergie sur la forme 0, sans vent sans réseau ;
            # partagée entre les runs d'une même scène (fichier init_direct_*.pt)
            ck = os.path.join(out, f"init_direct_{arch}_{inp}_lr{lr:.0e}_{n_fit}.pt")
            if os.path.exists(ck):
                st = torch.load(ck, map_location=DEV); net.load_state_dict(st["net"]); c = st["curve"]
                with torch.no_grad():
                    vel = net(x, g)
            else:
                vel, c = train_eval(lambda: net(x, g), opt, g, n_fit, ev, every=100)
                torch.save(dict(net=net.state_dict(), curve=c), ck)
            vel = vel.detach()
            if phase2 == "lora":
                params = apply_lora(net, lora_rank)
                opt = torch.optim.Adam(params, lr=lr2 or 5e-3)
            else:
                params = list(net.parameters())
                opt = torch.optim.Adam(params, lr=lr2 or lr)
            state.update(phase2=phase2, lora_rank=lora_rank if phase2 == "lora" else None,
                         lr2=opt.param_groups[0]["lr"], n_trainable_phase2=sum(p.numel() for p in params))
        elif n == STEPS_ALL[0]:
            tgt = torch.load(os.path.join(OPT_DIR, f"vel_opt_{STEPS_ALL[0]:05d}.pt")).to(DEV)[:, :, :g.ny, :g.nx]
            A.sync(); t0, t_eval, c = time.time(), 0.0, []
            for i in range(n_fit + 1):
                vel = net(x, g)
                loss = ((vel[:, :, :g.ny, :g.nx] - tgt) ** 2).mean()
                e3, es = (None, None)
                if ev.ok and i % every == 0:
                    A.sync(); te = time.time(); e3, es = ev(vel.detach()); A.sync(); t_eval += time.time() - te
                c.append((i, time.time() - t0 - t_eval, float("nan"), loss.item(), e3, es))
                if i < n_fit:
                    opt.zero_grad(); loss.backward(); opt.step()
            vel = vel.detach()
            if phase2 == "lora":                                 # phase 2 : base gelée, correction de rang faible
                params = apply_lora(net, lora_rank)
                opt = torch.optim.Adam(params, lr=lr2 or 5e-3)
            else:                                                # phase 2 : tout le réseau, Adam neuf
                params = list(net.parameters())
                opt = torch.optim.Adam(params, lr=lr2 or lr)
            state.update(phase2=phase2, lora_rank=lora_rank if phase2 == "lora" else None,
                         lr2=opt.param_groups[0]["lr"], n_trainable_phase2=sum(p.numel() for p in params))
        else:
            vel, c = train_eval(lambda: net(x, g), opt, g, n_reopti, ev, every=every_r)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict()), os.path.join(d, f"net_{n:05d}.pt"))
        last = ([p for p in c if p[4] is not None] or [(None,) * 6])[-1]
        state["rows"].append(dict(step=n, iters=c[-1][0], t=c[-1][1], err3d=last[4], err_sol=last[5], ref=ev.ok,
                                  gpu_jobs_start=jobs,
                                  peak_mem_MB=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else 0))
        state["curves"].append(c)
        json.dump(state, open(os.path.join(d, "run.json"), "w"))
        print(f"[{name}] forme {n}: err3D {last[4]}, sol {last[5]}, {c[-1][1]:.0f} s", flush=True)
        try:
            online_fig(out)
        except Exception as ex:
            print("figure :", ex, flush=True)


def budget_fig(out, runs):
    """Coût contre précision : pour chaque méthode et chaque budget (itérations par forme), erreur moyenne sur les
    formes suivantes (après l'init) en fonction du temps moyen par forme. Init (copie / vent de départ) à part."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = {}
    for r in runs:
        key = "sans réseau (méthode actuelle)" if r["method"] == "opt" else (
            ("LoRA rang 16, pas 1e-03" if "lora" in r["name"] else "réseau complet")
            + (" (direct)" if r.get("phase1") == "energy" else "") + (" [U-Net]" if r.get("arch") == "U" else ""))
        if r["method"] != "opt" and "lora" in r["name"] and r.get("lr2") not in (1e-3,):
            continue
        rows = [x for x in r["rows"][1:] if x["err3d"] is not None]
        if len(rows) < len(r["steps"]) - 1:
            continue                                             # run incomplet : pas de point
        groups.setdefault(key, []).append((r.get("n_reopti", 300), sum(x["t"] for x in rows) / len(rows),
                                           sum(x["err3d"] for x in rows) / len(rows),
                                           sum(x["err_sol"] for x in rows) / len(rows)))
    import numpy as np
    budgets = sorted({p[0] for pts in groups.values() for p in pts})
    show = [k for k in ("sans réseau (méthode actuelle)", "LoRA rang 16, pas 1e-03", "réseau complet",
                        "LoRA rang 16, pas 1e-03 (direct)", "réseau complet (direct)",
                        "LoRA rang 16, pas 1e-03 [U-Net]", "réseau complet [U-Net]") if k in groups]
    cols = {"sans réseau (méthode actuelle)": "#555555", "LoRA rang 16, pas 1e-03": "#0033ff", "réseau complet": "#bcbd22",
            "LoRA rang 16, pas 1e-03 (direct)": "#7fa0ff", "réseau complet (direct)": "#e0e08a",
            "LoRA rang 16, pas 1e-03 [U-Net]": "#1a9850", "réseau complet [U-Net]": "#91cf60"}
    short = {"sans réseau (méthode actuelle)": "sans réseau", "LoRA rang 16, pas 1e-03": "réseau (LoRA), copie",
             "réseau complet": "réseau complet, copie", "LoRA rang 16, pas 1e-03 (direct)": "réseau (LoRA), direct",
             "réseau complet (direct)": "réseau complet, direct",
             "LoRA rang 16, pas 1e-03 [U-Net]": "U-Net (LoRA), copie", "réseau complet [U-Net]": "U-Net complet, copie"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    w = 0.8 / max(len(show), 1)
    for ax, j, yl in ((axes[0], 2, "erreur du vent 3D (%)"), (axes[1], 3, "erreur du vent au sol, u à ε (%)")):
        ref = dict((p[0], p) for p in groups.get("sans réseau (méthode actuelle)", [])).get(300)
        if ref:
            ax.axhline(ref[j], color="k", ls="--", lw=1.2)
            ax.text(len(budgets) - 0.5, ref[j], "  méthode actuelle\n  (300 it.)", va="center", fontsize=9)
        for k, key in enumerate(show):
            d = dict((p[0], p) for p in groups[key])
            xs = [i + (k - (len(show) - 1) / 2) * w for i, b in enumerate(budgets) if b in d]
            ys = [d[b][j] for b in budgets if b in d]
            bars = ax.bar(xs, ys, w * 0.95, color=cols[key], label=short[key])
            for x, y, b in zip(xs, ys, [b for b in budgets if b in d]):
                ax.text(x, y, f"{y:.2g} %\n{d[b][1]:.0f} s", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f"{b} itérations\npar forme" for b in budgets])
        ax.set_ylabel(yl); ax.set_ylim(0, 1.3 * max(p[j] for pts in groups.values() for p in pts))
        ax.set_xlim(-0.6, len(budgets) - 0.4 + 0.9); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"{ {'nn_transverse': 'Dunes transverses (1301), formes tous les 1000 pas', 'nn_barkhane': 'Barkhane (1286)', 'nn_succ': 'Dunes transverses (1301), formes tous les 100 pas', 'nn_grosses_barkhanes': '2 grosses barkhanes (1326), formes tous les 100 pas', 'nn_champ_barkhanes': 'Champ de 5 barkhanes (1324), formes tous les 100 pas', 'nn_poppema': 'Poppema (bloc fixe, 1329), formes tous les 100 pas'}.get(os.path.basename(os.path.normpath(out)), out)} : erreur du vent selon le nombre d'itérations par forme "
                 "(plus bas = plus juste ; sous chaque valeur : temps par forme)\n"
                 "moyenne sur 10 formes successives ; non compté : copie de départ du réseau ≈ 200 s, une seule fois",
                 fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(out, "budget_erreur.png"), dpi=110); plt.close(fig)


def online_fig(out):
    """Les 11 formes mises bout à bout : erreur 3D et au sol contre la référence de chaque forme, en fonction du
    temps de calcul cumulé ; la forme 0 (init) est à part, à gauche."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    allruns = [json.load(open(os.path.join(out, x, "run.json"))) for x in sorted(os.listdir(out))
               if x.startswith("online_") and os.path.exists(os.path.join(out, x, "run.json"))]
    runs = [r for r in allruns if r.get("n_reopti", 300) == 300]
    if any(r.get("n_reopti", 300) != 300 for r in allruns):
        budget_fig(out, allruns)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    for r in runs:
        palette = {"A": "#ff7f0e", "AF": "#9467bd", "C": "#2ca02c", "A2": "#8c564b"}
        lora_cols = {None: "#e377c2", 1e-3: "#0033ff", 5e-4: "#00a000", 2.5e-3: "#ff8c00"}
        col = (lora_cols.get(r.get("lr2") if r.get("lr2") != 5e-3 else None, "#e377c2") if "lora" in r["name"] else "#bcbd22" if ("fit" in r["name"] and r.get("arch") == "A2")
               else "#17becf" if "fit" in r["name"] else palette.get(r.get("arch"), "#d62728"))
        bold = "lora" in r["name"] and r.get("lr2") in (1e-3, 5e-4, 2.5e-3)       # nouveaux LoRA en trait épais
        kw = dict(color="k", lw=2) if r["method"] == "opt" else dict(color=col, lw=2.2 if bold else 1.2)
        lab = "sans réseau (méthode actuelle)" if r["method"] == "opt" else (
            f"réseau {r['arch']} ({r.get('n_params', 0) / 1e6:.1f} M poids), {r['input']}, pas {r['lr']:.0e}"
            + (f" — {'direct' if r.get('phase1') == 'energy' else 'copie'} puis LoRA rang {r.get('lora_rank')}, pas LoRA {r.get('lr2', 5e-3):.0e}"
               if "lora" in r["name"] else
               f" — {'direct' if r.get('phase1') == 'energy' else 'copie'} puis énergie" if "fit" in r["name"] else ""))
        if r.get("phase1") == "energy":
            kw = dict(kw, ls="--")
        if r.get("arch") == "U":
            kw = dict(kw, color="#1a9850" if "lora" in r["name"] else "#91cf60", lw=2.2)
        for ax, j in ((axes[0], 4), (axes[1], 5)):
            t0, first = 0.0, True
            for k, c in enumerate(r["curves"]):
                pts = [p for p in c if p[4] is not None]
                if k == 0:                                       # forme 0 : init, axe à part
                    t0 = 0.0
                    continue
                ax.plot([t0 + p[1] / 60 for p in pts], [p[j] for p in pts], label=lab if first else None, **kw)
                first = False
                t0 += c[-1][1] / 60
    for ax, yl in ((axes[0], "erreur champ 3D, %"), (axes[1], "erreur au sol (u à ε), %")):
        ax.set_ylabel(yl); ax.set_xlabel("temps de ré-optimisation cumulé sur les formes suivantes (min)")
        ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    axes[0].set_title("Ré-optimisation pendant l'évolution de la dune (formes suivantes, après l'init)\n"
                      "chaque segment = une forme ; plus bas = vent plus juste ; même nombre d'itérations par forme")
    plt.tight_layout(); plt.savefig(os.path.join(out, "online_erreur.png"), dpi=110); plt.close(fig)
    for r in runs:
        print(r["name"], [(x["step"], x["err3d"] and round(x["err3d"], 2), x["err_sol"] and round(x["err_sol"], 1),
                           round(x["t"])) for x in r["rows"]])


def curves_fig(out):
    """Courbes d'entraînement : erreur 3D et erreur au sol contre la référence, en fonction du temps de calcul,
    pour toutes les méthodes qui les ont enregistrées (forme 0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [json.load(open(os.path.join(out, x, "run.json"))) for x in sorted(os.listdir(out))
            if os.path.exists(os.path.join(out, x, "run.json"))]
    runs = [r for r in runs if not r["name"].startswith("online_") or (r.get("method") == "net" and not r.get("init_resumed_at"))]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for r in runs:
        c = [p for p in r["curves"][0] if len(p) > 4 and p[4] is not None] if r["curves"] else []
        if not c:
            continue
        kw = dict(color="k", lw=2) if r["name"] == "sans_reseau" else dict(lw=1.2)
        lab = "sans réseau (méthode actuelle)" if r["name"] == "sans_reseau" else r["name"]
        for ax, j in ((axes[0], 4), (axes[1], 5)):
            ax.plot([p[1] / 60 for p in c], [p[j] for p in c], label=lab, **kw)
    axes[0].set_ylabel("erreur sur tout le champ 3D (u, v, w), %"); axes[0].set_title("Champ entier (ce que le réseau apprend)")
    axes[1].set_ylabel("erreur du vent au sol (u à ε = 10 cm), %"); axes[1].set_title("Au sol (ce que lit le sable)")
    for ax in axes:
        ax.set_xlabel("temps de calcul (min, seul sur le GPU)"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle("Tas de départ : erreur contre le vent de référence convergé, au fil du calcul (plus bas = mieux)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "courbes_erreur.png"), dpi=110); plt.close(fig)


def summary(out, thresholds=(5.0, 2.0)):
    """Tableau de toutes les variantes + figure résidu / itérations avec les seuils de la méthode sans réseau."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    opt = json.load(open(os.path.join(OPT_DIR, "opt.json")))
    runs = [json.load(open(os.path.join(out, x, "run.json"))) for x in sorted(os.listdir(out))
            if os.path.exists(os.path.join(out, x, "run.json"))]
    table = []
    fig, axes = plt.subplots(1, len(SHAPES), figsize=(14, 5))
    for k, n in enumerate(SHAPES):
        co = opt["curves"][opt["steps"].index(n)]
        ax = axes[k]
        ax.semilogy([p[0] for p in co], [p[2] for p in co], color="k", lw=0.8, label="méthode sans réseau")
        ax.axhline(min(p[2] for p in co), color="k", ls=":", lw=1, label=f"minimum sans réseau ({min(p[2] for p in co):.1f})")
        for thr in thresholds:
            ax.axhline(thr, color="0.6", ls="--", lw=0.7)
            ax.annotate(f"cible fixe {thr}", (0, thr), color="0.4", fontsize=7, va="bottom")
        for r in runs:
            c = r["curves"][k] if k < len(r["curves"]) else []
            if c:
                ax.semilogy([p[0] for p in c], [p[2] for p in c], lw=0.8, label=f"{r['name']} ({r.get('n_params', 0) / 1e6:.2f} M poids)")
        ax.set_title(f"forme du pas {n}"); ax.set_xlabel("itérations"); ax.set_ylabel("résidu")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    fig.suptitle("Batterie réseau de vent : résidu à chaque itération (plus bas = plus proche de l'équilibre)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "batterie.png"), dpi=110); plt.close(fig)
    for r in runs:
        row = dict(variante=r["name"], poids=r.get("n_params", 0))
        for k, n in enumerate(SHAPES):
            if k >= len(r["curves"]):
                continue
            c, rr = r["curves"][k], r["rows"][k]
            row[f"min_{n}"] = round(rr["res_min"], 2)
            row[f"moy200_{n}"] = round(float(np.mean([p[2] for p in c[-200:]])), 2)
            for thr in thresholds:
                f = next((p for p in c if p[2] <= thr), None)
                row[f"t<{thr}_{n}"] = round(f[1], 1) if f else None
            ref = os.path.join(out, f"ground_ref_{n:05d}.npy")
            if os.path.exists(ref):
                gr, gm = np.load(ref), np.load(os.path.join(out, r["name"], f"ground_{n:05d}.npy"))
                for ci, cn in enumerate("uvw"):
                    row[f"err_{cn}_{n}"] = round(float(np.linalg.norm(gm[ci] - gr[ci]) / max(np.linalg.norm(gr[ci]), 1e-12)), 3)
            row[f"Mo_{n}"] = round(rr["peak_mem_MB"]); row[f"GPU_{n}"] = rr["gpu_jobs_start"]
        table.append(row)
    for n in SHAPES:                                             # méthode sans réseau : même tableau
        co = opt["curves"][opt["steps"].index(n)]
        for thr in thresholds:
            f = next((p for p in co if p[2] <= thr), None)
            print(f"sans réseau, forme {n}, t<{thr} : {round(f[1], 1) if f else 'jamais'} s")
    json.dump(table, open(os.path.join(out, "batterie.json"), "w"), indent=1)
    for row in table:
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "variant", "opt", "summary", "curves",
                                           "refseq", "online_opt", "online_net", "online_fig", "online_fit", "refine", "ref_cold", "ref_from_init"])
    ap.add_argument("--xp", type=int, default=None, help="simulation dont on lit les formes (défaut 1321)")
    ap.add_argument("--steps", default=None, help="formes : début:fin:pas, ex. 10000:20000:1000")
    ap.add_argument("--opt_dir", default=None, help="dossier des vents sans réseau (défaut results/nn_A_1321)")
    ap.add_argument("--res", type=int, default=128, help="cellules par côté sur 40 m (256 = cellules 2x plus fines)")
    ap.add_argument("--shape_dir", default=None, help="dossier des formes (sinon results/sand_height_<xp>)")
    ap.add_argument("--ref_init_dir", default=None, help="[ref_from_init] dossier des vents de départ")
    ap.add_argument("--init_iters", type=int, default=3000, help="[ref_from_init] itérations par forme")
    ap.add_argument("--init_avg", type=int, default=1000, help="[ref_from_init] moyenne sur les dernières itérations")
    ap.add_argument("--ref_max", type=float, default=0.2, help="critère d'échec : résidu max d'une référence")
    ap.add_argument("--phase2", choices=["full", "lora"], default="full")
    ap.add_argument("--grid_from_xp", action="store_true",
                    help="grille, bords et sol fixe repris de results/sand_height_<xp>/params.json (ex. Poppema) "
                         "au lieu des réglages des scènes de dunes")
    ap.add_argument("--phase1", choices=["copy", "energy"], default="copy",
                    help="[online_fit] forme 0 : copie du vent sans réseau (défaut) ou énergie directe (réseau direct)")
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lr2", type=float, default=None, help="pas de la phase 2 (LoRA : 5e-3 par défaut, §6 de l'article)")
    ap.add_argument("--n_reopti", type=int, default=300, help="[online_opt/online_fit] itérations par forme")
    ap.add_argument("--only0", action="store_true", help="forme 0 seulement (3000 it.), suffixe _f0")
    ap.add_argument("out")
    ap.add_argument("--arch", choices=["A", "A2", "C", "AF", "U"], default="A")
    ap.add_argument("--n_fit", type=int, default=6000, help="[online_fit] itérations de la phase 1 (copie ou énergie directe)")
    ap.add_argument("--input", choices=["h", "normals"], default="h")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref_iters", type=int, default=10000)
    ap.add_argument("--ref_avg", type=int, default=1000)
    ap.add_argument("--ref_lr", type=float, default=1e-3)
    a = ap.parse_args()
    global XP, STEPS_ALL, OPT_DIR, SHAPE_DIR, REF_MAX
    if a.res != 128:                                             # grille plus fine : même domaine et même plafond en m
        A.P["top"] = A.P["top"] * a.res / A.P["res_x"]
        A.P["res_x"] = a.res
        A.M = A.P["domain"] / a.res
    SHAPE_DIR, REF_MAX = a.shape_dir, a.ref_max
    if a.xp is not None:
        XP = a.xp
    if a.grid_from_xp:
        print("grille reprise de", A.configure(XP)["nb_xp"], "| P =", {k: v for k, v in P.items() if k != "h0_mean"}, flush=True)
    if a.steps:
        b, e, d = (int(v) for v in a.steps.split(":"))
        STEPS_ALL = tuple(range(b, e + 1, d))
    if a.opt_dir:
        OPT_DIR = a.opt_dir
    if a.mode == "ref_from_init":
        run_ref_from_init(a.out, a.ref_init_dir, iters=a.init_iters, avg=a.init_avg)
        return
    if a.mode == "ref_cold":
        run_ref_cold(a.out)
        return
    if a.mode == "ref":
        run_ref(a.out, a.ref_iters, a.ref_avg, a.ref_lr)
    elif a.mode == "variant":
        if a.only0:
            run_variant(a.out, a.arch, a.input, a.lr, a.seed, shapes=(0,), iters=(3000,), tag="_f0")
        else:
            run_variant(a.out, a.arch, a.input, a.lr, a.seed)
    elif a.mode == "opt":
        run_opt(a.out)
    elif a.mode == "curves":
        curves_fig(a.out)
    elif a.mode == "refseq":
        run_refseq(a.out)
    elif a.mode == "online_opt":
        run_online(a.out, "opt", n_reopti=a.n_reopti)
    elif a.mode == "online_net":
        run_online(a.out, "net", a.arch, a.input, a.lr)
    elif a.mode == "refine":
        run_refine(a.out)
    elif a.mode == "online_fit":
        run_online_fit(a.out, a.arch, a.input, a.lr, n_fit=a.n_fit, n_reopti=a.n_reopti, phase2=a.phase2, lora_rank=a.lora_rank,
                       lr2=a.lr2, phase1=a.phase1)
    elif a.mode == "online_fig":
        online_fig(a.out)
    else:
        summary(a.out)


if __name__ == "__main__":
    main()
