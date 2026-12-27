# -*- coding: utf-8 -*-
"""
Transport du sable fidèle à l'article (Rosset et al. 2024, Sec. 3.1, Eq. 2, 3, 5).

Utilisé avec --transport paper. La lib windblown_sand-main n'est pas modifiée :
--transport legacy garde erosion_deposition_functions.erosion_deposition.

Différences avec la version legacy :
  - vent lu à f + eps (Eq. 3) par interpolation linéaire en z
    (legacy : saute entre f et f + 1 selon la partie décimale de f)
  - vitesse tangente u_t = u - n (u.n), en 3D
    (legacy : u_i - u_i n_i composante par composante)
  - u* = u_t * v_xp / 20 : même calibration que legacy (gardée volontairement)
  - Zingg (Eq. 2) : Q = k_s |u*|^2 u*, |u*| = norme 3D, k_s = 0.13
    (legacy : u_x * C * (|.|^2)^3 avec une norme qui ignore u_y -> ~u^7)
  - limitation Eq. 5 : Q_i = clamp(Q_i, -Q_max, Q_max), Q_max = h_up dx / (dt N_up)
    (legacy : pas de N_up, borne max seulement)
Le pas de temps effectif est celui de legacy (dt_salt * m), seule la loi change.

Recyclage (--sand_inflow recycle) : erosion_deposition renvoie aussi la hauteur de
sable sortie par x+ sur chaque ligne, que la simulation remet dans la colonne x = 0.
Impossible en legacy : la lib fige les cellules de bord (F_salt paddé à 0) et le
sable qui y arrive disparaît sans que la quantité soit renvoyée.

Conventions (identiques à legacy) :
  sand_heights, surface : paddés (H+2, W+2)
  wind2D : paddé (3, H+3, W+3) ; wind2D[c, 1:, 1:] = wind2D_raw[c] avec
    raw[0][j, i] = u_x sur la face x i de la ligne j    (H, W+1)
    raw[1][j, i] = u_y sur la face y j de la colonne i  (H+1, W)
    raw[2][j, i] = u_z au centre de la cellule (j, i)   (H, W)
"""

import math

import torch

K_S = 0.13  # kg.s^2.m^-4, Eq. 2


# ---------------------------------------------------------------------------
# Vent à f + eps (Eq. 3), grille régulière
# ---------------------------------------------------------------------------
def _sample_linear(field, z_index):
    """field (1, D, Y, X), z_index (Y, X) indice continu en z -> (1, Y, X)."""
    D = field.shape[1]
    z = z_index.clamp(0, D - 1)
    k0 = z.floor().long().clamp(max=D - 2)
    t = (z - k0)[None, None]
    a0 = torch.take_along_dim(field, k0[None, None], 1)
    a1 = torch.take_along_dim(field, (k0 + 1)[None, None], 1)
    return ((1 - t) * a0 + t * a1)[:, 0]


def project_wind_at_height(vel, surface_heights, offset):
    """
    Même format d'entrée/sortie que erosion_deposition_functions.project_wind_on_ground,
    mais lit le vent exactement à surface + offset (en cellules), interpolation linéaire.
    u_x, u_y sont à z = k + 1/2, u_z à z = k (même convention que legacy).
    """
    s = surface_heights
    vx = _sample_linear(vel[0:1, :, :-1, 1:-1], 0.5 * (s[..., 1:] + s[..., :-1]) + offset - 0.5)
    vy = _sample_linear(vel[1:2, :, 1:-1, :-1], 0.5 * (s[..., 1:, :] + s[..., :-1, :]) + offset - 0.5)
    vz = _sample_linear(vel[2:3, :, :-1, :-1], s + offset)
    return torch.cat([vx[..., 1:, :], vy[..., 1:], vz[..., 1:, 1:]], dim=0)


# ---------------------------------------------------------------------------
# Érosion / dépôt (Eq. 2, 3, 5)
# ---------------------------------------------------------------------------
def _shear_at_faces(wind2D, surface, v_real):
    """u* (vecteur 3D) sur les faces x (H, W+1) et y (H+1, W)."""
    H, W = surface.shape[0] - 2, surface.shape[1] - 2
    w = wind2D[:, 1:, 1:]                     # raw + une ligne/colonne de fantômes à la fin
    wp = wind2D                               # avec les fantômes au début

    # --- faces x : (j, i), i = 0..W
    ux_x = w[0, :H, :W + 1]
    vy_p = wp[1, 1:H + 2, 0:W + 2]            # (H+1, W+2), colonne c <-> colonne réelle c-1
    uy_x = 0.25 * (vy_p[:-1, :-1] + vy_p[1:, :-1] + vy_p[:-1, 1:] + vy_p[1:, 1:])
    vz_p = wp[2, 1:H + 1, 0:W + 2]
    uz_x = 0.5 * (vz_p[:, :-1] + vz_p[:, 1:])

    # --- faces y : (j, i), j = 0..H
    uy_y = w[1, :H + 1, :W]
    vx_p = wp[0, 0:H + 2, 1:W + 2]            # (H+2, W+1), ligne r <-> ligne réelle r-1
    ux_y = 0.25 * (vx_p[:-1, :-1] + vx_p[1:, :-1] + vx_p[:-1, 1:] + vx_p[1:, 1:])
    vz_p2 = wp[2, 0:H + 2, 1:W + 1]
    uz_y = 0.5 * (vz_p2[:-1] + vz_p2[1:])

    # --- normales à la surface (dx = 1, hauteurs en cellules)
    f = surface
    dfy_c = 0.5 * (f[2:, :] - f[:-2, :])      # (H, W+2) d f / dy aux centres
    dfx_c = 0.5 * (f[:, 2:] - f[:, :-2])      # (H+2, W) d f / dx aux centres
    gx_x = f[1:-1, 1:] - f[1:-1, :-1]         # (H, W+1) d f / dx aux faces x
    gy_x = 0.5 * (dfy_c[:, :-1] + dfy_c[:, 1:])
    gy_y = f[1:, 1:-1] - f[:-1, 1:-1]         # (H+1, W) d f / dy aux faces y
    gx_y = 0.5 * (dfx_c[:-1] + dfx_c[1:])

    def tangent_shear(ux, uy, uz, gx, gy):
        nrm = torch.sqrt(1 + gx ** 2 + gy ** 2)
        nx, ny, nz = -gx / nrm, -gy / nrm, 1 / nrm
        un = ux * nx + uy * ny + uz * nz
        c = v_real / 20.0                     # calibration legacy : u* = u_t * v_xp / 20
        return c * (ux - un * nx), c * (uy - un * ny), c * (uz - un * nz)

    return (tangent_shear(ux_x, uy_x, uz_x, gx_x, gy_x),
            tangent_shear(ux_y, uy_y, uz_y, gx_y, gy_y))


def _slope_at_faces(f):
    """Pente (sans dimension, dx = 1, hauteurs en cellules) aux faces x (H, W+1) et y (H+1, W),
    mêmes différences que dans _shear_at_faces."""
    dfy_c = 0.5 * (f[2:, :] - f[:-2, :])
    dfx_c = 0.5 * (f[:, 2:] - f[:, :-2])
    gx_x = f[1:-1, 1:] - f[1:-1, :-1]
    gy_x = 0.5 * (dfy_c[:, :-1] + dfy_c[:, 1:])
    gy_y = f[1:, 1:-1] - f[:-1, 1:-1]
    gx_y = 0.5 * (dfx_c[:-1] + dfx_c[1:])
    return (gx_x, gy_x), (gx_y, gy_y)


def _gravity_factor(sx, sy, gx, gy, mu):
    """
    Correction de pente par la gravité (Andreotti 2002, Charru et al. 2013) :
    Q <- Q (1 - (grad h . e) / mu), e = direction horizontale du flux, mu = tan(angle de repos).
    Le sable monte moins bien une pente qu'il ne la descend ; seul terme du flux qui
    amortit les petites longueurs d'onde (effet diffusif). Borné à [0, 2].
    """
    n = torch.sqrt(sx ** 2 + sy ** 2) + 1e-12
    return (1 - (gx * sx + gy * sy) / (n * mu)).clamp(0, 2)


def _shadow(surface, ex, ey, n_steps, tan_lo=math.tan(math.radians(10)), tan_hi=math.tan(math.radians(15))):
    """
    Ombre de vent (Paris et al. 2019, Sec. 4.3) aux centres des cellules : en partant de chaque
    cellule p, on remonte le vent (direction (ex, ey)) sur n_steps cellules et on garde l'angle
    max tan(a) = (f(q) - f(p)) / |p - q| ; ombre = interpolation linéaire entre 10° (0) et 15° (1).
    surface paddée (H+2, W+2), domaine périodique ; renvoie (H, W) dans [0, 1].
    """
    f = surface[1:-1, 1:-1]
    H, W = f.shape
    jj, ii = torch.meshgrid(torch.arange(H, device=f.device), torch.arange(W, device=f.device), indexing="ij")
    best = torch.full_like(f, -1e9)
    for s in range(1, n_steps + 1):
        qi = torch.round(ii - s * ex).long() % W
        qj = torch.round(jj - s * ey).long() % H
        best = torch.maximum(best, (f[qj, qi] - f) / s)
    return ((best - tan_lo) / (tan_hi - tan_lo)).clamp(0, 1)


def _saturate(Qs, a, dim, periodic):
    """
    Longueur de saturation (Sauermann et al. 2001, Andreotti et al. 2002) : le flux met une
    distance L_sat à rejoindre le flux saturé Q_s, Q + L_sat dQ/ds = Q_s le long du flux.
    Schéma amont sur l'axe de la composante : (1 + a) Q_i = Q_s,i + a Q_amont, a = L_sat / dx,
    résolu par itérations de Jacobi. Le flux amont n'est gardé que s'il va dans le même sens
    (un point de séparation repart de 0). Bords ouverts : flux amont = flux saturé.
    """
    a_max = float(a.max()) if torch.is_tensor(a) else a
    if periodic:                              # faces 0 et W identiques : on travaille sur 1..W
        Qs = Qs.narrow(dim, 1, Qs.shape[dim] - 1)
        if torch.is_tensor(a):
            a = a.narrow(dim, 1, a.shape[dim] - 1)
    n = Qs.shape[dim]
    pos = Qs > 0
    Q = Qs.clone()
    for _ in range(int(math.ceil(6 * (1 + a_max)))):
        if periodic:
            prev, nxt = torch.roll(Q, 1, dim), torch.roll(Q, -1, dim)
        else:
            prev = torch.cat([Qs.narrow(dim, 0, 1), Q.narrow(dim, 0, n - 1)], dim)
            nxt = torch.cat([Q.narrow(dim, 1, n - 1), Qs.narrow(dim, n - 1, 1)], dim)
        up = torch.where(pos, prev.clamp(min=0), nxt.clamp(max=0))
        Q = (Qs + a * up) / (1 + a)
    if periodic:
        Q = torch.cat([Q.narrow(dim, n - 1, 1), Q], dim)
    return Q


def _saturate_vector(Qsx, Qsy, a):
    """
    [--sat_vector] Longueur de saturation le long de la direction du flux (forme vectorielle de
    Q + L_sat dQ/ds = Q_s, s = abscisse le long du flux), au lieu de chaque composante le long de
    son axe (_saturate). Même schéma amont : (1 + a) Q = Q_s + a Q_amont, le point amont étant à
    une cellule en arrière le long de ê = Q_s / |Q_s| (interpolation bilinéaire). Le flux amont
    n'est gardé que s'il va dans le même sens (Q_amont . ê > 0), sinon il repart de 0. Hors du
    domaine : flux amont = flux saturé. Se réduit à _saturate quand le flux est aligné sur x.
    Qsx (H, W+1) faces x, Qsy (H+1, W) faces y ; a = L_sat / dx (scalaire).
    """
    F = torch.nn.functional
    H, W1 = Qsx.shape
    W = W1 - 1

    def qy_at_x(Qy):        # Qy aux faces x : moyenne des 4 faces y voisines (bords répliqués)
        p = F.pad(Qy[None, None], (1, 1, 0, 0), mode="replicate")[0, 0]          # (H+1, W+2)
        return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:])       # (H, W+1)

    def qx_at_y(Qx):        # Qx aux faces y
        p = F.pad(Qx[None, None], (0, 0, 1, 1), mode="replicate")[0, 0]          # (H+2, W+1)
        return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:])       # (H+1, W)

    def upstream_grid(ex, ey):
        n_r, n_c = ex.shape
        r = torch.arange(n_r, device=ex.device, dtype=ex.dtype)[:, None] - ey
        c = torch.arange(n_c, device=ex.device, dtype=ex.dtype)[None, :] - ex
        inside = (r >= 0) & (r <= n_r - 1) & (c >= 0) & (c <= n_c - 1)
        g = torch.stack([c / max(n_c - 1, 1) * 2 - 1, r / max(n_r - 1, 1) * 2 - 1], -1)[None]
        return g, inside

    def sample(f, g):
        return F.grid_sample(f[None, None], g, mode="bilinear", align_corners=True)[0, 0]

    # directions fixes, données par le flux saturé
    vx = torch.stack([Qsx, qy_at_x(Qsy)]); nx_ = vx.norm(dim=0) + 1e-20
    vy = torch.stack([qx_at_y(Qsx), Qsy]); ny_ = vy.norm(dim=0) + 1e-20
    exx, eyx = vx[0] / nx_, vx[1] / nx_
    exy, eyy = vy[0] / ny_, vy[1] / ny_
    gx, in_x = upstream_grid(exx, eyx)
    gy, in_y = upstream_grid(exy, eyy)
    Qx, Qy = Qsx.clone(), Qsy.clone()
    for _ in range(int(math.ceil(6 * (1 + a)))):
        Qyx, Qxy = qy_at_x(Qy), qx_at_y(Qx)
        ux, uyx = sample(Qx, gx), sample(Qyx, gx)              # flux amont vu des faces x
        uxy, uy = sample(Qxy, gy), sample(Qy, gy)              # flux amont vu des faces y
        keep_x = in_x & (ux * exx + uyx * eyx > 0)
        keep_y = in_y & (uxy * exy + uy * eyy > 0)
        up_x = torch.where(in_x, torch.where(keep_x, ux, torch.zeros_like(ux)), Qsx)
        up_y = torch.where(in_y, torch.where(keep_y, uy, torch.zeros_like(uy)), Qsy)
        Qx = (Qsx + a * up_x) / (1 + a)
        Qy = (Qsy + a * up_y) / (1 + a)
    return Qx, Qy


# --flux_corr : correction turbulente du flux tirée de Stable Fluids (simulation_stable_fluids.py --flux_stats).
# FLUX_CORR = (dq, qa, check_path) avec dq = <q(w)> - q(<w>) et qa = q(<w>), (2, H, W) aux centres, q = |w|^2 w.
# Au premier appel : c = moindres carrés de Q_paper (faces x) sur qa (faces x), puis Q += c * dq (faces), fixe ensuite.
FLUX_CORR = None
_corr_faces = None


def _to_faces(a):
    """(2, H, W) aux centres -> (H, W+1) faces x, (H+1, W) faces y (bords répliqués)."""
    ax = torch.nn.functional.pad(a[0][None, None], (1, 1, 0, 0), mode="replicate")[0, 0]
    ay = torch.nn.functional.pad(a[1][None, None], (0, 0, 1, 1), mode="replicate")[0, 0]
    return 0.5 * (ax[:, :-1] + ax[:, 1:]), 0.5 * (ay[:-1] + ay[1:])


def _apply_flux_corr(Qx, Qy):
    global _corr_faces
    if _corr_faces is None:
        dq, qa, check_path = FLUX_CORR
        qax, qay = _to_faces(qa)
        dqx, dqy = _to_faces(dq)
        mask = Qx != 0
        c = ((Qx * qax)[mask].sum() / ((qax * qax)[mask].sum() + 1e-30)).item()
        r = torch.corrcoef(torch.stack([Qx[mask], qax[mask]]))[0, 1].item()
        print(f"  [flux_corr] c = {c:.4e}  corr(Q_paper, q(<w>)) = {r:.3f}")
        # correction ancrée sur la cible : au premier appel Q + corr = c * <q(w)> (carte B) exactement,
        # ensuite Q(t) + corr suit les changements du vent LoRA
        _corr_faces = (c * (qax + dqx) - Qx, c * (qay + dqy) - Qy)
        dqx, dqy = _corr_faces[0] / c, _corr_faces[1] / c
        if check_path:
            def div(fx, fy): return (fx[:, 1:] - fx[:, :-1]) + (fy[1:] - fy[:-1])
            torch.save({"c": c, "r": r, "dep_paper": -div(Qx, Qy).cpu(),
                        "dep_corr": -div(Qx + c * dqx, Qy + c * dqy).cpu(),
                        "dep_A": -div(c * qax, c * qay).cpu(),
                        "dep_B": -div(c * (qax + dqx), c * (qay + dqy)).cpu()}, check_path)
    return Qx + _corr_faces[0], Qy + _corr_faces[1]


def erosion_deposition(sand_heights, wind2D, dt_salt, v_real, m, surface, periodic=False, slope_mu=0.0,
                       slope_vector=False, shadow_cells=0, outflow_x=False, sat_cells=0.0, ustar_t=0.0,
                       sat_vector=False):
    """
    sand_heights, surface : paddés (H+2, W+2).
    Renvoie (sand_heights (H, W), div Q, out_xplus (H,)) où out_xplus est la hauteur
    de sable sortie par la face x+ sur chaque ligne y pendant ce pas (pour le recyclage).
    Même pas de temps effectif que legacy : dh = - dt_salt * m * div Q.
    periodic : domaine torique (fantômes de sand_heights repliés en x et en y) :
    on impose Q(x-) = Q(x+) et Q(y-) = Q(y+), le sable qui sort d'un côté entre
    de l'autre sans perte ; out_xplus est alors 0 (rien à recycler à la main).
    slope_mu > 0 : correction de pente par la gravité (voir _gravity_factor), pente de `surface`.
    outflow_x (avec periodic) : le sable qui sort par x+ (ou x-) quitte le domaine au lieu de
    rentrer de l'autre côté ; rien n'entre en x (dune isolée, comme dans la thèse). y reste
    périodique. out_xplus renvoie alors le sable perdu par ligne (x+ et x-).
    ustar_t > 0 : seuil de mise en mouvement (forme d'Owen 1964) : Q = k_s |u*|^2 u* (1 - u*_t^2/|u*|^2),
    nul si |u*| < u*_t ; même unité que u* (u_t * v_real / 20).
    sat_cells > 0 : longueur de saturation en cellules (voir _saturate), appliquée au flux
    saturé avant la limitation Eq. 5. Peut être un champ (H, W) aux centres des cellules.
    """
    (sx_x, sy_x, sz_x), (sx_y, sy_y, sz_y) = _shear_at_faces(wind2D, surface, v_real)

    # Eq. 2 : Q = k_s |u*|^2 u*  (composante horizontale sur chaque face)
    Qx = K_S * (sx_x ** 2 + sy_x ** 2 + sz_x ** 2) * sx_x      # (H, W+1)
    Qy = K_S * (sx_y ** 2 + sy_y ** 2 + sz_y ** 2) * sy_y      # (H+1, W)
    if FLUX_CORR is not None:
        Qx, Qy = _apply_flux_corr(Qx, Qy)
    if ustar_t > 0:
        Qx = Qx * (1 - ustar_t ** 2 / (sx_x ** 2 + sy_x ** 2 + sz_x ** 2 + 1e-12)).clamp(min=0)
        Qy = Qy * (1 - ustar_t ** 2 / (sx_y ** 2 + sy_y ** 2 + sz_y ** 2 + 1e-12)).clamp(min=0)
    if ustar_t > 0 and not hasattr(erosion_deposition, "_ustar_logged"):
        erosion_deposition._ustar_logged = True
        print(f"  [transport] |u*| médian (faces x) = {torch.sqrt(sx_x ** 2 + sy_x ** 2 + sz_x ** 2).median().item():.4f}")
    if slope_mu > 0:
        (gx_x, gy_x), (gx_y, gy_y) = _slope_at_faces(surface)
        if slope_vector:
            # forme vectorielle isotrope : Q = q0 (e - grad h / mu), q0 = k_s |u*|^2 |u*_h|
            # (le sable est aussi dévié vers le bas des pentes latérales -> amortit les crêtes
            #  orientées dans le sens du vent ; le long du vent identique à _gravity_factor)
            qx0 = K_S * (sx_x ** 2 + sy_x ** 2 + sz_x ** 2) * torch.sqrt(sx_x ** 2 + sy_x ** 2)
            qy0 = K_S * (sx_y ** 2 + sy_y ** 2 + sz_y ** 2) * torch.sqrt(sx_y ** 2 + sy_y ** 2)
            Qx = Qx - qx0 * gx_x / slope_mu
            Qy = Qy - qy0 * gy_y / slope_mu
        else:
            Qx = Qx * _gravity_factor(sx_x, sy_x, gx_x, gy_x, slope_mu)
            Qy = Qy * _gravity_factor(sx_y, sy_y, gx_y, gy_y, slope_mu)
    if shadow_cells > 0:
        # ombre de vent : pas d'érosion depuis une cellule à l'abri -> flux sortant multiplié par (1 - ombre)
        ex = 0.5 * (sx_x[:, :-1] + sx_x[:, 1:])
        ey = 0.5 * (sy_y[:-1] + sy_y[1:])
        nrm = torch.sqrt(ex ** 2 + ey ** 2) + 1e-12
        S = 1 - _shadow(surface, ex / nrm, ey / nrm, shadow_cells)          # (H, W), 1 = pas d'ombre
        Sx = torch.cat([S[:, -1:], S, S[:, :1]], dim=1)                    # cellules -1..W (périodique)
        Sy = torch.cat([S[-1:], S, S[:1]], dim=0)
        Qx = Qx * torch.where(Qx > 0, Sx[:, :-1], Sx[:, 1:])
        Qy = Qy * torch.where(Qy > 0, Sy[:-1], Sy[1:])
    if torch.is_tensor(sat_cells) or sat_cells > 0:
        a_x, a_y = sat_cells, sat_cells
        if torch.is_tensor(sat_cells):          # champ aux centres -> faces (moyenne des 2 voisins)
            ap = torch.nn.functional.pad(sat_cells[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            a_x = 0.5 * (ap[1:-1, :-1] + ap[1:-1, 1:])
            a_y = 0.5 * (ap[:-1, 1:-1] + ap[1:, 1:-1])
        if sat_vector and not periodic and not torch.is_tensor(sat_cells):
            Qx, Qy = _saturate_vector(Qx, Qy, float(sat_cells))      # [--sat_vector] le long du flux
        else:
            Qx = _saturate(Qx, a_x, 1, periodic)
            Qy = _saturate(Qy, a_y, 0, periodic)
    if periodic:
        Qx = torch.cat([Qx[:, -1:], Qx[:, 1:]], dim=1)
        Qy = torch.cat([Qy[-1:], Qy[1:]], dim=0)
        if outflow_x:
            # même face physique vue des deux côtés : seule la sortie est gardée de chaque côté
            Qx = torch.cat([Qx[:, :1].clamp(max=0), Qx[:, 1:-1], Qx[:, -1:].clamp(min=0)], dim=1)

    # Eq. 5 : Q_max = h_up dx / (dt N_up), clamp(Q, -Q_max, Q_max)
    dt_eff = dt_salt * m
    h_p = sand_heights
    N = ((Qx[:, 1:] > 0).to(Qx.dtype) + (Qx[:, :-1] < 0).to(Qx.dtype)
         + (Qy[1:, :] > 0).to(Qx.dtype) + (Qy[:-1, :] < 0).to(Qx.dtype)).clamp(min=1)
    Qmax_p = h_p / dt_eff                                       # fantômes : N = 1
    Qmax_p = Qmax_p.clone()
    Qmax_p[1:-1, 1:-1] = h_p[1:-1, 1:-1] / (dt_eff * N)
    if periodic:
        # fantômes = cellules réelles d'en face, avec leur N
        Qmax_p[1:-1, 0], Qmax_p[1:-1, -1] = Qmax_p[1:-1, -2], Qmax_p[1:-1, 1]
        Qmax_p[0, :], Qmax_p[-1, :] = Qmax_p[-2, :], Qmax_p[1, :]

    up_x = torch.where(Qx > 0, Qmax_p[1:-1, :-1], Qmax_p[1:-1, 1:])
    up_y = torch.where(Qy > 0, Qmax_p[:-1, 1:-1], Qmax_p[1:, 1:-1])
    Qx = torch.maximum(torch.minimum(Qx, up_x), -up_x)
    Qy = torch.maximum(torch.minimum(Qy, up_y), -up_y)

    # Eq. 1 : conservation de la masse
    divQ = (Qx[:, 1:] - Qx[:, :-1]) + (Qy[1:, :] - Qy[:-1, :])
    new_h = (h_p[1:-1, 1:-1] - dt_eff * divQ).clamp(0)
    out_xplus = dt_eff * Qx[:, -1].clamp(min=0)               # sable sorti par x+, par ligne
    if periodic and outflow_x:
        out_xplus = out_xplus - dt_eff * Qx[:, 0].clamp(max=0)  # + sorti par x-, perdu
    elif periodic:
        out_xplus = torch.zeros_like(out_xplus)                # déjà rentré par x-
    return new_h, divQ, out_xplus
