# -*- coding: utf-8 -*-
"""
Grille déformée (terrain-following) pour le vent — thèse Sec. 5.2.3.

La grille est régulière en (x, y) et chaque colonne est étirée entre la
surface du terrain h(x, y) et un plafond horizontal fixe `top` :

    z(k, y, x) = h(x, y) + (k / nz) * (top - h(x, y)),    k = 0..nz

Les hauteurs z sont stockées aux coins des cellules (Fig. 5.5). Les vitesses
(composantes cartésiennes u, v, w) sont sur une grille décalée :
    u : faces normales à x   -> (nz,   ny,   nx+1)
    v : faces normales à y   -> (nz,   ny+1, nx  )
    w : faces sigma (k)      -> (nz+1, ny,   nx  )
On garde le rangement de windblown_sand : vel = (3, nz+1, ny+1, nx+1),
les cases en trop sont ignorées.

Dérivées totales le long de la grille (Eq. 5.13), avec dx = dy = 1 :
    du/dx = Δu/Δx - du/dz * Δz/Δx
    du/dy = Δu/Δy - du/dz * Δz/Δy
    du/dz = Δu/Δz
où du/dz est interpolé au point de la différence horizontale (Fig. 5.5).

Advection (Eq. 5.9) : même schéma semi-lagrangien que la version régulière,
    u.grad(u) ≈ (vel - advect(vel)) / dt, trajectoires remontées en (x, y, z).

Conditions aux limites (thèse p. 71, wind_bc="inflow") :
    x-  : Dirichlet (vent entrant U, 0, 0)
    z+  : Dirichlet (U, 0, 0)
    sol : vitesse nulle (adhérence)
    x+, y-, y+ : libres (Neumann)
"""

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _first(a, dim):
    return a.narrow(dim, 0, 1)


def _last(a, dim):
    return a.narrow(dim, a.shape[dim] - 1, 1)


def _avg(a, dim):
    """Moyenne de deux voisins le long de dim (n -> n-1)."""
    n = a.shape[dim]
    return 0.5 * (a.narrow(dim, 0, n - 1) + a.narrow(dim, 1, n - 1))


def _mid_to_points(m, dim):
    """Valeurs aux milieux (n-1) -> valeurs aux points (n), bords répliqués."""
    m = torch.cat([_first(m, dim), m, _last(m, dim)], dim)
    return _avg(m, dim)


def _ddz_points(A, Z):
    """du/dz aux points de A, le long des colonnes (dim 0)."""
    return _mid_to_points(torch.diff(A, dim=0) / torch.diff(Z, dim=0), 0)


def _dh_mid(A, Z, Az, dim):
    """
    Dérivée horizontale (dim = 2 pour x, 1 pour y) aux milieux, Eq. 5.13 :
        du/dx = Δu - du/dz * Δz      (Δx = 1)
    """
    return torch.diff(A, dim=dim) - _avg(Az, dim) * torch.diff(Z, dim=dim)


def _interp3(A, k, j, i):
    """Interpolation trilinéaire de A (K, J, I) en indices continus, bornés au tableau."""
    def split(c, n):
        c = c.clamp(0, n - 1)
        c0 = c.floor().long().clamp(max=n - 2)
        return c0, c - c0
    k0, fk = split(k, A.shape[0])
    j0, fj = split(j, A.shape[1])
    i0, fi = split(i, A.shape[2])
    out = 0.0
    for dk, wk in ((0, 1 - fk), (1, fk)):
        for dj, wj in ((0, 1 - fj), (1, fj)):
            for di, wi in ((0, 1 - fi), (1, fi)):
                out = out + wk * wj * wi * A[k0 + dk, j0 + dj, i0 + di]
    return out


def _pad_Z(Z, periodic_x=None, periodic_y=None):
    """Positions des fantômes : répliquées en x, y ; extrapolées linéairement en z.
    periodic_x = "face" (u : faces 0 et nx confondues) ou "cell" (v, w) : fantômes x repliés.
    periodic_y = "face" (v) ou "cell" (u, w) : fantômes y repliés."""
    if periodic_x == "face":
        Z = torch.cat([Z[..., -2:-1], Z, Z[..., 1:2]], 2)
    elif periodic_x == "cell":
        Z = torch.cat([Z[..., -1:], Z, Z[..., :1]], 2)
    else:
        Z = torch.cat([_first(Z, 2), Z, _last(Z, 2)], 2)
    if periodic_y == "face":
        Z = torch.cat([Z[:, -2:-1], Z, Z[:, 1:2]], 1)
    elif periodic_y == "cell":
        Z = torch.cat([Z[:, -1:], Z, Z[:, :1]], 1)
    else:
        Z = torch.cat([_first(Z, 1), Z, _last(Z, 1)], 1)
    Z = torch.cat([2 * Z[:1] - Z[1:2], Z, 2 * Z[-1:] - Z[-2:-1]], 0)
    return Z


# ---------------------------------------------------------------------------
# Grille
# ---------------------------------------------------------------------------
class SigmaGrid:

    def __init__(self, heights, res_z, top, inflow_speed, wind_bc="inflow", stretch=1.0):
        """
        heights : (ny, nx) hauteur totale (sol + sable) aux centres des cellules
        res_z   : nombre de couches nz
        top     : altitude du plafond (horizontal)
        wind_bc : "inflow"  = vent imposé en x- (uniforme U) et au plafond (thèse)
                  "profile" = vent imposé en x- avec un profil linéaire, 0 au sable et U au
                              plafond (u = U * sigma), et au plafond
                  "top"     = vent imposé seulement au plafond, x- libre comme x+
                  "periodic" = vent imposé seulement au plafond (entraînement par le haut), domaine
                              périodique en x (face x+ = face x-) : cohérent avec --sand_inflow periodic
        stretch : [option, 1 = couches régulières] couches géométriques, chaque couche `stretch` fois
                  plus épaisse que celle du dessous : sigma_k = (r^k - 1) / (r^nz - 1). À utiliser
                  avec volume_weight (sinon l'énergie sur-pondère les couches fines).
        """
        if heights.max().item() >= top:
            raise ValueError(f"terrain ({heights.max().item():.2f}) au-dessus du plafond ({top})")
        self.periodic_x = wind_bc in ("periodic", "periodic_xy")
        self.periodic_y = wind_bc == "periodic_xy"
        if wind_bc not in ("inflow", "profile", "top", "periodic", "periodic_xy"):
            raise ValueError(f"wind_bc inconnu : {wind_bc}")

        self.nz = res_z
        self.stretch = float(stretch)
        self.ny, self.nx = heights.shape
        dev, dt_ = heights.device, heights.dtype
        if self.stretch != 1.0:
            r = self.stretch
            s_nodes = (r ** torch.arange(res_z + 1, device=dev, dtype=dt_) - 1) / (r ** res_z - 1)
        else:
            s_nodes = torch.linspace(0, 1, res_z + 1, device=dev, dtype=dt_)
        self.s_nodes = s_nodes
        self.top = top
        self.U = inflow_speed
        # u imposé sur la face x- (None = libre) ; couche k de u à sigma = (k + 1/2) / nz
        sigma_u = (torch.arange(res_z, device=heights.device, dtype=heights.dtype) + 0.5) / res_z
        if self.stretch != 1.0:
            sigma_u = 0.5 * (s_nodes[:-1] + s_nodes[1:])
        if wind_bc == "inflow":
            self.u_in = torch.full((res_z, 1, 1), inflow_speed, device=heights.device, dtype=heights.dtype)
        elif wind_bc == "profile":
            self.u_in = (inflow_speed * sigma_u)[:, None, None]
        else:
            self.u_in = None
        self.inflow = self.u_in is not None
        self.wind_bc = wind_bc
        self._sigma_u = sigma_u
        self.sin_a = 0.0                      # set_angle : direction du vent entrant (0 = selon x)

        # hauteurs aux coins (moyenne des 4 cellules voisines)
        hp = F.pad(heights[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        if self.periodic_x:
            hp[:, 0], hp[:, -1] = hp[:, -2], hp[:, 1]                  # coins x repliés
        if self.periodic_y:
            hp[0, :], hp[-1, :] = hp[-2, :], hp[1, :]                  # coins y repliés
        hp = hp
        h_nodes = 0.25 * (hp[:-1, :-1] + hp[1:, :-1] + hp[:-1, 1:] + hp[1:, 1:])
        s = s_nodes[:, None, None]
        self.h_nodes = h_nodes                                         # (ny+1, nx+1)
        self.Zn = h_nodes + s * (top - h_nodes)                       # (nz+1, ny+1, nx+1)

        Zn = self.Zn
        Zu = 0.25 * (Zn[:-1, :-1] + Zn[1:, :-1] + Zn[:-1, 1:] + Zn[1:, 1:])               # (nz, ny, nx+1)
        Zv = 0.25 * (Zn[:-1, :, :-1] + Zn[1:, :, :-1] + Zn[:-1, :, 1:] + Zn[1:, :, 1:])   # (nz, ny+1, nx)
        Zw = 0.25 * (Zn[:, :-1, :-1] + Zn[:, 1:, :-1] + Zn[:, :-1, 1:] + Zn[:, 1:, 1:])   # (nz+1, ny, nx)
        self.Zw = Zw
        self.Zc = _avg(Zw, 0)                                          # centres (nz, ny, nx)

        px, py = self.periodic_x, self.periodic_y
        self.Zu_p = _pad_Z(Zu, "face" if px else None, "cell" if py else None)
        self.Zv_p = _pad_Z(Zv, "cell" if px else None, "face" if py else None)
        self.Zw_p = _pad_Z(Zw, "cell" if px else None, "cell" if py else None)
        if self.stretch != 1.0:
            # fantômes de u, v : miroir exact autour du sol et du plafond (l'extrapolation linéaire
            # ne l'est que pour des couches régulières) ; w (faces) : l'extrapolation est déjà le miroir
            for name in ("Zu_p", "Zv_p"):
                Z = getattr(self, name).clone()
                Z[0] = 2 * self._ground_below(Z) - Z[1]
                Z[-1] = 2 * top - Z[-2]
                setattr(self, name, Z)

        # épaisseur locale des couches aux points (pour la pondération par volume)
        self.Tu_p = _mid_to_points(torch.diff(self.Zu_p, dim=0), 0)
        self.Tv_p = _mid_to_points(torch.diff(self.Zv_p, dim=0), 0)
        self.Tw_p = _mid_to_points(torch.diff(self.Zw_p, dim=0), 0)

        # positions physiques (x, y, z) des points réels de chaque composante
        def xy(nyp, nxp, oy, ox):
            y = torch.arange(nyp, device=heights.device, dtype=heights.dtype)[:, None] + oy
            x = torch.arange(nxp, device=heights.device, dtype=heights.dtype)[None, :] + ox
            return x.expand(nyp, nxp), y.expand(nyp, nxp)
        nz, ny, nx = self.nz, self.ny, self.nx
        self.P = {
            "u": (*xy(ny, nx + 1, 0.5, 0.0), Zu),
            "v": (*xy(ny + 1, nx, 0.0, 0.5), Zv),
            "w": (*xy(ny, nx, 0.5, 0.5), Zw),
        }

    def _ground_below(self, Z_p, faces=False):
        """[stretch] Altitude du sol sous chaque colonne d'un tableau Z paddé (centres u, v ou faces w)."""
        if faces:
            return Z_p[1]
        sc0 = self._sigma_u[0]
        return (Z_p[1] - sc0 * self.top) / (1 - sc0)

    def _p_of_sigma(self, sig, faces):
        """[stretch] Indice paddé continu (fantôme = 0) du point de coordonnée sigma, linéaire en
        sigma (donc en z) entre deux points : centres (u, v) ou faces (w), fantômes miroirs."""
        s = self.s_nodes
        if faces:
            sp = torch.cat([-s[1:2], s, 2 - s[-2:-1]])
        else:
            c = self._sigma_u
            sp = torch.cat([-c[:1], c, 2 - c[-1:]])
        sig = sig.clamp(sp[0].item(), sp[-1].item())
        i = (torch.searchsorted(sp, sig.contiguous()) - 1).clamp(0, len(sp) - 2)
        return i.to(sig.dtype) + (sig - sp[i]) / (sp[i + 1] - sp[i])

    # -----------------------------------------------------------------------
    # Champs
    # -----------------------------------------------------------------------
    def zeros(self, device=None, dtype=None):
        return torch.zeros((3, self.nz + 1, self.ny + 1, self.nx + 1),
                           device=device or self.Zn.device, dtype=dtype or self.Zn.dtype)

    def linear_profile(self):
        """Vent initial u = U * sigma (0 au sable, U au plafond), v = w = 0 : équilibre sur sol plat."""
        vel = self.zeros()
        vel[0, :self.nz] = self.U * self._sigma_u[:, None, None]
        return vel

    def set_angle(self, theta):
        """
        Option (désactivée par défaut, wind_bc inflow/profile) : vent entrant tourné de theta (rad)
        dans le plan horizontal, vers y+ si theta > 0 : en x- u = u_in cos theta, v = u_in sin theta,
        au plafond (U cos theta, U sin theta). Les bords y restent libres.
        """
        self.cos_a, self.sin_a = math.cos(theta), math.sin(theta)

    def unpack(self, vel):
        """vel (3, nz+1, ny+1, nx+1) -> u, v, w avec les valeurs imposées aux bords."""
        nz, ny, nx = self.nz, self.ny, self.nx
        u = vel[0, :nz, :ny, :]
        if self.periodic_x:
            u = torch.cat([u[..., :-1], u[..., :1]], -1)                      # face x+ = face x-
        elif self.inflow:
            u_in = self.u_in * self.cos_a if self.sin_a else self.u_in
            u = torch.cat([u_in.expand_as(u[..., :1]), u[..., 1:]], -1)  # x- : vent entrant
        v = vel[1, :nz, :, :nx]
        if self.periodic_y:
            v = torch.cat([v[:, :-1], v[:, :1]], 1)                          # face y+ = face y-
        w = vel[2, :, :ny, :nx]
        w = torch.cat([torch.zeros_like(w[:1]), w[1:-1], torch.zeros_like(w[:1])], 0)  # sol et plafond
        return u, v, w

    def pad(self, u, v, w):
        """Ajoute une couche de fantômes dans chaque direction (ordre x, y, z)."""
        U = self.U
        # x- : vent imposé (inflow) ou libre comme x+ (top)
        if self.periodic_x:
            # fantômes x repliés : u (faces, 0 et nx confondues), v et w (centres)
            u = torch.cat([u[..., -2:-1], u, u[..., 1:2]], 2)
            v = torch.cat([v[..., -1:], v, v[..., :1]], 2)
            w = torch.cat([w[..., -1:], w, w[..., :1]], 2)
            if self.periodic_y:
                u = torch.cat([u[:, -1:], u, u[:, :1]], 1)
                v = torch.cat([v[:, -2:-1], v, v[:, 1:2]], 1)
                w = torch.cat([w[:, -1:], w, w[:, :1]], 1)
            else:
                u = torch.cat([u[:, :1], u, u[:, -1:]], 1)
                v = torch.cat([v[:, :1], v, v[:, -1:]], 1)
                w = torch.cat([w[:, :1], w, w[:, -1:]], 1)
            u = torch.cat([-u[:1], u, 2 * U - u[-1:]], 0)
            v = torch.cat([-v[:1], v, -v[-1:]], 0)
            w = torch.cat([-w[1:2], w, -w[-2:-1]], 0)
            return u, v, w
        u_xm = self.u_in.expand_as(u[..., :1]) if self.inflow else u[..., :1]
        v_xm = -v[..., :1] if self.inflow else v[..., :1]
        if self.inflow and self.sin_a:
            # vent entrant tourné (set_angle) : v imposé en x- (fantôme miroir autour de u_in sin a)
            u_xm = u_xm * self.cos_a
            v_xm = 2 * self.u_in * self.sin_a - v[..., :1]
        w_xm = -w[..., :1] if self.inflow else w[..., :1]
        # u : x- (voir ci-dessus), x+ libre | y libre | sol miroir (0 au sol), plafond miroir (U)
        u = torch.cat([u_xm, u, u[..., -1:]], 2)
        u = torch.cat([u[:, :1], u, u[:, -1:]], 1)
        U_top, V_top = (U * self.cos_a, U * self.sin_a) if self.sin_a else (U, 0.0)
        u = torch.cat([-u[:1], u, 2 * U_top - u[-1:]], 0)
        # v : x- (voir ci-dessus), x+ libre | y libre | sol miroir (0), plafond miroir (0 ou U sin a)
        v = torch.cat([v_xm, v, v[..., -1:]], 2)
        v = torch.cat([v[:, :1], v, v[:, -1:]], 1)
        v = torch.cat([-v[:1], v, 2 * V_top - v[-1:]], 0)
        # w : x- (voir ci-dessus), x+ libre | y libre | w = 0 sur les faces sol/plafond, fantômes antisymétriques
        w = torch.cat([w_xm, w, w[..., -1:]], 2)
        w = torch.cat([w[:, :1], w, w[:, -1:]], 1)
        w = torch.cat([-w[1:2], w, -w[-2:-1]], 0)
        return u, v, w

    def fields(self, vel):
        return self.pad(*self.unpack(vel))

    # -----------------------------------------------------------------------
    # Énergie (Eq. 5.7, 5.8) sur grille déformée
    # -----------------------------------------------------------------------
    def set_mixing_length(self, z0, l_ref, z_ref=None):
        """
        Option (désactivée par défaut) : viscosité turbulente de longueur de mélange,
        nu(d) = nu * (d + z0) / l_ref, d = hauteur au-dessus du sable (mêmes unités que Z).
        L'équilibre d/dz(nu du/dz) = 0 donne alors un profil logarithmique u ~ ln((d + z0)/z0)
        au lieu du profil linéaire (Couette) de la viscosité constante.
        """
        self.mix_z0, self.mix_lref = z0, l_ref
        self.mix_zref = z_ref   # None : d = hauteur au-dessus de la surface locale ; sinon d = Z - z_ref
        if self.inflow and self.wind_bc == "profile":
            # entrée x- : profil log d'équilibre au lieu du profil linéaire
            H = self.top - self.h_nodes[:, 0].mean()
            self.u_in = self._log_u(self._sigma_u * H, H)[:, None, None]

    def _log_u(self, d, H):
        """Profil d'équilibre de la longueur de mélange : u = U ln((d+z0)/z0) / ln((H+z0)/z0)."""
        z0 = self.mix_z0
        return self.U * torch.log((d + z0) / z0) / torch.log((torch.as_tensor(H, dtype=d.dtype) + z0) / z0)

    def log_profile(self):
        """Vent initial (option longueur de mélange) : profil log d'équilibre colonne par colonne."""
        vel = self.zeros()
        Zu = self.P["u"][2]                                           # (nz, ny, nx+1)
        hu = Zu[0] - 0.5 * (Zu[1] - Zu[0])                            # sol sous chaque face u
        if self.stretch != 1.0:
            hu = (Zu[0] - self._sigma_u[0] * self.top) / (1 - self._sigma_u[0])
        H = self.top - hu
        vel[0, :self.nz, :self.ny, :] = self._log_u((Zu - hu).clamp(min=0), H)
        return vel

    def _nu_weight(self, Dmid):
        return (Dmid.clamp(min=0) + self.mix_z0) / self.mix_lref

    def set_wall_distance(self, ground):
        """
        Option (désactivée par défaut, avec set_mixing_length) : la distance d de nu(d) devient la
        distance à la paroi la plus proche, sol ou bâtiment, au lieu de la hauteur au-dessus de la
        colonne : d = min(Z - sol, sqrt(dh^2 + max(Z - H_b, 0)^2)), dh = distance horizontale au
        bâtiment le plus proche, H_b sa hauteur. ground (ny, nx) : sol non érodable (0 hors bâtiments).
        Sans bâtiment, rien ne change.
        """
        import numpy as np
        from scipy.ndimage import distance_transform_edt
        g = ground.detach().cpu().numpy()
        solid = g > 0
        self.wall = None
        if not solid.any():
            return
        f = 2                                                        # grille 2x plus fine
        sf = np.repeat(np.repeat(solid, f, 0), f, 1)
        gf = np.repeat(np.repeat(g, f, 0), f, 1)
        dist, (iy, ix) = distance_transform_edt(~sf, return_indices=True)
        dist = np.maximum(dist - 0.5, 0) / f                          # au bord du bâtiment, en cellules
        dh = torch.as_tensor(dist, dtype=self.Zn.dtype, device=self.Zn.device)
        hb = torch.as_tensor(gf[iy, ix], dtype=self.Zn.dtype, device=self.Zn.device)
        ny, nx = g.shape

        def sample(nyp, nxp, oy, ox, ny_real, nx_real):
            # points paddés : indice p -> point réel p - 1 (fantômes = bord), position + décalage
            y = (torch.arange(nyp, device=dh.device) - 1).clamp(0, ny_real - 1).to(dh.dtype) + oy
            x = (torch.arange(nxp, device=dh.device) - 1).clamp(0, nx_real - 1).to(dh.dtype) + ox
            fy = (y * f).long().clamp(0, f * ny - 1)[:, None]
            fx = (x * f).long().clamp(0, f * nx - 1)[None, :]
            return dh[fy, fx], hb[fy, fx]

        self.wall = {
            "u": sample(self.Zu_p.shape[1], self.Zu_p.shape[2], 0.5, 0.0, ny, nx + 1),
            "v": sample(self.Zv_p.shape[1], self.Zv_p.shape[2], 0.0, 0.5, ny + 1, nx),
            "w": sample(self.Zw_p.shape[1], self.Zw_p.shape[2], 0.5, 0.5, ny, nx),
        }

    def _visc_component(self, A, Z, T, real_z_only, volume_weight, comp=None):
        Az = _ddz_points(A, Z)

        sx = (slice(1, -1), slice(1, -1), slice(None))
        dx = _dh_mid(A[sx], Z[sx], Az[sx], 2)

        sy = (slice(1, -1), slice(None), slice(1, -1))
        dy = _dh_mid(A[sy], Z[sy], Az[sy], 1)

        sz = (slice(1, -1) if real_z_only else slice(None), slice(1, -1), slice(1, -1))
        dZ = torch.diff(Z[sz], dim=0)
        dz = torch.diff(A[sz], dim=0) / dZ

        if getattr(self, "mix_z0", None) is not None:
            # hauteur au-dessus du sable : u, v à (k+1/2)T (real_z_only=False), w à kT (True)
            ground = Z[1:2] if real_z_only else Z[1:2] - 0.5 * (Z[2:3] - Z[1:2])
            if self.stretch != 1.0:
                ground = self._ground_below(Z, faces=real_z_only)[None]
            D = Z - ground if getattr(self, "mix_zref", None) is None else Z - self.mix_zref
            if getattr(self, "wall", None) is not None and comp is not None:
                dh, hb = self.wall[comp]
                D = torch.minimum(D, torch.sqrt(dh ** 2 + (Z - hb).clamp(min=0) ** 2))
            wx = self._nu_weight(_avg(D[sx], 2))
            wy = self._nu_weight(_avg(D[sy], 1))
            wz = self._nu_weight(_avg(D[sz], 0))
            if not volume_weight:
                return (wx * dx.pow(2)).sum() + (wy * dy.pow(2)).sum() + (wz * dz.pow(2)).sum()
            return ((wx * dx.pow(2) * _avg(T[sx], 2)).sum()
                    + (wy * dy.pow(2) * _avg(T[sy], 1)).sum()
                    + (wz * dz.pow(2) * dZ).sum())

        if not volume_weight:
            return dx.pow(2).sum() + dy.pow(2).sum() + dz.pow(2).sum()
        return ((dx.pow(2) * _avg(T[sx], 2)).sum()
                + (dy.pow(2) * _avg(T[sy], 1)).sum()
                + (dz.pow(2) * dZ).sum())

    def divergence(self, u_p, v_p, w_p):
        """div u aux centres des cellules (nz, ny, nx), dérivées de l'Eq. 5.13."""
        r = (slice(1, -1),) * 3
        Azu = _ddz_points(u_p, self.Zu_p)[r]
        Azv = _ddz_points(v_p, self.Zv_p)[r]
        dudx = _dh_mid(u_p[r], self.Zu_p[r], Azu, 2)
        dvdy = _dh_mid(v_p[r], self.Zv_p[r], Azv, 1)
        dwdz = torch.diff(w_p[r], dim=0) / torch.diff(self.Zw, dim=0)
        return dudx + dvdy + dwdz

    def energy(self, u_p, v_p, w_p, nu, lambda_p, volume_weight=False):
        """E_visc + E_press (l'advection est ajoutée comme gradient)."""
        E_V = (self._visc_component(u_p, self.Zu_p, self.Tu_p, False, volume_weight, "u")
               + self._visc_component(v_p, self.Zv_p, self.Tv_p, False, volume_weight, "v")
               + self._visc_component(w_p, self.Zw_p, self.Tw_p, True, volume_weight, "w"))
        E_V = (nu / 2.0) * E_V

        div = self.divergence(u_p, v_p, w_p)
        if volume_weight:
            E_P = lambda_p * (div.pow(2) * torch.diff(self.Zw, dim=0)).sum()
        else:
            E_P = lambda_p * div.pow(2).sum()
        return E_V + E_P

    # -----------------------------------------------------------------------
    # Dérivées aux points (utilisées par l'auto-test de l'Eq. 5.13)
    # -----------------------------------------------------------------------
    def _grad_points(self, A, Z):
        """(dA/dx, dA/dy, dA/dz) aux points réels de A."""
        Az = _ddz_points(A, Z)
        sx = (slice(1, -1), slice(1, -1), slice(None))
        sy = (slice(1, -1), slice(None), slice(1, -1))
        r = (slice(1, -1),) * 3
        Ax = _avg(_dh_mid(A[sx], Z[sx], Az[sx], 2), 2)
        Ay = _avg(_dh_mid(A[sy], Z[sy], Az[sy], 1), 1)
        return Ax, Ay, Az[r]

    # -----------------------------------------------------------------------
    # Gradient d'advection (Eq. 5.9) : u . grad(u), semi-lagrangien
    # Même schéma que la version régulière (advect_mac_semi_lagrange) :
    #   dt = min(1, max|v|), remontée RK3,  u.grad(u) ≈ (vel - advect(vel)) / dt
    # La trajectoire est remontée en coordonnées physiques (x, y, z), puis
    # convertie en coordonnées de grille avec sigma = (z - h) / (top - h).
    # -----------------------------------------------------------------------
    # décalage (sigma, y, x) des points de chaque composante, en cellules
    _OFF = {"u": (0.5, 0.5, 0.0), "v": (0.5, 0.0, 0.5), "w": (0.0, 0.5, 0.5)}

    def _h_at(self, x, y):
        """Hauteur du terrain en (x, y), interpolée bilinéairement depuis les coins."""
        x = x.clamp(0, self.nx)
        y = y.clamp(0, self.ny)
        i0 = x.floor().long().clamp(max=self.nx - 1)
        j0 = y.floor().long().clamp(max=self.ny - 1)
        fx, fy = x - i0, y - j0
        h = self.h_nodes
        return ((1 - fy) * ((1 - fx) * h[j0, i0] + fx * h[j0, i0 + 1])
                + fy * ((1 - fx) * h[j0 + 1, i0] + fx * h[j0 + 1, i0 + 1]))

    def _sample(self, A_p, comp, x, y, z):
        """Valeur de la composante `comp` (champ paddé A_p) au point physique (x, y, z)."""
        oz, oy, ox = self._OFF[comp]
        h = self._h_at(x, y)
        if self.stretch == 1.0:
            k = (z - h) / (self.top - h) * self.nz
        else:
            p = self._p_of_sigma((z - h) / (self.top - h), faces=(oz == 0.0))
            return _interp3(A_p, p, y - oy + 1, x - ox + 1)
        return _interp3(A_p, k - oz + 1, y - oy + 1, x - ox + 1)

    def _vel_at(self, u_p, v_p, w_p, x, y, z):
        return (self._sample(u_p, "u", x, y, z),
                self._sample(v_p, "v", x, y, z),
                self._sample(w_p, "w", x, y, z))

    def _advection_terms(self, u_p, v_p, w_p):
        """(vel - advect(vel)) / dt aux points réels de u, v, w."""
        dt = min(1.0, max(u_p.abs().max().item(), v_p.abs().max().item(), w_p.abs().max().item()))
        r = (slice(1, -1),) * 3
        out = []
        for A_p, comp in ((u_p, "u"), (v_p, "v"), (w_p, "w")):
            x, y, z = self.P[comp]
            x, y = x.expand_as(z), y.expand_as(z)
            k1 = self._vel_at(u_p, v_p, w_p, x, y, z)
            k2 = self._vel_at(u_p, v_p, w_p, *(c - 0.5 * dt * a for c, a in zip((x, y, z), k1)))
            k3 = self._vel_at(u_p, v_p, w_p, *(c - 0.75 * dt * b for c, b in zip((x, y, z), k2)))
            back = [c - dt * (2.0 / 9.0 * a + 3.0 / 9.0 * b + 4.0 / 9.0 * d)
                    for c, a, b, d in zip((x, y, z), k1, k2, k3)]
            out.append((A_p[r] - self._sample(A_p, comp, *back)) / dt)
        return out

    def advection_grad(self, vel, volume_weight=False):
        """Retourne u.grad(u) (sans alpha) rangé comme vel, 0 aux valeurs imposées."""
        Gu, Gv, Gw = self._advection_terms(*self.fields(vel))

        r = (slice(1, -1),) * 3
        if volume_weight:
            Gu, Gv, Gw = Gu * self.Tu_p[r], Gv * self.Tv_p[r], Gw * self.Tw_p[r]

        nz, ny, nx = self.nz, self.ny, self.nx
        G = torch.zeros_like(vel)
        if self.periodic_x:
            G[0, :nz, :ny, :nx] = Gu[..., :nx]        # face nx = face 0 (pas une inconnue)
        elif self.inflow:
            G[0, :nz, :ny, 1:] = Gu[..., 1:]          # u en x- imposé
        else:
            G[0, :nz, :ny, :] = Gu                    # x- libre
        if self.periodic_y:
            G[1, :nz, :ny, :nx] = Gv[:, :ny]          # face ny = face 0 (pas une inconnue)
        else:
            G[1, :nz, :, :nx] = Gv
        G[2, 1:nz, :ny, :nx] = Gw[1:-1]               # w au sol / plafond imposé
        return G

    # -----------------------------------------------------------------------
    # Couplage sable : vent à une hauteur fixe au-dessus de la surface
    # -----------------------------------------------------------------------
    @staticmethod
    def _sample_column(A_p, T, height, half=0.5):
        """
        A_p  : (K, Y, X) valeurs d'une composante (fantômes en z inclus)
        T    : (Y, X) épaisseur de couche
        half : le point k réel est à (k+half)T du sol (0.5 pour u, v ; 0 pour w)
        """
        p = (height / T + 1 - half).clamp(0, A_p.shape[0] - 1 - 1e-4)
        p0 = p.floor().long()
        f = p - p0
        a0 = torch.gather(A_p, 0, p0[None])[0]
        a1 = torch.gather(A_p, 0, (p0 + 1)[None])[0]
        return (1 - f) * a0 + f * a1

    def _column_at(self, A_p, Z_p, height, half, faces):
        """[stretch] Valeur à `height` au-dessus du sol : indice continu par l'inverse géométrique."""
        Zr = Z_p[:, 1:-1, 1:-1]
        h = self._ground_below(Zr, faces=faces)
        p = self._p_of_sigma(height / (self.top - h), faces).clamp(0, A_p.shape[0] - 1 - 1e-4)
        p0 = p.floor().long()
        f = p - p0
        A = A_p[:, 1:-1, 1:-1]
        a0 = torch.gather(A, 0, p0[None])[0]
        a1 = torch.gather(A, 0, (p0 + 1)[None])[0]
        return (1 - f) * a0 + f * a1

    def _ground_wind_stretched(self, u_p, v_p, w_p, height, with_w, vel):
        us = self._column_at(u_p, self.Zu_p, height, 0.5, False)
        vs = self._column_at(v_p, self.Zv_p, height, 0.5, False)
        wind = torch.zeros((3, self.ny + 1, self.nx + 1), device=vel.device, dtype=vel.dtype)
        wind[0, :self.ny, :] = us
        wind[1, :, :self.nx] = vs
        if with_w:
            wind[2, :self.ny, :self.nx] = self._column_at(w_p, self.Zw_p, height, 0.0, True)
        return wind

    def ground_wind(self, vel, height, with_w=False):
        """
        Vent à `height` au-dessus de la surface, au format wind2D_raw de
        project_wind_on_ground : (3, ny+1, nx+1), u sur faces x, v sur faces y,
        w au centre des cellules (seulement si with_w, sinon 0 comme avant).
        """
        u_p, v_p, w_p = self.fields(vel)
        if self.stretch != 1.0:
            return self._ground_wind_stretched(u_p, v_p, w_p, height, with_w, vel)
        us = self._sample_column(u_p[:, 1:-1, 1:-1], self.Tu_p[1, 1:-1, 1:-1], height)  # (ny, nx+1)
        vs = self._sample_column(v_p[:, 1:-1, 1:-1], self.Tv_p[1, 1:-1, 1:-1], height)  # (ny+1, nx)
        wind = torch.zeros((3, self.ny + 1, self.nx + 1), device=vel.device, dtype=vel.dtype)
        wind[0, :self.ny, :] = us
        wind[1, :, :self.nx] = vs
        if with_w:
            wind[2, :self.ny, :self.nx] = self._sample_column(
                w_p[:, 1:-1, 1:-1], self.Tw_p[1, 1:-1, 1:-1], height, half=0.0)   # (ny, nx)
        return wind

    # -----------------------------------------------------------------------
    # Visualisation : champ aux centres des cellules
    # -----------------------------------------------------------------------
    def centered(self, vel):
        u, v, w = self.unpack(vel)
        return _avg(u, 2), _avg(v, 1), _avg(w, 0), self.Zc


# ---------------------------------------------------------------------------
# Auto-test : opérateurs exacts sur des champs linéaires, grille déformée
#   python sigma_grid.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    nz, ny, nx = 10, 12, 16
    yy, xx = torch.meshgrid(torch.arange(ny) + 0.5, torch.arange(nx) + 0.5, indexing="ij")
    h = 4.0 * torch.exp(-((xx - 8) ** 2 + (yy - 6) ** 2) / 8.0)
    g = SigmaGrid(h, nz, top=10.0, inflow_speed=1.0)

    def coords(Z_p, x0, y0):
        """x, y physiques des points paddés (le pad x/y réplique les positions Z,
        on prend donc aussi x, y répliqués pour rester cohérent)."""
        K, Y, X = Z_p.shape
        x = (torch.arange(X) - 1 + x0).clamp(x0, X - 2 + x0)
        y = (torch.arange(Y) - 1 + y0).clamp(y0, Y - 2 + y0)
        return x[None, None, :].expand(K, Y, X), y[None, :, None].expand(K, Y, X)

    xu, yu = coords(g.Zu_p, 0.0, 0.5)
    xv, yv = coords(g.Zv_p, 0.5, 0.0)
    xw, yw = coords(g.Zw_p, 0.5, 0.5)

    # u = 2x + 3z, v = -y + z, w = -z  ->  div = 2 - 1 - 1 = 0
    u_p = 2 * xu + 3 * g.Zu_p
    v_p = -yv + g.Zv_p
    w_p = -g.Zw_p
    div = g.divergence(u_p, v_p, w_p)[:, 1:-1, 1:-1]
    print(f"div (attendu 0)          : max |div| = {div.abs().max().item():.2e}")

    ux, uy, uz = g._grad_points(u_p, g.Zu_p)
    print(f"du/dx (attendu 2)        : err max = {(ux[:, 1:-1, 1:-1] - 2).abs().max().item():.2e}")
    print(f"du/dz (attendu 3)        : err max = {(uz[1:-1] - 3).abs().max().item():.2e}")
    vx, vy, vz = g._grad_points(v_p, g.Zv_p)
    print(f"dv/dy (attendu -1)       : err max = {(vy[:, 1:-1, 1:-1] + 1).abs().max().item():.2e}")

    # advection semi-lagrangienne : u = a (x + z), v = w = 0  ->  u.grad(u) = a u
    # (le schéma n'est qu'approché : on vérifie l'erreur relative loin des bords)
    a = 0.01
    adv_u, _, _ = g._advection_terms(a * (xu + g.Zu_p), torch.zeros_like(g.Zv_p), torch.zeros_like(g.Zw_p))
    ref = a * a * (xu + g.Zu_p)[1:-1, 1:-1, 1:-1]
    inner = (slice(2, -2), slice(2, -2), slice(3, -3))
    rel = ((adv_u - ref)[inner].abs().max() / ref[inner].abs().max()).item()
    print(f"advection u.grad(u)      : err relative max = {rel:.2e}")

    # écoulement uniforme : l'advection doit être nulle
    adv_u, _, _ = g._advection_terms(torch.ones_like(g.Zu_p), torch.zeros_like(g.Zv_p), torch.zeros_like(g.Zw_p))
    print(f"advection uniforme       : max = {adv_u[inner].abs().max().item():.2e}")

    # terrain plat : la grille sigma doit redonner les différences régulières
    gf = SigmaGrid(torch.zeros(ny, nx), nz, top=float(nz), inflow_speed=1.0)
    vel = torch.randn(3, nz + 1, ny + 1, nx + 1)
    e1 = gf.energy(*gf.fields(vel), nu=0.5, lambda_p=10.0)
    e2 = gf.energy(*gf.fields(vel), nu=0.5, lambda_p=10.0, volume_weight=True)
    print(f"plat : E sans/avec poids volume (attendu égal) : {e1.item():.6f} / {e2.item():.6f}")
