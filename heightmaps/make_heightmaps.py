# -*- coding: utf-8 -*-
"""
Génère les heightmaps initiales de sable dans heightmaps/<res>/<nom>.npy
(float32, forme (res, res), indexées [y, x], vent selon +x).

    python heightmaps/make_heightmaps.py            # résolution 128
    python heightmaps/make_heightmaps.py --res 256

Chargées par simulation_rans_opti.py avec --heightmap <nom>.
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gaussian(res):
    """Tas gaussien unique (celui de simulation_rans_opti.py)."""
    s = res / 128
    x, y = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32))
    cx, cy, peak, sigma = int(40 * s), res // 2, 20.0 * s, 12.0 * s
    return (peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))).astype(np.float32)


def gaussian_small(res):
    """Tas gaussien 2x plus petit (mêmes proportions) : taille ~ longueur d'onde instable du lit
    (~1.7 m avec --epsilon 0.1), pour une barchane sans dunes superposées sur le flanc au vent."""
    s = res / 128
    x, y = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32))
    cx, cy, peak, sigma = int(40 * s), res // 2, 10.0 * s, 6.0 * s
    return (peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))).astype(np.float32)


def mounds(res):
    """Plusieurs petits tas près du bord x- (ceux de simulation_stable_fluids.py)."""
    s = res / 128
    x, y = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32))
    h = np.zeros((res, res), dtype=np.float32)
    for cx, cy, peak, sigma in [
        ( 8*s,  20*s,   7*s,  5*s),
        (12*s,  50*s,   9*s,  8*s),
        ( 6*s,  78*s,   6*s,  4*s),
        (14*s, 105*s,   8*s,  6*s),
        ( 9*s,  35*s,   5*s,  3*s),
    ]:
        h += peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    return h.astype(np.float32)


def sine_dunes(res, wavelength=32.0, amplitude=6.0, bed=1.0):
    """
    Dunes transverses : crêtes parallèles à y (perpendiculaires au vent),
    profil sinusoïdal en x posé sur un lit de sable uniforme :
        h = bed + A (1 + sin(2 pi x / lambda)) / 2
    A = 6, lambda = 32 (à res 128) : pente max = pi A / lambda ≈ 30°, sous l'angle d'avalanche (35°).
    bed = 1 : il reste du sable partout, même dans les creux.
    """
    s = res / 128
    x = np.arange(res, dtype=np.float32)
    profile = bed * s + amplitude * s * 0.5 * (1.0 + np.sin(2.0 * np.pi * x / (wavelength * s)))
    return np.tile(profile[None, :], (res, 1)).astype(np.float32)


def noise(res, bed=3.0, amplitude=4.0, correlation=12.0, seed=0):
    """
    Bruit aléatoire lissé posé sur un lit uniforme : h = bed + amplitude * n, n dans [0, 1].
    Bruit blanc filtré par une gaussienne d'écart-type `correlation` / 2 (cellules à res 128),
    via FFT (périodique). Graine fixe : la heightmap est reproductible.
    """
    s = res / 128
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((res, res))
    k = np.fft.fftfreq(res)
    kx, ky = np.meshgrid(k, k)
    sig = 0.5 * correlation * s
    smooth = np.real(np.fft.ifft2(np.fft.fft2(white) * np.exp(-2 * (np.pi * sig) ** 2 * (kx ** 2 + ky ** 2))))
    n = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (bed * s + amplitude * s * n).astype(np.float32)


def flat(res, bed=5.0, amplitude=0.1, correlation=2.0, seed=0):
    """
    Lit de sable plat + petit bruit (h = bed ± amplitude), point de départ standard de
    l'instabilité de dunes transverses. Même bruit filtré que noise, mais centré.
    """
    s = res / 128
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((res, res))
    k = np.fft.fftfreq(res)
    kx, ky = np.meshgrid(k, k)
    sig = 0.5 * correlation * s
    smooth = np.real(np.fft.ifft2(np.fft.fft2(white) * np.exp(-2 * (np.pi * sig) ** 2 * (kx ** 2 + ky ** 2))))
    n = smooth / np.abs(smooth).max()
    return (bed * s + amplitude * s * n).astype(np.float32)


def flat_smooth(res):
    """Lit plat + bruit lisse (corrélation 16 cellules à res 128, ~1.25 m) : pas de bruit à l'échelle du pixel."""
    return flat(res, bed=5.0, amplitude=0.3, correlation=16.0)


def flat_smooth_thick(res):
    """Comme flat_smooth mais 2x plus de sable (lit de 10 cellules à res 128, ~0.8 m) : apport en sable élevé."""
    return flat(res, bed=10.0, amplitude=0.3, correlation=16.0)


def sine_dunes_noisy(res):
    """
    Crêtes transverses droites (lambda = 32 cellules à res 128, ~5 m sur 20 m) + le petit bruit
    lisse de flat_smooth (sinon la symétrie en y garde les crêtes droites artificiellement).
    bed = 2, A = 6 : hauteur moyenne 5 cellules, même quantité de sable que flat_smooth.
    """
    return (sine_dunes(res, bed=2.0) + flat(res, bed=0.0, amplitude=0.3, correlation=16.0)).astype(np.float32)


def flat_smooth_cells(res):
    """flat_smooth avec les paramètres en cellules de res 128 quelle que soit res : à res 64 sur 10 m,
    même taille de cellule (et même sable en mètres) qu'à res 128 sur 20 m."""
    s = res / 128
    return flat(res, bed=5.0 / s, amplitude=0.3 / s, correlation=16.0 / s)


def sine_dunes_noisy_cells(res):
    """sine_dunes_noisy avec les paramètres en cellules de res 128 (lambda 32, A 6, bed 2, bruit 0.3/16)."""
    s = res / 128
    return (sine_dunes(res, wavelength=32.0 / s, amplitude=6.0 / s, bed=2.0 / s)
            + flat(res, bed=0.0, amplitude=0.3 / s, correlation=16.0 / s)).astype(np.float32)


def streaks_cells(res, bed=5.0, amplitude=3.0, corr_x=16.0, corr_y=None, seed=0):
    """
    Relief aléatoire allongé perpendiculairement au vent : bruit filtré avec une corrélation courte en x
    (corr_x ~ demi-espacement naturel des dunes, 16 cellules = 2.5 m) et longue en y (corr_y = res/2, la moitié du domaine) :
    plusieurs crêtes longues, irrégulières en espacement et hauteur. Paramètres en cellules quelle que soit res
    (taille de cellule 0.156 m : res 64 sur 10 m, 128 sur 20 m, 192 sur 30 m). Hauteur moyenne = bed.
    """
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((res, res))
    kx, ky = np.meshgrid(np.fft.fftfreq(res), np.fft.fftfreq(res))
    corr_y = 0.5 * res if corr_y is None else corr_y
    filt = np.exp(-2 * np.pi ** 2 * ((0.5 * corr_x) ** 2 * kx ** 2 + (0.5 * corr_y) ** 2 * ky ** 2))
    n = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    n = (n - n.mean()) / np.abs(n - n.mean()).max()
    return np.clip(bed + amplitude * n, 0.5, None).astype(np.float32)


def flat_smooth_long(res, corr_x=16.0, corr_y=64.0, amplitude=0.3, seed=0):
    """Comme flat_smooth (lit 5, bruit ±0.3) mais bruit allongé perpendiculairement au vent : corrélation
    16 cellules en x, 64 en y (moitié du domaine) à res 128 -> favorise des crêtes sur toute la largeur."""
    s = res / 128
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((res, res))
    kx, ky = np.meshgrid(np.fft.fftfreq(res), np.fft.fftfreq(res))
    filt = np.exp(-2 * np.pi ** 2 * ((0.5 * corr_x * s) ** 2 * kx ** 2 + (0.5 * corr_y * s) ** 2 * ky ** 2))
    n = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    n = (n - n.mean()) / np.abs(n - n.mean()).max()
    return (5.0 * s + amplitude * s * n).astype(np.float32)


def flat_smooth_long_b(res):
    """Variante de flat_smooth_long : bruit plus court (12 x 48 cellules), autre tirage."""
    return flat_smooth_long(res, corr_x=12.0, corr_y=48.0, seed=1)


def flat_smooth_long_c(res):
    """Variante de flat_smooth_long : bruit plus long (20 x 96 cellules), un peu plus fort (±0.4), autre tirage."""
    return flat_smooth_long(res, corr_x=20.0, corr_y=96.0, amplitude=0.4, seed=2)

def flat_smooth_long_d(res):
    """Comme flat_smooth_long (16 x 64 cellules, ±0.3), seul le tirage change."""
    return flat_smooth_long(res, seed=3)





def thin_smooth(res):
    """Peu de sable : lit de 1.5 cellule (au lieu de 5) + le bruit lisse de flat_smooth (±0.3, 16 cellules)."""
    return flat(res, bed=1.5, amplitude=0.3, correlation=16.0)


def _pile(res, cx, cy, peak, sigma):
    s = res / 128
    x, y = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32))
    return peak * s * np.exp(-((x - cx * s) ** 2 + (y - cy * s) ** 2) / (2 * (sigma * s) ** 2))


def two_piles(res):
    """Deux tas côte à côte (même x = 40) : gaussian (pic 20, sigma 12) en y = 36,
    gaussian_small (pic 10, sigma 6) en y = 100. Pour comparer les vitesses (~ 1/hauteur)."""
    return (_pile(res, 40, 36, 20.0, 12.0) + _pile(res, 40, 100, 10.0, 6.0)).astype(np.float32)


def collision(res):
    """Petit tas (pic 8, sigma 5) en x = 16 face au vent d'un grand (gaussian, pic 20, sigma 12) en x = 52, même y."""
    return (_pile(res, 52, 64, 20.0, 12.0) + _pile(res, 16, 64, 8.0, 5.0)).astype(np.float32)


def sine_l16(res):
    """Crêtes droites 2x trop serrées (lambda 16, A 3 : même pente max ~30° que sine_dunes), hauteur moyenne 5,
    + bruit lisse de flat_smooth pour casser la symétrie en y."""
    return (sine_dunes(res, wavelength=16.0, amplitude=3.0, bed=3.5)
            + flat(res, bed=0.0, amplitude=0.3, correlation=16.0)).astype(np.float32)


def sine_l64(res):
    """Crêtes droites 2x trop espacées (lambda 64, A 9.4, pente max ~25°), hauteur moyenne 5, + bruit lisse."""
    return (sine_dunes(res, wavelength=64.0, amplitude=9.4, bed=0.3)
            + flat(res, bed=0.0, amplitude=0.3, correlation=16.0)).astype(np.float32)


def phys_long(res, domain=20.0, bed=0.78125, amplitude=0.046875, corr_x=2.5, corr_y=10.0, seed=0):
    """Comme flat_smooth_long mais en mètres (hauteurs rendues en cellules de taille domain/res) :
    lit 0.78 m, bruit ±0.047 m, corrélation 2.5 m (x) x 10 m (y). Même sable par m² quel que soit le domaine."""
    dx = domain / res
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((res, res))
    kx, ky = np.meshgrid(np.fft.fftfreq(res, d=dx), np.fft.fftfreq(res, d=dx))
    filt = np.exp(-2 * np.pi ** 2 * ((0.5 * corr_x) ** 2 * kx ** 2 + (0.5 * corr_y) ** 2 * ky ** 2))
    n = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    n = (n - n.mean()) / np.abs(n - n.mean()).max()
    return ((bed + amplitude * n) / dx).astype(np.float32)


def fourier_resample(h_cells, res_from, res_to):
    """Ré-échantillonne une carte périodique lisse (même champ physique) de res_from à res_to ; hauteurs en
    cellules, donc x res_to/res_from."""
    F = np.fft.fftshift(np.fft.fft2(h_cells))
    out = np.zeros((res_to, res_to), complex); a, b = res_from, res_to
    if b > a: out[(b - a) // 2:(b + a) // 2, (b - a) // 2:(b + a) // 2] = F
    else: out = F[(a - b) // 2:(a + b) // 2, (a - b) // 2:(a + b) // 2]
    h = np.real(np.fft.ifft2(np.fft.ifftshift(out))) * (b / a) ** 2
    return (h * b / a).astype(np.float32)


def multimode(res, domain=20.0, bed=0.78125, amp=0.005, kmax=24, seed=0):
    """Test de stabilité linéaire : lit plat + somme de sinus en x (modes k = 1..kmax du domaine, longueur
    d'onde domain/k), amplitude amp (m) chacun, phases aléatoires, uniforme en y. Hauteurs en cellules."""
    dx = domain / res; x = np.arange(res) * dx
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, kmax)
    prof = bed + amp * sum(np.sin(2 * np.pi * k * x / domain + ph[k - 1]) for k in range(1, kmax + 1))
    return np.tile((prof / dx)[None, :], (res, 1)).astype(np.float32)


def supply_05(res):
    """Peu de sable : lit 0.5 cellule + bruit lisse isotrope ±0.3 (comme thin_smooth)."""
    return np.maximum(flat(res, bed=0.5, amplitude=0.3, correlation=16.0), 0).astype(np.float32)


def supply_1(res):
    return flat(res, bed=1.0, amplitude=0.3, correlation=16.0)


def supply_3(res):
    return flat(res, bed=3.0, amplitude=0.3, correlation=16.0)
def layer_2(res):
    """Couche uniforme de 2 cellules à res 128 (two_128 / four_256 du papier windblown_sand, Poppema)."""
    return np.full((res, res), 2.0 * res / 128, dtype=np.float32)


def poppema_g_0_67(res):
    """
    SOL (pour --ground, pas du sable) : 3 bâtiments de poppema_256_g_0_67 (windblown_sand), à l'échelle.
    À res 256 : blocs x 80-120 (40 cellules dans le vent), largeur y 20, hauteur 20, centres y 68/128/188
    -> espace 40 = g 40/(40+20) = 0.67. Sur 14 m : 2.2 x 1.1 x 1.1 m.
    """
    s = res // 128
    g = np.zeros((res, res), dtype=np.float32)
    for y0 in (29, 59, 89):
        g[y0 * s:(y0 + 10) * s, 40 * s:60 * s] = 10.0 * s
    return g


HEIGHTMAPS = {"gaussian": gaussian, "mounds": mounds, "sine_dunes": sine_dunes, "noise": noise, "flat": flat,
              "flat_smooth": flat_smooth, "gaussian_small": gaussian_small, "flat_smooth_thick": flat_smooth_thick,
              "sine_dunes_noisy": sine_dunes_noisy, "flat_smooth_long": flat_smooth_long,
              "flat_smooth_long_b": flat_smooth_long_b, "flat_smooth_long_c": flat_smooth_long_c, "flat_smooth_long_d": flat_smooth_long_d, "thin_smooth": thin_smooth, "two_piles": two_piles, "collision": collision, "sine_l16": sine_l16, "sine_l64": sine_l64, "layer_2": layer_2, "poppema_g_0_67": poppema_g_0_67}


def save_png(h, name, path):
    """Image de la heightmap avec la hauteur en colorbar (même orientation que les simulations)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(h, cmap="viridis", origin="lower")
    plt.colorbar(im, ax=ax, label="Hauteur de sable (cellules)")
    ax.set_title(f"{name} — {h.shape[1]}x{h.shape[0]}, max = {h.max():.2f}")
    ax.set_xlabel("X  (vent →)")
    ax.set_ylabel("Y")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, default=128)
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), str(args.res))
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in HEIGHTMAPS.items():
        h = fn(args.res)
        np.save(os.path.join(out_dir, f"{name}.npy"), h)
        save_png(h, name, os.path.join(out_dir, f"{name}.png"))
        print(f"{name:12s} -> {out_dir}/{name}.npy (+ .png)  shape={h.shape}  max={h.max():.2f}")
