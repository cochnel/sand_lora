# -*- coding: utf-8 -*-
"""
Simulation couplée vent/sable — énergie RANS variationnelle.

Ref : Section 5 du papier (Eq. 5.4–5.9)
  E = E_viscosity + E_pressure + E_advection

  E_visc  = (nu/2) * integral |grad u|^2   (Eq. 5.7)
  E_press = alpha_p * integral (div u)^2    (Eq. 5.8)
  E_adv   : pas de forme fermée, mais grad_u(E_adv) = u . grad(u)  (Eq. 5.9)

L'astuce : on calcule E_visc + E_press via autograd, puis on injecte
manuellement le gradient d'advection u.grad(u) dans vel.grad avant le
pas Adam. Adam utilise alors le gradient total (visc + press + adv).

u.grad(u) est approximé via l'advection semi-lagrangienne :
  u . grad(u)  ≈  (vel - advect(vel, vel, dt)) / dt

Viscosité : nu_eff = nu_mol + nu_turb, papier pose nu_turb = 0.5.

--grid regular  : grille cartésienne fixe + SDF/fractions (implémentation d'origine)
--grid deformed : grille qui épouse le terrain (thèse Sec. 5.2.3, sigma_grid.py),
                  dérivées totales Eq. 5.13, plus de cellules dans le sable.
"""

import argparse
import json
import math
import time
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--nb_xp",          type=int,   required=True)
parser.add_argument("--res_x",          type=int,   default=128, choices=[64, 128, 256])
parser.add_argument("--steps",          type=int,   default=500)
parser.add_argument("--inflow_speed",   type=float, default=1.0)
parser.add_argument("--speed_limit",    type=float, default=0.8)
parser.add_argument("--dt_salt_base",   type=float, default=1.0)
parser.add_argument("--save_every",     type=int,   default=50)
# --- paramètres vent ---
parser.add_argument("--visc_scale",     type=float, default=1.0,
                    help="Multiplie la viscosité turbulente du vent (test de la bulle derrière la crête). 1 = comme avant")
parser.add_argument("--nu_wind",        type=float, default=0.5,
                    help="Viscosité effective (nu_mol + nu_turb). Papier: nu_turb=0.5")
parser.add_argument("--lambda_p",       type=float, default=10.0,
                    help="Pénalité divergence (alpha_p). Papier: 10")
parser.add_argument("--alpha_adv",      type=float, default=1.0,
                    help="Poids du gradient d'advection injecté dans Adam")
parser.add_argument("--lr_wind",        type=float, default=0.005)
parser.add_argument("--n_iter_init",    type=int,   default=3000)
parser.add_argument("--n_iter_reopti",  type=int,   default=30)
parser.add_argument("--reopti_every",   type=int,   default=10)
parser.add_argument("--log_every",      type=int,   default=500)
parser.add_argument("--save_every_opti",type=int,   default=500)
parser.add_argument("--save_wind_every", type=int, default=0,
                    help="enregistre le vent 3D (float16) + la surface tous les N pas dans wind3d_<pas>.pt "
                         "(pour tools/export_streamlines.py / Blender) ; 0 = jamais. Ne change pas le calcul")
parser.add_argument("--save_wind_steps", type=str, default="",
                    help="pas où enregistrer le vent 3D, séparés par des virgules (ex. 1000,4000) ; "
                         "s'ajoute à --save_wind_every")
# --- choix de la grille du vent ---
parser.add_argument("--grid",           type=str,   default="regular", choices=["regular", "deformed"],
                    help="regular: grille fixe + SDF (d'origine) | deformed: grille qui épouse le terrain")
parser.add_argument("--mixing_z0",      type=float, default=0.0,
                    help="[deformed, wind_bc profile] Rugosité z0 (m) de la viscosité turbulente de longueur de "
                         "mélange nu(d) ~ (d + z0) : profil de vent logarithmique (couche limite) au lieu du profil "
                         "linéaire de la viscosité constante ; entrée et vent initial = profil log. 0 = désactivé")
parser.add_argument("--mixing_prandtl", action="store_true",
                    help="[mixing_z0 > 0] Longueur de mélange de Prandtl standard : nu_t = kappa u* (d + z0), kappa = 0.41, "
                         "u* = kappa U / ln((H + z0)/z0) (H = plafond - hauteur moyenne initiale). Remplace l'échelle "
                         "arbitraire l_ref = H/2. Désactivé = comme avant")
parser.add_argument("--domain_size",    type=float, default=10.0,
                    help="Côté du domaine (m). Défaut 10 m (comme avant) ; plus grand pour une barchane isolée")
parser.add_argument("--res_z",          type=int,   default=40,
                    help="Nombre de cellules verticales de la grille de vent (défaut 40). Avec --top, garde la même "
                         "taille de cellule verticale : ex. --top 80 --res_z 80.")
parser.add_argument("--top",            type=float, default=None,
                    help="[deformed] Altitude du plafond de la grille (défaut: res_z)")
parser.add_argument("--wind_height",    type=float, default=1.0,
                    help="[deformed] Hauteur au-dessus du sable où le vent est lu pour l'érosion")
parser.add_argument("--z_stretch",      type=float, default=1.0,
                    help="[deformed] Couches verticales géométriques : chaque couche z_stretch fois plus épaisse "
                         "que celle du dessous (1 = régulières, défaut). Nécessite --volume_weight.")
parser.add_argument("--volume_weight",  action="store_true",
                    help="[deformed] Pondère chaque terme par le volume de sa cellule (absent de la thèse)")
# --- choix de la loi de transport du sable ---
parser.add_argument("--transport",      type=str,   default="legacy", choices=["legacy", "paper"],
                    help="legacy: lib windblown_sand d'origine, inchangée | paper: Eq. 2, 3, 5 de l'article (transport_paper.py)")
parser.add_argument("--epsilon",        type=float, default=0.1,
                    help="[paper] Hauteur (m) au-dessus du sable où le vent est lu (Eq. 3)")
parser.add_argument("--normal_smooth",  type=float, default=0.0,
                    help="[paper, periodic] Écart-type (m) du lissage gaussien de la surface servant aux normales "
                         "du transport (u_t = u - n(u.n)). 0 = normales de la surface brute (comme avant)")
parser.add_argument("--ustar_scale",    type=float, default=1.0,
                    help="[paper] Facteur sur la calibration u* = u_t * 5/20. Sert à lire le vent bas (petit epsilon, "
                         "où il est en avance sur la crête) sans perdre le transport : ~u(0.8 m)/u(epsilon) sur lit plat "
                         "(11.8 pour epsilon = 0.1 m). 1 = comme avant")
parser.add_argument("--slope_mu",       type=float, default=0.0,
                    help="[paper] Correction de pente par la gravité Q <- Q (1 - grad h . e / mu), "
                         "mu = tan(angle de repos), ex. 0.7. 0 = désactivé (loi du papier)")
parser.add_argument("--slope_vector",   action="store_true",
                    help="[paper, slope_mu > 0] Gravité sous forme vectorielle Q = q0 (e - grad h / mu) : aussi déviation "
                         "vers le bas des pentes latérales (au lieu de seulement Q (1 - grad h.e / mu))")
parser.add_argument("--wind_angle",     type=float, default=0.0,
                    help="[deformed, wind_bc inflow/profile] direction du vent entrant alternée entre "
                         "+A et -A degrés tous les --wind_angle_period pas (vent de terrain variable) ; 0 = selon x")
parser.add_argument("--wind_angle_period", type=int, default=250,
                    help="nombre de pas entre deux changements de direction (--wind_angle)")
parser.add_argument("--wind_angle_iter", type=int, default=100,
                    help="itérations d'optimisation du vent à chaque changement de direction (--wind_angle)")
parser.add_argument("--ustar_threshold", type=float, default=0.0,
                    help="[paper] seuil de mise en mouvement u*_t (unités de u* du code), forme d'Owen "
                         "Q = k_s |u*|^2 u* (1 - u*_t^2/|u*|^2) ; 0 = pas de seuil (défaut)")
parser.add_argument("--sat_length",     type=float, default=0.0,
                    help="[paper] longueur de saturation du flux (m) ; 0 = flux saturé partout (défaut)")
parser.add_argument("--sat_vector", action="store_true",
                    help="[--sat_length] relaxation le long de la direction du flux (forme vectorielle) au lieu "
                         "de chaque composante le long de son axe (défaut, comme avant)")
parser.add_argument("--sat_free_radius", type=float, default=0.0,
                    help="[--sat_length] pas de longueur de saturation à moins de R m des obstacles (--ground), "
                         "transition linéaire jusqu'à 2R (érosion directe par le tourbillon contre le mur)")
parser.add_argument("--shadow_radius",  type=float, default=0.0,
                    help="[paper] Ombre de vent (Paris et al. 2019, Sec. 4.3) : rayon (m) de recherche en amont ; "
                         "pas d'érosion à l'abri d'un relief vu sous plus de 15° (linéaire entre 10° et 15°). 0 = désactivé")
parser.add_argument("--avalanche_converge", action="store_true",
                    help="Avalanche répétée jusqu'à stabilité (déplacement max < 1e-3 cellule, 2000 it. max) "
                         "au lieu de 15 itérations par pas : le résultat ne dépend plus de dt_salt")
# --- heightmap initiale ---
parser.add_argument("--heightmap",      type=str,   default=None,
                    help="Nom d'une heightmap de heightmaps/<res_x>/ (gaussian, mounds, sine_dunes...). "
                         "Défaut : tas gaussien défini ci-dessous")
# --- conditions aux limites du vent ---
parser.add_argument("--wind_bc",        type=str,   default="inflow", choices=["inflow", "profile", "top", "periodic", "periodic_xy"],
                    help="inflow: vent uniforme U imposé à l'entrée x- (et y-, y+ en regular) et au plafond (comme avant) | "
                         "profile: profil linéaire imposé en x- (0 au sable, U au plafond), U au plafond, côtés libres | "
                         "top: vent imposé seulement au plafond, les autres bords libres | "
                         "periodic: vent imposé seulement au plafond, périodique en x (comme le sable avec "
                         "--sand_inflow periodic), pas d'entrée x- donc pas d'effet de bord | periodic_xy: idem, périodique aussi en y (comme le sable). "
                         "profile et top partent du profil linéaire au lieu d'un vent nul")
# --- sable entrant au bord x- (entrée du vent) ---
parser.add_argument("--sand_inflow",    type=str,   default="none", choices=["none", "recycle", "random", "periodic", "saturated"],
                    help="none: comme avant (la lib remet le sable à 0 sur les bords x-, y-, y+) | "
                         "recycle: le sable sorti en x+ revient en x- (même y) | "
                         "periodic: sable périodique en x et en y (domaine torique, transport ET avalanche), masse conservée | "
                         "random: apport aléatoire de sable en x-. "
                         "saturated: flux entrant en x- = flux saturé du vent local (fantôme x- = colonne x = 0), "
                         "pas d'érosion au bord d'entrée. "
                         "Avec recycle/random/saturated, les bords y-, y+ sont libres et x- n'est plus effacé. Nécessite --transport paper")
parser.add_argument("--sand_outflow",   action="store_true",
                    help="[paper, sand_inflow periodic] Le sable qui sort en x (x+ ou x-) quitte le domaine au lieu "
                         "de rentrer de l'autre côté (dune isolée, comme dans la thèse) ; y, vent et avalanche "
                         "restent périodiques. Masse non conservée (perte affichée). Désactivé = comme avant")
parser.add_argument("--resume",         action="store_true",
                    help="Reprend results/sand_height_<nb_xp> au lieu de repartir de zéro : sable + vent de "
                         "checkpoint.pt (reprise exacte), sinon dernier sand_*.npy + vent ré-optimisé (n_iter_init, "
                         "approché). Mêmes paramètres que params.json obligatoires, sauf --steps (peut prolonger)")
parser.add_argument("--ground",         type=str,   default=None,
                    help="Sol non érodable (bâtiments...) : heightmaps/<res_x>/<nom>.npy, en cellules. Le sable "
                         "initial est enlevé là où le sol > 0 (mask_initial_sand du papier windblown_sand). "
                         "Défaut : sol plat à 0 (comme avant)")
parser.add_argument("--inflow_sand_height", type=float, default=0.0,
                    help="[sand_inflow none] Hauteur de sable imposée (Dirichlet, cellules) sur les bords x-, y-, y+ "
                         "à chaque pas, comme --inflow_sand_height du papier windblown_sand (Poppema : 2 en 128, = "
                         "épaisseur du lit). Défaut 0 = comme avant. NB : xp1102-1108 ont tourné avec y-, y+ à 0")
parser.add_argument("--wind_init_uniform", action="store_true",
                    help="[wind_bc inflow] Vent initial = U uniforme partout (0 dans les obstacles) au lieu de 0. "
                         "Même CL et même optimisation, seul le point de départ change. Désactivé = comme avant")
parser.add_argument("--mixing_absolute", action="store_true",
                    help="[mixing_z0] d de nu(d) = altitude au-dessus du niveau moyen du lit de sable initial "
                         "(au lieu de la hauteur au-dessus de la surface de la colonne) : au-dessus d'un bâtiment "
                         "la viscosité reste celle de l'altitude du toit (turbulence venue de l'amont), pas celle "
                         "du ras du sol. Pensé pour un lit plat + obstacles (Poppema). Désactivé = comme avant")
parser.add_argument("--mixing_wall", action="store_true",
                    help="[mixing_z0, --ground] d de nu(d) = distance à la paroi la plus proche, sol OU mur de "
                         "bâtiment (longueur de mélange de Prandtl), au lieu de la hauteur au-dessus de la colonne. "
                         "Sans bâtiment rien ne change. Désactivé = comme avant")
parser.add_argument("--wind_init_smooth", type=float, default=0.0,
                    help="[wind_init_file] Lissage gaussien horizontal (écart-type en cellules) du vent lu, "
                         "pour enlever les petits tourbillons d'un instantané Stable Fluids en gardant la "
                         "recirculation autour des obstacles. 0 = comme avant")
parser.add_argument("--wind_init_blend", type=float, default=0.0,
                    help="[wind_init_file, deformed, --ground] Le vent lu n'est gardé qu'à moins de R cellules "
                         "des obstacles et de leur sillage (transition jusqu'à 2R) ; ailleurs, vent d'équilibre "
                         "de départ (comme sans fichier). 0 = comme avant (vent lu partout)")
parser.add_argument("--wind_init_zscale", type=float, default=1.0,
                    help="[deformed] hauteur d'une couche du vent lu (--wind_init_file), en cellules de la simulation "
                         "(ex. 2 : vent calculé à 128 réutilisé à 256 avec --top 80)")
parser.add_argument("--wind_init_wake", type=float, default=60.0,
                    help="[wind_init_blend] Longueur (cellules) du sillage gardé derrière chaque obstacle, vers x+")
parser.add_argument("--wind_init_file", type=str, default=None,
                    help="Vent de départ lu dans un .pt (clé 'vel', forme (3, res_z+1, res+1, res+1)), "
                         "ex. results/sand_height_1115/vel_final.pt (Stable Fluids) ; en grille déformée, interpolé en z sur chaque colonne. Défaut : comme avant")
parser.add_argument("--wind_net",       type=str,   default=None,
                    help="[deformed] Vent donné par un réseau (A2, entrée normales) avec correction LoRA : fichier "
                         "net_NNNNN.pt de tools/nn_battery.py online_fit --phase2 lora. À chaque ré-optimisation, "
                         "n_iter_reopti pas d'Adam sur les seuls poids LoRA (même énergie que la méthode sans réseau) ; "
                         "n_iter_init pas au départ. Défaut : comme avant (vent optimisé directement)")
parser.add_argument("--wind_net_arch",  type=str,   default="A2", help="[wind_net] architecture du réseau (A2, U)")
parser.add_argument("--wind_net_lr",    type=float, default=1e-3, help="[wind_net] pas d'Adam des poids LoRA")
parser.add_argument("--wind_net_rank",  type=int,   default=16,   help="[wind_net] rang LoRA (doit être celui du fichier)")
parser.add_argument("--wind_net_prox",  type=float, default=0.0,
                    help="[wind_net] poids mu du terme de proximité mu * ||v - v_prec||^2 ajouté à l'énergie pendant la "
                         "ré-opt. LoRA (garde le vent près du précédent, comme l'optimiseur qui repart du vent précédent) ; 0 = sans")
parser.add_argument("--wind_net_prox_front", type=float, default=-1.0,
                    help="[wind_net] poids du rappel EN AMONT des bâtiments (x < bord amont du premier bloc) ; -1 = même que --wind_net_prox. "
                         "0 = l'énergie seule décide devant les bâtiments, le rappel ne garde que le sillage")
parser.add_argument("--flux_corr", type=int, default=0,
                    help="[paper] xp Stable Fluids (--flux_stats) : ajoute au flux c*(<q(w)> - q(<w>)), correction turbulente fixe (transport_paper._apply_flux_corr)")
parser.add_argument("--wind_net_dsmooth", type=float, default=0.0,
                    help="[wind_net] écart-type (m) du lissage horizontal de chaque mise à jour du vent par le réseau (v - v_prec), 0 = aucun")
parser.add_argument("--wind_net_residual", action="store_true",
                    help="[wind_net] le réseau corrige le vent précédent : v = v_prec + (net(x) - net_debut(x)), net_debut = réseau au début "
                         "de la ré-optimisation (même relief). Chaque ré-optimisation repart donc exactement du vent précédent, comme l'optimiseur d'énergie")
parser.add_argument("--wind_net_hsmooth", type=float, default=0.0,
                    help="[wind_net] écart-type (m) du lissage gaussien du relief vu par le réseau (0 = aucun ; >0 filtre les rides)")
parser.add_argument("--wind_net_prox_decay", type=float, default=0.0,
                    help="[wind_net_prox] mu décroît linéairement de --wind_net_prox à 0 entre le pas 0 et ce pas (0 = mu constant)")
parser.add_argument("--wind_net_prox_ref", type=str, default="prev", choices=["prev", "init"],
                    help="[wind_net_prox] vent de référence du terme de proximité : prev = vent précédent (défaut), "
                         "init = vent du réseau au premier appel (copie Stable Fluids)")
parser.add_argument("--inflow_profile_ckpt", type=str, default=None,
                    help="[wind_bc inflow/profile] Profil de vent entrant = moyenne par couche de u dans ce checkpoint "
                         "(run périodique convergé, mêmes res_z/z_stretch) au lieu du profil log théorique. Défaut : comme avant")
parser.add_argument("--sand_inflow_rate", type=float, default=0.01,
                    help="[random] Hauteur moyenne (cellules) ajoutée par pas à chaque cellule de la colonne x-")
args = parser.parse_args()

if args.normal_smooth > 0 and args.sand_inflow != "periodic":
    parser.error("--normal_smooth nécessite --sand_inflow periodic (lissage FFT périodique)")
if args.avalanche_converge and args.sand_inflow == "none":
    # periodic : fantômes repliés (masse conservée) ; recycle/random/saturated : bords libres (fantôme =
    # cellule voisine, rien ne sort par l'avalanche) ; none : la lib remet les bords à 0 -> interdit
    parser.error("--avalanche_converge nécessite --sand_inflow periodic, recycle, random ou saturated")
if args.sand_outflow and (args.sand_inflow != "periodic" or args.transport != "paper"):
    parser.error("--sand_outflow nécessite --sand_inflow periodic --transport paper")
if args.sand_inflow != "none" and args.transport != "paper":
    parser.error(f"--sand_inflow {args.sand_inflow} nécessite --transport paper. "
                 "Avec --transport legacy, la lib windblown_sand fige les cellules de bord : "
                 "le sable qui sort en x+ disparaît sans que sa quantité soit connue, "
                 "et le sable ajouté en x- ne serait jamais transporté.")

_HERE = os.path.dirname(os.path.abspath(__file__))
_WIND_ROOT = os.path.join(_HERE, "windblown_sand-main")
if _WIND_ROOT not in sys.path:
    sys.path.insert(0, _WIND_ROOT)

from fluids import bounds, level_grid, advection as fluid_advection, timestep as fluid_timestep
from physics_functions import erosion_deposition_functions, couple_simulation, height_bounds
from sigma_grid import SigmaGrid
import transport_paper


# ---------------------------------------------------------------------------
# Énergie variationnelle RANS (viscosité + pression, sans advection)
# L'advection est ajoutée manuellement comme gradient (Eq. 5.9).
# ---------------------------------------------------------------------------

def _stokes_energy(vel, boundaries_conditions, fractions, nu, lambda_p):
    """E_visc + E_press — seules les termes dont on peut calculer une énergie fermée."""
    vel_bc = bounds.pad_boundary_conditions_mac(vel, *boundaries_conditions)

    # E_viscosity = nu/2 * integral |grad u|^2  (Eq. 5.7)
    E_V = 0.0
    for c in range(3):
        v = vel_bc[c]
        E_V = E_V + (v[..., 1:] - v[..., :-1]).pow(2).sum()   # d/dx
        E_V = E_V + (v[..., 1:, :] - v[..., :-1, :]).pow(2).sum()  # d/dy
        E_V = E_V + (v[1:] - v[:-1]).pow(2).sum()              # d/dz
    E_V = (nu / 2.0) * E_V

    # E_pressure = alpha_p * integral (div u)^2  (Eq. 5.8)
    div = (
        fractions[0:1, :-1, :-1, 1:] * vel[0:1, :-1, :-1, 1:]
        - fractions[0:1, :-1, :-1, :-1] * vel[0:1, :-1, :-1, :-1]
        + fractions[1:2, :-1, 1:, :-1] * vel[1:2, :-1, 1:, :-1]
        - fractions[1:2, :-1, :-1, :-1] * vel[1:2, :-1, :-1, :-1]
        + fractions[2:3, 1:, :-1, :-1] * vel[2:3, 1:, :-1, :-1]
        - fractions[2:3, :-1, :-1, :-1] * vel[2:3, :-1, :-1, :-1]
    )
    E_P = lambda_p * div.pow(2).sum()

    return E_V + E_P


def _advection_gradient(vel, boundaries_conditions, fractions):
    """
    Gradient de l'énergie d'advection (Eq. 5.9) :
      grad_u(E_adv) = u . grad(u)

    Approximation via semi-lagrangienne :
      u . grad(u)  ≈  (vel - advect(vel, vel, dt)) / dt

    Retourne un tenseur de même forme que vel, sans graphe de gradient.
    """
    time_h = fluid_timestep.Time(max_dt=1.0)
    v_padded = bounds.pad_boundary_conditions_mac(vel, *boundaries_conditions)
    dt = time_h.set_dt(v_padded)
    v_adv = fluid_advection.advect_mac_semi_lagrange(
        v_padded, v_padded, dt
    )[..., 1:-1, 1:-1, 1:-1]
    v_adv = torch.where(fractions > 1e-7, v_adv, torch.zeros_like(v_adv))
    return (vel - v_adv) / dt


def _record_curve(rows, n_iter):
    """[enregistrement systématique] écrit E et |grad| (toutes les 10 it.) de chaque optimisation du vent
    dans results/sand_height_<xp>/wind_curve.csv : pas, n_iter, it, E, grad_norm. Ne change pas le calcul."""
    if not rows:
        return
    path = os.path.join(globals().get("out_dir", "."), "wind_curve.csv")
    new = not os.path.exists(path)
    vals = torch.stack([torch.stack([e, g]) for _, e, g in rows]).cpu().tolist()
    with open(path, "a") as f:
        if new:
            f.write("step,n_iter,it,E,grad_norm\n")
        st = globals().get("step", 0)
        for (i, _, _), (e, g) in zip(rows, vals):
            f.write(f"{st},{n_iter},{i},{e:.8g},{g:.8g}\n")


def opti_vel(vel_init, boundaries_conditions, fractions,
             nu, lambda_p, alpha_adv, n_iter, lr,
             log_every=500, save_every=0, save_fn=None):
    """
    Minimise E = E_visc + E_press + E_adv via Adam.
    E_visc et E_press sont calculées via autograd.
    Le gradient de E_adv est injecté manuellement dans vel.grad (Eq. 5.9).
    """
    solid_mask = fractions <= 1e-7
    vel = vel_init.detach().clone()
    vel[solid_mask] = 0.0
    vel = vel.requires_grad_(True)
    optimizer = torch.optim.Adam([vel], lr=lr)
    _rows = []

    for i in range(n_iter):
        optimizer.zero_grad()

        # Gradient autograd : E_visc + E_press
        e = _stokes_energy(vel, boundaries_conditions, fractions, nu, lambda_p)
        e.backward()

        # Injection manuelle du gradient d'advection (Eq. 5.9)
        if alpha_adv > 0.0:
            with torch.no_grad():
                adv_grad = _advection_gradient(vel.detach(), boundaries_conditions, fractions)
                vel.grad = vel.grad + alpha_adv * adv_grad

        if i % 10 == 0 or i == n_iter - 1:
            _rows.append((i, e.detach(), vel.grad.detach().norm()))
        optimizer.step()
        with torch.no_grad():
            vel[solid_mask] = 0.0

        if log_every and i % log_every == 0:
            print(f"    wind opt {i:5d}/{n_iter} | E={e.item():.4f}")
        if save_every and save_fn and i % save_every == 0:
            save_fn(vel.detach(), i)

    _record_curve(_rows, n_iter)
    return vel.detach()


def opti_vel_deformed(vel_init, grid, nu, lambda_p, alpha_adv, n_iter, lr,
                      volume_weight=False, log_every=500, save_every=0, save_fn=None):
    """
    Même chose que opti_vel, sur la grille déformée : les valeurs imposées
    (sol, plafond, entrée) sont gérées par SigmaGrid, pas besoin de masque.
    """
    vel = vel_init.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([vel], lr=lr)
    _rows = []

    for i in range(n_iter):
        optimizer.zero_grad()

        e = grid.energy(*grid.fields(vel), nu, lambda_p, volume_weight)
        e.backward()

        if alpha_adv > 0.0:
            with torch.no_grad():
                vel.grad = vel.grad + alpha_adv * grid.advection_grad(vel.detach(), volume_weight)

        if i % 10 == 0 or i == n_iter - 1:
            _rows.append((i, e.detach(), vel.grad.detach().norm()))
        optimizer.step()

        if log_every and i % log_every == 0:
            print(f"    wind opt {i:5d}/{n_iter} | E={e.item():.4f}")
        if save_every and save_fn and i % save_every == 0:
            save_fn(vel.detach(), i)

    _record_curve(_rows, n_iter)
    return vel.detach()


# ---------------------------------------------------------------------------
# Carte de hauteur initiale
# ---------------------------------------------------------------------------
res_x = args.res_x
_x = np.arange(res_x, dtype=np.float32)
_y = np.arange(res_x, dtype=np.float32)
_x, _y = np.meshgrid(_x, _y)
s = res_x / 128

# Tas gaussien unique
center_x    = int(40 * s)
center_y    = res_x // 2
peak_height = 20.0 * s
sigma       = 12.0 * s
height_map  = (peak_height * np.exp(
    -((_x - center_x) ** 2 + (_y - center_y) ** 2) / (2 * sigma ** 2)
)).astype(np.float32)

# EE: plusieurs petits tas près du bord x- (entrée du vent), sigmas variés
# _mounds = [
#     # (cx,   cy,    peak, sigma)
#     ( 8*s,  20*s,   7*s,  5*s),
#     (12*s,  50*s,   9*s,  8*s),
#     ( 6*s,  78*s,   6*s,  4*s),
#     (14*s, 105*s,   8*s,  6*s),
#     ( 9*s,  35*s,   5*s,  3*s),
# ]
# height_map = np.zeros((_x.shape[0], _x.shape[1]), dtype=np.float32)
# for cx, cy, peak, sigma in _mounds:
#     height_map += peak * np.exp(
#         -((_x - cx) ** 2 + (_y - cy) ** 2) / (2 * sigma ** 2)
#     )

# --heightmap <nom> : remplace la carte ci-dessus par heightmaps/<res_x>/<nom>.npy
if args.heightmap is not None:
    _hm_path = os.path.join(_HERE, "heightmaps", str(res_x), f"{args.heightmap}.npy")
    if not os.path.exists(_hm_path):
        _dir = os.path.dirname(_hm_path)
        _dispo = sorted(f[:-4] for f in os.listdir(_dir) if f.endswith(".npy")) if os.path.isdir(_dir) else []
        raise FileNotFoundError(f"{_hm_path} introuvable. Disponibles en {res_x} : {_dispo} "
                                f"(générer avec : python heightmaps/make_heightmaps.py --res {res_x})")
    height_map = np.load(_hm_path).astype(np.float32)
    if height_map.shape != (res_x, res_x):
        raise ValueError(f"{_hm_path} : forme {height_map.shape}, attendu ({res_x}, {res_x})")
    print(f"heightmap = {_hm_path}")


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype  = torch.float32

res_z              = args.res_z
inflow_speed       = args.inflow_speed
inflow_sand_height = args.inflow_sand_height
if inflow_sand_height != 0.0 and args.sand_inflow != "none":
    parser.error("--inflow_sand_height nécessite --sand_inflow none (Dirichlet de la lib, comme le papier)")
speed_limit        = args.speed_limit
domain_size        = args.domain_size
dt_salt_base       = args.dt_salt_base

total_steps         = args.steps
start_erosion_frame = 30
save_every          = args.save_every
reopti_every        = args.reopti_every
n_iter_init         = args.n_iter_init
n_iter_reopti       = args.n_iter_reopti

nu_wind   = args.nu_wind * args.visc_scale   # --visc_scale : 1 = comme avant
lambda_p  = args.lambda_p
alpha_adv = args.alpha_adv
lr_wind   = args.lr_wind

sand_heights_np   = height_map.copy()
ground_heights_np = np.zeros_like(sand_heights_np)
if args.ground is not None:
    # --ground : sol non érodable ; sable initial masqué sous le sol (mask_initial_sand du papier)
    _g_path = os.path.join(_HERE, "heightmaps", str(res_x), f"{args.ground}.npy")
    ground_heights_np = np.load(_g_path).astype(np.float32)
    if ground_heights_np.shape != sand_heights_np.shape:
        raise ValueError(f"{_g_path} : forme {ground_heights_np.shape}, attendu {sand_heights_np.shape}")
    sand_heights_np = sand_heights_np * (ground_heights_np <= 0)
    print(f"ground    = {_g_path}  max={ground_heights_np.max():.1f} cellules")
out_dir = os.path.join(_HERE, "results", f"sand_height_{args.nb_xp}")

# --resume : état repris (sable, vent, pas, sable perdu) ; le vent n'existe que dans checkpoint.pt
start_step, resume_vel, resume_lost = 0, None, 0.0
if args.resume:
    with open(os.path.join(out_dir, "params.json")) as _f:
        _saved = json.load(_f)
    _diff = {k: (_saved.get(k), v) for k, v in vars(args).items()
             if k not in ("steps", "resume") and _saved.get(k) != v
             and not (k not in _saved and v == parser.get_default(k))}   # option ajoutée depuis, à sa valeur par défaut
    if _diff:
        parser.error(f"--resume : paramètres différents de {out_dir}/params.json (sauvé, actuel) : {_diff}")
    _ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    if os.path.exists(_ckpt_path):
        _ckpt = torch.load(_ckpt_path, map_location="cpu")
        start_step, resume_vel, resume_lost = _ckpt["step"] + 1, _ckpt["vel"], _ckpt["sand_lost"]
        sand_heights_np = _ckpt["sand"].numpy()
        print(f"--resume : checkpoint.pt, pas {_ckpt['step']} (reprise exacte)")
    else:
        _saves = sorted(f for f in os.listdir(out_dir) if f.startswith("sand_") and f.endswith(".npy"))
        if not _saves:
            parser.error(f"--resume : ni checkpoint.pt ni sand_*.npy dans {out_dir}")
        start_step = int(_saves[-1][5:-4]) + 1
        sand_heights_np = np.load(os.path.join(out_dir, _saves[-1]))
        print(f"--resume : {_saves[-1]} sans vent sauvé -> vent ré-optimisé ({n_iter_init} it.), reprise APPROCHÉE"
              + ("" if not args.sand_outflow else " ; sable perdu avant la reprise non compté"))

sand_heights   = torch.tensor(sand_heights_np,   dtype=dtype, device=device)
ground_heights = torch.tensor(ground_heights_np, dtype=dtype, device=device)
ground_wall = ground_heights.clone()          # [--mixing_wall] sol non érodable, non paddé
if args.z_stretch != 1.0 and (args.grid != "deformed" or not args.volume_weight):
    parser.error("--z_stretch nécessite --grid deformed et --volume_weight")
if args.z_stretch != 1.0:
    _r, _H = args.z_stretch, (args.top if args.top is not None else res_z) - float(height_map.mean())
    print(f"z_stretch = {_r} : couche du bas {_H * (_r - 1) / (_r ** res_z - 1) * domain_size / res_x:.4f} m, "
          f"du haut {_H * (_r - 1) * _r ** (res_z - 1) / (_r ** res_z - 1) * domain_size / res_x:.4f} m")
if args.mixing_wall and (args.mixing_z0 <= 0 or args.grid != "deformed"):
    parser.error("--mixing_wall nécessite --grid deformed --mixing_z0")

v_xp    = 5.0
dt_salt = dt_salt_base * (res_x / domain_size) ** 2
m       = domain_size / res_x

deformed = args.grid == "deformed"
top      = args.top if args.top is not None else float(res_z)
mixing_lref = 0.5 * (top - float(height_map.mean()))   # [--mixing_z0] échelle de nu(d), fixe pendant la simulation
if args.mixing_prandtl:
    # Prandtl : nu_t = kappa u* (d + z0), u* = kappa U / ln((H + z0)/z0) (loi log du profil d'équilibre),
    # soit nu_wind (d + z0) / l_ref avec l_ref = nu_wind ln((H + z0)/z0) / (kappa^2 U) ; aucun paramètre libre
    _H, _z0 = top - float(height_map.mean()), args.mixing_z0 / m
    mixing_lref = args.nu_wind * math.log((_H + _z0) / _z0) / (0.41 ** 2 * args.inflow_speed)
    print(f"mixing_prandtl : l_ref = {mixing_lref:.3f} cellules (au lieu de {0.5 * _H:.3f})")
if args.mixing_z0 > 0 and (not deformed or args.wind_bc not in ("profile", "periodic", "periodic_xy")):
    parser.error("--mixing_z0 nécessite --grid deformed --wind_bc profile ou periodic")
if args.wind_bc in ("periodic", "periodic_xy") and (not deformed or args.sand_inflow != "periodic"):
    parser.error("--wind_bc periodic nécessite --grid deformed --sand_inflow periodic")
paper    = args.transport == "paper"
if args.flux_corr:
    _fs = torch.load(os.path.join(_HERE, "results", f"sand_height_{args.flux_corr}", "flux_stats.pt"), map_location="cpu")
    _n = ground_heights_np.shape[0]
    _w, _q = _fs["w"][..., -_n:, -_n:].float(), _fs["q"][..., -_n:, -_n:].float()
    _qa = (_w ** 2).sum(0, keepdim=True) * _w
    transport_paper.FLUX_CORR = ((_q - _qa).to(device), _qa.to(device), os.path.join(out_dir, "flux_corr_check.pt"))
    print(f"flux_corr = xp{args.flux_corr} flux_stats ({_fs['K']} pas), forme {tuple(_w.shape)}")
eps_cells = args.epsilon / m          # [paper] epsilon en cellules

print(f"grid      = {args.grid}"
      + (f"  top={top}  wind_height={args.wind_height}  volume_weight={args.volume_weight}" if deformed else ""))
print(f"transport = {args.transport}"
      + (f"  epsilon={args.epsilon} m = {eps_cells:.2f} cellules" if paper else ""))
print(f"wind_bc   = {args.wind_bc}")
print(f"sand_inflow = {args.sand_inflow}"
      + (f"  rate={args.sand_inflow_rate}" if args.sand_inflow == "random" else ""))
print(f"nu_wind   = {nu_wind}")
print(f"lambda_p  = {lambda_p}")
print(f"alpha_adv = {alpha_adv}")
print(f"dt_salt   = {dt_salt:.4f}  m={m:.4f}  device={device}")


# ---------------------------------------------------------------------------
# Conditions aux limites
# NOTE : le papier utilise des CL libres (Neumann) sur y- et y+.
# On garde Dirichlet sur y-, y+ pour compatibilité avec le module bounds actuel.
# À revisiter si le module supporte d'autres types de CL.
# ---------------------------------------------------------------------------
inflow_vel = torch.tensor([inflow_speed, 0.0, 0.0], dtype=dtype, device=device)[:, None, None]
boundaries_conditions = bounds.check_bounds(
    *bounds.set_dirichlet_bounds({}, {}, ["x-", "y-", "y+", "z+"], inflow_vel)
)
# le sable garde toujours ses conditions d'origine, quel que soit --wind_bc
hm_boundaries_conditions = height_bounds.create_from_fluid_bounds(
    boundaries_conditions[0],
    {"x-": inflow_sand_height, "y-": inflow_sand_height, "y+": inflow_sand_height},   # comme le papier
)
if args.wind_bc in ("top", "profile", "periodic", "periodic_xy"):
    # --wind_bc top : vent imposé seulement au plafond, x-, x+, y-, y+ libres (Neumann)
    boundaries_conditions = bounds.check_bounds(
        *bounds.set_dirichlet_bounds({}, {}, ["z+"], inflow_vel)
    )
# le vent 2D pour l'érosion est paddé avec ces conditions (x- libre en profile)
wind2d_boundaries_conditions = boundaries_conditions
if args.wind_bc == "profile":
    # --wind_bc profile : en plus, x- imposé avec le profil linéaire (mis à jour avec le sable, voir set_inflow_profile)
    wind2d_boundaries_conditions = bounds.check_bounds(
        *bounds.set_dirichlet_bounds({}, {}, ["z+"], inflow_vel)
    )
    boundaries_conditions = bounds.check_bounds(
        *bounds.set_dirichlet_bounds({}, {}, ["x-", "z+"], inflow_vel)
    )


def linear_u(z, h):
    """Profil linéaire : 0 sous le sable, U * (z - h) / (top - h) au-dessus, U au plafond."""
    return inflow_speed * ((z - h) / (top - h)).clamp(0, 1)


def set_inflow_profile(ground_h, sand_h):
    """
    [regular, profile] Valeur imposée en x- pour pad_boundary_conditions_mac : tenseur
    (3, res_z+3, res_x+3, 1), u_x(z) linéaire au-dessus du sable de la colonne x = 0, v = w = 0.
    u_x de la couche k est à z = k + 1/2 ; indice paddé p = k + 1.
    """
    h_in = (ground_h + sand_h)[:, 0]                                    # (H,)
    h_in = torch.cat([h_in[:1], h_in, h_in[-1:], h_in[-1:]])            # lignes paddées (H+3)
    z = torch.arange(res_z + 3, device=device, dtype=dtype) - 0.5       # z des u_x paddés
    val = torch.zeros((3, res_z + 3, res_x + 3, 1), device=device, dtype=dtype)
    val[0, :, :, 0] = linear_u(z[:, None], h_in[None, :])
    boundaries_conditions[1]["x-"] = val


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------
def fractions_from_sdf(sdf):
    fracs = level_grid.get_fractions(sdf[None])
    return torch.where(fracs > 1e-7, fracs, torch.zeros_like(fracs))


def make_wind2d(vel, boundaries_conditions, ground_h, sand_h):
    """Projette le vent 3D sur la surface du sable (+1 pour éviter face fraction=0)."""
    vel3D = bounds.pad_boundary_conditions_mac(vel, *boundaries_conditions)[..., 1:-1, :, :]
    if paper:
        # [paper] vent lu à f + epsilon (Eq. 3), interpolation linéaire
        wind2D_raw = transport_paper.project_wind_at_height(vel3D, ground_h + sand_h, eps_cells)
    else:
        wind2D_raw = erosion_deposition_functions.project_wind_on_ground(
            vel3D, ground_h + sand_h
        )
    return bounds.pad_boundary_conditions_mac(wind2D_raw, *wind2d_boundaries_conditions)


AVALANCHE_TOL    = 1e-3   # --avalanche_converge : arrêt quand une itération déplace moins (cellules)
AVALANCHE_MAX_IT = 2000


def gaussian_smooth(f, sigma_cells):
    """Lissage gaussien périodique (FFT) de f (H, W), écart-type en cellules."""
    ky = torch.fft.fftfreq(f.shape[0], device=f.device, dtype=f.dtype)
    kx = torch.fft.fftfreq(f.shape[1], device=f.device, dtype=f.dtype)
    G = torch.exp(-2 * (torch.pi * sigma_cells) ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    return torch.real(torch.fft.ifft2(torch.fft.fft2(f) * G))


def pad_sand(sand_h, for_transport):
    """
    Ajoute les cellules fantômes autour des hauteurs de sable (H, W) -> (H+2, W+2).
    --sand_inflow none : pad_bounds_sand de la lib, inchangé (remet aussi à 0 la
        première colonne x- et les lignes y-, y+ à chaque appel).
    --sand_inflow recycle/random : bords libres (fantôme = cellule voisine), sans effacer
        de cellule réelle. Pour le transport, le fantôme x- vaut 0 (aucun sable ne vient de
        l'extérieur, seulement celui ajouté par --sand_inflow) ; pour l'avalanche il est
        libre aussi, sinon le sable de la colonne x = 0 s'écoulerait hors du domaine.
    --sand_inflow saturated : idem, mais le fantôme x- reste libre aussi pour le transport :
        le flux qui entre en x = 0 est celui que le vent y transporte (apport saturé).
    """
    if args.sand_inflow == "none":
        return height_bounds.pad_bounds_sand(sand_h, *hm_boundaries_conditions)
    if args.sand_inflow == "periodic":
        # fantômes repliés en x et en y (x- = dernière colonne, x+ = première, idem y)
        h = torch.cat([sand_h[:, -1:], sand_h, sand_h[:, :1]], dim=1)
        return torch.cat([h[-1:], h, h[:1]], dim=0)
    h = torch.nn.functional.pad(sand_h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    if for_transport and args.sand_inflow != "saturated":
        h[:, 0] = 0.0
    return h


# --wind_angle : direction courante du vent entrant (degrés), +A puis -A en alternance
wind_angle_now = args.wind_angle
if args.wind_angle and (not deformed or args.wind_bc not in ("inflow", "profile")):
    parser.error("--wind_angle nécessite --grid deformed et --wind_bc inflow/profile")


def rotate_wind(vel, delta):
    """Tourne le vent horizontal (u, v) de delta (rad) : v interpolé aux faces u et u aux faces v
    (moyenne des 4 voisins), pour repartir près du nouvel équilibre après un changement de direction."""
    nz = res_z
    u = vel[0, :nz, :res_x, :].clone()                                # (nz, ny, nx+1)
    v = vel[1, :nz, :, :res_x].clone()                                # (nz, ny+1, nx)
    vp = torch.nn.functional.pad(v, (1, 1), mode="replicate")
    v_u = 0.25 * (vp[:, :-1, :-1] + vp[:, 1:, :-1] + vp[:, :-1, 1:] + vp[:, 1:, 1:])
    up = torch.nn.functional.pad(u.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
    u_v = 0.25 * (up[:, :-1, :-1] + up[:, 1:, :-1] + up[:, :-1, 1:] + up[:, 1:, 1:])
    c, s = math.cos(delta), math.sin(delta)
    vel = vel.clone()
    vel[0, :nz, :res_x, :] = c * u - s * v_u
    vel[1, :nz, :, :res_x] = s * u_v + c * v
    return vel


# --sat_length (m) -> cellules, champ si --sat_free_radius (nul près des obstacles)
sat_field = args.sat_length / m
if args.sat_free_radius > 0 and args.sat_length > 0 and (ground_heights_np > 0).any():
    from scipy.ndimage import distance_transform_edt
    _d = distance_transform_edt(~(ground_heights_np > 0))
    _R = args.sat_free_radius / m
    sat_field = torch.as_tensor(sat_field * np.clip(_d / _R - 1.0, 0.0, 1.0), dtype=dtype, device=device)
    print(f"longueur de saturation coupée à moins de {_R:.1f} cellules des obstacles")


def make_grid(ground_h, sand_h):
    """[deformed] Grille qui épouse ground_h + sand_h (non paddés)."""
    g = SigmaGrid(ground_h + sand_h, res_z, top, inflow_speed, args.wind_bc, stretch=args.z_stretch)
    g.h_in = ground_h + sand_h                                   # [--wind_net] relief vu par le réseau
    g.ground_in = ground_h                                       # [--wind_net_hsmooth] seul le sable est lissé
    if args.mixing_z0 > 0:
        # longueur de mélange : nu(d) = nu (d + z0) / l_ref, l_ref = demi-hauteur libre initiale (fixe)
        g.set_mixing_length(args.mixing_z0 / m, mixing_lref,
                            z_ref=float(height_map.mean()) if args.mixing_absolute else None)
        if args.mixing_wall:
            g.set_wall_distance(ground_wall)
    if args.wind_angle:
        g.set_angle(math.radians(wind_angle_now))
    if inflow_profile is not None and g.inflow:
        g.u_in = inflow_profile.to(device=g.u_in.device, dtype=g.u_in.dtype)
    return g


# --inflow_profile_ckpt : profil de vent entrant (x-) = profil u(couche) moyen d'un checkpoint périodique
# convergé (équilibre discret du modèle), au lieu du profil log théorique ; mêmes res_z / z_stretch requis
inflow_profile = None
if args.inflow_profile_ckpt is not None:
    if args.wind_bc not in ("inflow", "profile"):
        parser.error("--inflow_profile_ckpt nécessite --wind_bc inflow ou profile")
    _u = torch.load(args.inflow_profile_ckpt, map_location="cpu", weights_only=False)["vel"][0]
    if _u.shape[0] != res_z + 1:
        parser.error(f"--inflow_profile_ckpt : {_u.shape[0] - 1} couches dans le checkpoint, {res_z} attendues")
    inflow_profile = _u[:res_z, :-1, :-1].mean(dim=(1, 2))[:, None, None]
    print(f"profil d'entrée lu dans {args.inflow_profile_ckpt} : u(couche 0) = {inflow_profile[0, 0, 0]:.3f}, "
          f"u(haut) = {inflow_profile[-1, 0, 0]:.3f}")


def make_wind2d_deformed(vel, grid):
    """[deformed] Vent au-dessus du sable, même format que make_wind2d.
    legacy : à wind_height, sans w | paper : à epsilon (Eq. 3), avec w pour la norme 3D."""
    if paper:
        wind2D_raw = grid.ground_wind(vel, eps_cells, with_w=True)
    else:
        wind2D_raw = grid.ground_wind(vel, args.wind_height)
    return bounds.pad_boundary_conditions_mac(wind2D_raw, *wind2d_boundaries_conditions)


if deformed:
    grid = make_grid(ground_heights, sand_heights)
if args.wind_bc == "profile" and not deformed:
    set_inflow_profile(ground_heights, sand_heights)
current_sdf = couple_simulation.update_sdf(ground_heights, sand_heights, res_z)
ground_heights = height_bounds.pad_bounds_ground(ground_heights, hm_boundaries_conditions[0])
fractions = fractions_from_sdf(current_sdf)
vel = torch.zeros((3, res_z + 1, res_x + 1, res_x + 1), dtype=dtype, device=device)
if args.wind_bc in ("profile", "top", "periodic", "periodic_xy"):
    # départ = profil linéaire d'équilibre (0 au sable, U au plafond) au lieu d'un vent nul
    if deformed:
        vel = grid.log_profile() if args.mixing_z0 > 0 else grid.linear_profile()
    else:
        _f = torch.nn.functional.pad(ground_heights[1:-1, 1:-1] + sand_heights, (1, 1), mode="replicate")
        _h_face = 0.5 * (_f[:, :-1] + _f[:, 1:])                         # hauteur aux faces x (H, W+1)
        _z = torch.arange(res_z, device=device, dtype=dtype)[:, None, None] + 0.5
        vel[0, :res_z, :res_x, :] = linear_u(_z, _h_face[None])
        vel[fractions <= 1e-7] = 0.0
elif args.wind_init_uniform:
    # --wind_init_uniform : départ = vent uniforme U partout (hors obstacles) au lieu d'un vent nul,
    # même CL ; sinon 200 it. ne propagent le vent entrant que sur ~20 cellules (xp1100)
    vel[0, :res_z, :res_x, :] = inflow_speed
    vel[fractions <= 1e-7] = 0.0
if args.wind_init_file is not None:
    # --wind_init_file : vent de départ lu dans un fichier (ex. vel_final.pt de simulation_stable_fluids.py)
    _v = torch.load(args.wind_init_file, map_location="cpu")["vel"].to(device=device, dtype=dtype)
    # en grille déformée, le nombre de couches peut différer (interpolation en z, profil au-dessus)
    if (_v.shape[2:] != vel.shape[2:]) if deformed else (_v.shape != vel.shape):
        raise ValueError(f"--wind_init_file : forme {tuple(_v.shape)}, attendu {tuple(vel.shape)}")
    if args.wind_init_smooth > 0:
        # convolution normalisée par le masque fluide (vent non nul) : les obstacles (vent 0) ne
        # ralentissent pas le fluide voisin ; les cellules solides restent à 0
        _r = int(math.ceil(3 * args.wind_init_smooth))
        _k = torch.exp(-0.5 * (torch.arange(-_r, _r + 1, device=device, dtype=dtype) / args.wind_init_smooth) ** 2)
        _k = _k / _k.sum()

        def _blur(A):                                            # A (N, H, W) : flou en H puis en W
            A = torch.nn.functional.pad(A[:, None], (0, 0, _r, _r), mode="replicate")
            A = torch.nn.functional.conv2d(A, _k.view(1, 1, -1, 1))
            A = torch.nn.functional.pad(A, (_r, _r, 0, 0), mode="replicate")
            return torch.nn.functional.conv2d(A, _k.view(1, 1, 1, -1))[:, 0]

        _mask = (_v != 0).to(dtype)
        for _c in range(3):
            _v[_c] = torch.where(_mask[_c] > 0, _blur(_v[_c] * _mask[_c]) / _blur(_mask[_c]).clamp(min=1e-6), 0.0)
        print(f"vent initial lissé (sigma = {args.wind_init_smooth} cellules)")
    if deformed:
        # vent d'une grille régulière (MAC, cellules de hauteur 1 depuis z = 0) -> grille déformée :
        # mêmes positions (x, y) pour chaque composante, interpolation linéaire en z sur chaque colonne
        def _interp_z(A, z0, Zt):
            t = (Zt / args.wind_init_zscale - z0).clamp(0, A.shape[0] - 1)
            k0 = t.floor().long().clamp(max=A.shape[0] - 2)
            a = t - k0
            out = (1 - a) * A.gather(0, k0) + a * A.gather(0, k0 + 1)
            # au-dessus du plafond du vent lu : pas de donnée -> NaN, remplacé par le vent d'équilibre
            return torch.where(Zt / args.wind_init_zscale - z0 > A.shape[0] - 1, float("nan"), out)
        _vel_eq = vel
        _nz = _v.shape[1] - 1                                    # couches du vent lu
        vel = grid.zeros()
        vel[0, :res_z, :res_x, :] = _interp_z(_v[0, :_nz, :res_x, :], 0.5, grid.P["u"][2])
        vel[1, :res_z, :, :res_x] = _interp_z(_v[1, :_nz, :, :res_x], 0.5, grid.P["v"][2])
        vel[2, :, :res_x, :res_x] = _interp_z(_v[2, :, :res_x, :res_x], 0.0, grid.P["w"][2])
        vel = torch.where(torch.isnan(vel), _vel_eq, vel)
        if args.wind_init_blend > 0:
            # vent lu gardé seulement autour des obstacles et dans leur sillage (bâtiment prolongé
            # de --wind_init_wake cellules vers x+) ; ailleurs vent d'équilibre de départ (profil
            # log / linéaire), transition linéaire de R à 2R cellules
            from scipy.ndimage import distance_transform_edt
            _zone = ground_heights_np > 0
            for _s in range(1, int(args.wind_init_wake) + 1):
                _zone[:, _s:] |= (ground_heights_np[:, :-_s] > 0)
            _d = distance_transform_edt(~_zone)
            _R = args.wind_init_blend
            _wc = torch.as_tensor(np.clip(2.0 - _d / _R, 0.0, 1.0), dtype=dtype, device=device)  # (ny, nx)
            _wp = torch.nn.functional.pad(_wc[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            _wu = 0.5 * (_wp[1:-1, :-1] + _wp[1:-1, 1:])                 # faces x (ny, nx+1)
            _wv = 0.5 * (_wp[:-1, 1:-1] + _wp[1:, 1:-1])                 # faces y (ny+1, nx)
            vel[0, :res_z, :res_x, :] = _wu * vel[0, :res_z, :res_x, :] + (1 - _wu) * _vel_eq[0, :res_z, :res_x, :]
            vel[1, :res_z, :, :res_x] = _wv * vel[1, :res_z, :, :res_x] + (1 - _wv) * _vel_eq[1, :res_z, :, :res_x]
            vel[2, :, :res_x, :res_x] = _wc * vel[2, :, :res_x, :res_x] + (1 - _wc) * _vel_eq[2, :, :res_x, :res_x]
            print(f"vent lu gardé près des obstacles (R = {_R}, sillage {args.wind_init_wake} cellules)")
    else:
        vel = _v
    print(f"vent initial lu dans {args.wind_init_file}")

os.makedirs(out_dir, exist_ok=True)
if not args.resume:
    with open(os.path.join(out_dir, "params.json"), "w") as _f:
        json.dump(vars(args), _f, indent=2)


def plot_xz_deformed(vel_, grid_, title, path, sand_np=None):
    """[deformed] Tranche XZ (y milieu) : vent rééchantillonné sur z régulier + lignes de la grille."""
    y_mid = res_x // 2
    uc, _, wc, Zc = grid_.centered(vel_)
    uc = uc[:, y_mid].cpu().numpy()
    wc = wc[:, y_mid].cpu().numpy()
    Zc = Zc[:, y_mid].cpu().numpy()

    x_arr = np.arange(res_x, dtype=np.float32) + 0.5
    z_arr = np.linspace(0, top, 2 * res_z)
    vx = np.full((z_arr.size, res_x), np.nan, dtype=np.float32)
    vz = np.full_like(vx, np.nan)
    for i in range(res_x):
        vx[:, i] = np.interp(z_arr, Zc[:, i], uc[:, i], left=np.nan, right=np.nan)
        vz[:, i] = np.interp(z_arr, Zc[:, i], wc[:, i], left=np.nan, right=np.nan)
    vx, vz = np.ma.masked_invalid(vx), np.ma.masked_invalid(vz)

    fig_, ax_ = plt.subplots(figsize=(10, 5))
    Zn = grid_.Zn[:, y_mid].cpu().numpy()
    xn = np.arange(res_x + 1, dtype=np.float32)
    for k in range(0, res_z + 1, 4):
        ax_.plot(xn, Zn[k], color="0.75", linewidth=0.4)

    speed = np.sqrt(vx ** 2 + vz ** 2) + 1e-8
    strm = ax_.streamplot(x_arr, z_arr, vx, vz, color=speed, cmap="plasma",
                          linewidth=1.0, density=1.5)
    plt.colorbar(strm.lines, ax=ax_, label="|u|")

    if sand_np is not None:
        ground_profile = ground_heights_np[y_mid, :]
        ax_.fill_between(x_arr, ground_profile, ground_profile + sand_np[y_mid, :],
                         color="sandybrown", alpha=0.8, label="sable")
        ax_.fill_between(x_arr, 0, ground_profile, color="sienna", alpha=0.9, label="sol")
        ax_.legend(loc="upper right")
    ax_.set_xlim(0, res_x - 1)
    ax_.set_ylim(0, top)
    ax_.set_xlabel("X"); ax_.set_ylabel("Z")
    ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig_)


def _save_wind_opti(vel_, iter_):
    if not args.save_every_opti:
        return
    if deformed:
        plot_xz_deformed(vel_, grid, f"Vent grille déformée — opti initiale iter {iter_}",
                         os.path.join(out_dir, f"wind_opti_{iter_:05d}.png"), sand_heights_np)
        return
    vel_np_ = vel_.cpu().numpy()
    vx_ = 0.5 * (vel_np_[0, :res_z, res_x//2, :-1] + vel_np_[0, :res_z, res_x//2, 1:])
    vz_ = 0.5 * (vel_np_[2, :-1, res_x//2, :res_x] + vel_np_[2, 1:, res_x//2, :res_x])
    fig_, ax_ = plt.subplots(figsize=(10, 5))
    spd_ = np.sqrt(vx_**2 + vz_**2) + 1e-8
    ax_.streamplot(np.arange(res_x, dtype=np.float32), np.arange(res_z, dtype=np.float32),
                   vx_, vz_, color=spd_, cmap="plasma", linewidth=1.0, density=1.5)
    ax_.set_title(f"Vent RANS — opti initiale iter {iter_}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"wind_opti_{iter_:05d}.png"), dpi=80)
    plt.close(fig_)


wind_net = None
if args.wind_net is not None:
    # --wind_net : réseau du test tools/nn_battery.py (mêmes réglages de vent exigés : vérifiés ci-dessous)
    if not deformed:
        parser.error("--wind_net nécessite --grid deformed")
    sys.path.insert(0, os.path.join(_HERE, "tools"))
    import nn_battery as _NB
    _p = _NB.P
    # réglages du réseau = ceux de la simulation (le réseau ne dépend que de res_z et de U ; le sol fixe est déjà
    # dans le relief de la grille, donc pas de GROUND côté réseau)
    _p.update(res_z=res_z, U=inflow_speed, nu=nu_wind, lambda_p=lambda_p, alpha=alpha_adv,
              volume_weight=bool(args.volume_weight), wind_bc=args.wind_bc)
    _NB.A.GROUND = None
    wind_net = _NB.build(args.wind_net_arch, "normals")
    _lora_params = _NB.apply_lora(wind_net, args.wind_net_rank)
    _st = torch.load(args.wind_net, map_location=device)
    wind_net.load_state_dict(_st["net"])
    wind_net_opt = torch.optim.Adam(_lora_params, lr=args.wind_net_lr)
    print(f"--wind_net : {args.wind_net} (A2, normales, LoRA rang {args.wind_net_rank}, pas {args.wind_net_lr})")
wind_time = 0.0                                                  # temps cumulé de ré-optimisation du vent (s)


_net_called = False   # [--wind_net_residual]
_v_anchor = None   # [--wind_net_prox_ref init] vent du réseau au premier appel
_gx = np.nonzero((ground_heights_np > 0).any(axis=0))[0]   # colonnes (x, sens du vent) occupées par un bâtiment
_x_front = int(_gx.min()) if len(_gx) else 0                  # [--wind_net_prox_front] bord amont du premier bloc


def reopti_net(vel, n_iter):
    """[--wind_net] n_iter pas d'Adam sur les poids LoRA ; énergie identique à opti_vel_deformed."""
    global _v_anchor
    h = grid.h_in.to(torch.float32)
    if args.wind_net_hsmooth > 0:   # gaussienne séparable sur le SABLE seul (blocs intacts), bords répliqués
        g0 = grid.ground_in.to(torch.float32); h = h - g0
        sg = args.wind_net_hsmooth / m; r = int(3 * sg) + 1
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=h.device, dtype=h.dtype) / sg) ** 2); k = k / k.sum()
        hh = torch.nn.functional.pad(h[None, None], (r, r, r, r), mode="replicate")
        hh = torch.nn.functional.conv2d(hh, k.view(1, 1, 1, -1)); h = torch.nn.functional.conv2d(hh, k.view(1, 1, -1, 1))[0, 0] + g0
    x = _NB.raw_input(h, "normals")
    v_prev = vel.detach()
    if args.wind_net_prox_ref == "init":
        if _v_anchor is None:
            with torch.no_grad():
                _v_anchor = wind_net(x, grid).detach()
        v_prev = _v_anchor
    global _net_called
    _first_call = not _net_called
    if args.wind_net_residual:
        with torch.no_grad():   # 1er appel : vent initial = copie Stable Fluids du réseau (v_base = 0)
            v_base = vel.detach() - wind_net(x, grid) if _net_called else torch.zeros_like(vel)   # v = v_prec + net(x) - net_debut(x)
    _net_called = True
    mu = args.wind_net_prox
    if args.wind_net_prox_decay > 0:   # [--wind_net_prox_decay] mu(t) = mu0 * max(0, 1 - pas / T)
        mu = mu * max(0.0, 1.0 - globals().get("step", 0) / args.wind_net_prox_decay)
        print(f"  [prox] pas {globals().get('step', 0)} : mu = {mu:.3f}", flush=True)
    for _ in range(n_iter):
        v = wind_net(x, grid)
        if args.wind_net_residual:
            v = v + v_base
        e = grid.energy(*grid.fields(v), nu_wind, lambda_p, args.volume_weight)
        if mu > 0 and v.shape == v_prev.shape:
            if args.wind_net_prox_front >= 0:   # rappel différent en amont des bâtiments
                w = torch.full((v.shape[-1],), mu, device=v.device, dtype=v.dtype)
                w[:_x_front] = args.wind_net_prox_front
                e = e + (w * (v - v_prev) ** 2).sum()
            else:
                e = e + mu * ((v - v_prev) ** 2).sum()
        adv = alpha_adv * grid.advection_grad(v.detach(), args.volume_weight)
        wind_net_opt.zero_grad()
        (e + (adv * v).sum()).backward()
        wind_net_opt.step()
    with torch.no_grad():
        v = wind_net(x, grid)
        if args.wind_net_residual:
            v = v + v_base
    if v.shape != vel.shape:
        raise ValueError(f"--wind_net : vent du réseau {tuple(v.shape)}, attendu {tuple(vel.shape)}")
    if args.wind_net_dsmooth > 0 and not _first_call:
        with torch.no_grad():   # lissage horizontal (gaussienne séparable, bords répliqués) de la mise à jour v - v_prec
            dv = v - vel.detach(); sh = dv.shape
            sg = args.wind_net_dsmooth / m; r = int(3 * sg) + 1
            k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=v.device, dtype=v.dtype) / sg) ** 2); k = k / k.sum()
            d = torch.nn.functional.pad(dv.reshape(-1, 1, sh[-2], sh[-1]), (r, r, r, r), mode="replicate")
            d = torch.nn.functional.conv2d(torch.nn.functional.conv2d(d, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))
            v = vel.detach() + d.reshape(sh)
    return v.detach()


def reopti(vel, n_iter, save_every=0, save_fn=None):
    """Optimise le vent avec la grille choisie (--grid) ; temps cumulé dans wind_time."""
    global wind_time
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = _reopti(vel, n_iter, save_every, save_fn)
    if device.type == "cuda":
        torch.cuda.synchronize()
    wind_time += time.time() - t0
    return out


def _reopti(vel, n_iter, save_every=0, save_fn=None):
    if wind_net is not None:
        return reopti_net(vel, n_iter)
    if deformed:
        return opti_vel_deformed(vel, grid, nu_wind, lambda_p, alpha_adv,
                                 n_iter=n_iter, lr=lr_wind,
                                 volume_weight=args.volume_weight,
                                 log_every=args.log_every,
                                 save_every=save_every, save_fn=save_fn)
    return opti_vel(vel, boundaries_conditions, fractions,
                    nu_wind, lambda_p, alpha_adv,
                    n_iter=n_iter, lr=lr_wind,
                    log_every=args.log_every,
                    save_every=save_every, save_fn=save_fn)


if resume_vel is not None:
    vel = resume_vel.to(device=device, dtype=dtype)
    print("Vent repris du checkpoint.\n")
else:
    if args.wind_angle:
        vel = rotate_wind(vel, math.radians(wind_angle_now))   # départ déjà dans la direction du vent
    print(f"\nOptimisation initiale du vent RANS ({n_iter_init} it.)...")
    vel = reopti(vel, n_iter_init, save_every=args.save_every_opti, save_fn=_save_wind_opti)
    print("Vent initial prêt.\n")


# ---------------------------------------------------------------------------
# Boucle principale
# ---------------------------------------------------------------------------
sand_lost = resume_lost   # [--sand_outflow] sable sorti du domaine en x, cumulé
for step in range(start_step, total_steps):

    angle_switch = bool(args.wind_angle) and step > 0 and step % args.wind_angle_period == 0
    if angle_switch:
        vel = rotate_wind(vel, math.radians(-2 * wind_angle_now))
        wind_angle_now = -wind_angle_now
        print(f"  Step {step:4d} | direction du vent : {wind_angle_now:+.1f} deg")

    if deformed:
        # la grille suit le sable ; vel (indexé par couche au-dessus du sol) est réutilisé tel quel
        grid = make_grid(ground_heights[1:-1, 1:-1], sand_heights)
    else:
        fractions = fractions_from_sdf(current_sdf)
        if args.wind_bc == "profile":
            # le profil d'entrée suit la hauteur de sable de la colonne x = 0
            set_inflow_profile(ground_heights[1:-1, 1:-1], sand_heights)

    if angle_switch:
        vel = reopti(vel, args.wind_angle_iter)
    elif step % reopti_every == 0:
        vel = reopti(vel, n_iter_reopti)

    if step >= start_erosion_frame:
        if deformed:
            wind2D = make_wind2d_deformed(vel, grid)
        sand_heights = pad_sand(sand_heights, for_transport=True)
        if not deformed:
            wind2D = make_wind2d(vel, boundaries_conditions, ground_heights, sand_heights)

        if step == start_erosion_frame:
            torch.save(wind2D.detach().cpu(), os.path.join(out_dir, "wind2D_start.pt"))
            print(f"  [debug] wind2D max={wind2D.abs().max().item():.4f}  "
                  f"mean={wind2D.abs().mean().item():.4f}")

        if paper:
            surface = ground_heights + sand_heights
            if args.normal_smooth > 0:
                # normales du transport sur la surface lissée (sable seulement, sol nul) ; le reste inchangé
                surface = ground_heights + pad_sand(
                    gaussian_smooth(sand_heights[1:-1, 1:-1], args.normal_smooth / m), for_transport=False)
            sand_heights, _, out_xplus = transport_paper.erosion_deposition(
                sand_heights, wind2D, dt_salt, v_xp * args.ustar_scale, m, surface,
                periodic=args.sand_inflow == "periodic", slope_mu=args.slope_mu, slope_vector=args.slope_vector,
                shadow_cells=int(round(args.shadow_radius / m)), outflow_x=args.sand_outflow,
                sat_vector=args.sat_vector,
                sat_cells=sat_field, ustar_t=args.ustar_threshold,
            )
            if args.sand_outflow:
                sand_lost += out_xplus.sum().item()
            # --sand_inflow : sable ajouté dans la colonne x = 0 (plus effacée, voir pad_sand)
            if args.sand_inflow == "recycle":
                sand_heights[:, 0] += out_xplus
            elif args.sand_inflow == "random":
                sand_heights[:, 0] += 2.0 * args.sand_inflow_rate * torch.rand_like(sand_heights[:, 0])
        else:
            sand_heights, _ = erosion_deposition_functions.erosion_deposition(
                sand_heights, wind2D, speed_limit, dt_salt, v_xp, m
            )
        if args.avalanche_converge:
            # avalanche jusqu'à stabilité : même itération que avalanche_nicolas, répétée tant
            # qu'elle déplace plus de AVALANCHE_TOL (cellules) ; fantômes re-paddés à chaque itération
            n_aval = 0
            while n_aval < AVALANCHE_MAX_IT:
                prev = sand_heights
                sand_heights = erosion_deposition_functions.avalanche_nicolas(
                    ground_heights, pad_sand(sand_heights, for_transport=False),
                    nb_iterations=1, dt=0.5, angle=35
                )[1:-1, 1:-1]
                n_aval += 1
                if (sand_heights - prev).abs().max().item() < AVALANCHE_TOL:
                    break
            sand_heights = pad_sand(sand_heights, for_transport=False)
        elif args.sand_inflow == "periodic":
            # mêmes 15 itérations, fantômes re-repliés à chaque itération : le flux à travers
            # un bord est calculé une fois de chaque côté, à l'identique -> conservé
            for _ in range(15):
                sand_heights = pad_sand(sand_heights, for_transport=False)
                sand_heights = erosion_deposition_functions.avalanche_nicolas(
                    ground_heights, sand_heights, nb_iterations=1, dt=0.5, angle=35
                )[1:-1, 1:-1]
            sand_heights = pad_sand(sand_heights, for_transport=False)
        else:
            sand_heights = pad_sand(sand_heights, for_transport=False)
            sand_heights = erosion_deposition_functions.avalanche_nicolas(
                ground_heights, sand_heights, nb_iterations=15, dt=0.5, angle=35
            )
        current_sdf = couple_simulation.update_sdf(
            ground_heights, sand_heights, res_z
        )[..., :, 1:-1, 1:-1]
        sand_heights = sand_heights[..., 1:-1, 1:-1]

        if step % 50 == 0:
            print(f"  Step {step:4d} | Sand mass: {sand_heights.sum().item():.1f}"
                  + (f" | avalanche: {n_aval} it." if args.avalanche_converge else "")
                  + (f" | lost x: {sand_lost:.1f}" if args.sand_outflow else "")
                  + f" | vent : {wind_time:.0f} s cumulés")
    else:
        if step % 10 == 0:
            print(f"  Step {step:4d} | warming up wind...")

    if (args.save_wind_every and step % args.save_wind_every == 0) or \
            str(step) in [t.strip() for t in args.save_wind_steps.split(",") if t.strip()]:
        # [--save_wind_every / --save_wind_steps] vent 3D brut (rangement de SigmaGrid) + surface sol + sable
        torch.save({"step": step, "vel": vel.detach().half().cpu(),
                    "surface": torch.as_tensor(ground_heights_np) + sand_heights.detach().float().cpu().reshape(ground_heights_np.shape),
                    "ground": torch.as_tensor(ground_heights_np),
                    "top": top, "res_z": res_z, "stretch": args.z_stretch, "wind_bc": args.wind_bc,
                    "inflow_speed": inflow_speed, "cell_m": m},
                   os.path.join(out_dir, f"wind3d_{step:05d}.pt"))
    if step % save_every == 0:
        sh_np = sand_heights.detach().cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        im0 = axes[0].imshow(sh_np, cmap="viridis", origin="lower")
        axes[0].set_title(f"Sand height — step {step}")
        plt.colorbar(im0, ax=axes[0], label="Height")

        if deformed:
            w2d = grid.ground_wind(vel, args.wind_height).cpu()
            wind_norm = ((0.5 * (w2d[0, :-1, :-1] + w2d[0, :-1, 1:])) ** 2 +
                         (0.5 * (w2d[1, :-1, :-1] + w2d[1, 1:, :-1])) ** 2).sqrt()
            wind_title = f"Wind norm ({args.wind_height} au-dessus du sable) — step {step}"
        else:
            vel_bc = bounds.pad_boundary_conditions_mac(vel, *boundaries_conditions)
            wind_norm = (vel_bc[0, 1, 1:-1, 1:-1].detach().cpu() ** 2 +
                         vel_bc[1, 1, 1:-1, 1:-1].detach().cpu() ** 2).sqrt()
            wind_title = f"Wind norm (z=1) — step {step}"
        im1 = axes[1].imshow(wind_norm.numpy(), cmap="plasma", origin="lower")
        axes[1].set_title(wind_title)
        plt.colorbar(im1, ax=axes[1], label="|u|")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"step_{step:05d}.png"), dpi=80)
        plt.close(fig)
        np.save(os.path.join(out_dir, f"sand_{step:05d}.npy"), sh_np)
        # état complet pour --resume (écrasé à chaque sauvegarde ; écrit puis renommé pour ne jamais être à moitié)
        torch.save({"step": step, "sand": sand_heights.detach().cpu(), "vel": vel.detach().cpu(),
                    "sand_lost": sand_lost}, os.path.join(out_dir, "checkpoint.tmp"))
        os.replace(os.path.join(out_dir, "checkpoint.tmp"), os.path.join(out_dir, "checkpoint.pt"))

        if deformed:
            plot_xz_deformed(vel, grid, f"Tranche XZ (y={res_x // 2}) — step {step}",
                             os.path.join(out_dir, f"xz_stream_{step:05d}.png"), sh_np)
            continue

        y_mid = res_x // 2
        vel_np = vel.detach().cpu().numpy()
        vx_xz = 0.5 * (vel_np[0, :res_z, y_mid, :-1] + vel_np[0, :res_z, y_mid, 1:])
        vz_xz = 0.5 * (vel_np[2, :-1, y_mid, :res_x] + vel_np[2, 1:, y_mid, :res_x])
        x_arr = np.arange(res_x, dtype=np.float32)
        z_arr = np.arange(res_z, dtype=np.float32)

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        speed_xz = np.sqrt(vx_xz ** 2 + vz_xz ** 2) + 1e-8
        strm = ax2.streamplot(x_arr, z_arr, vx_xz, vz_xz,
                              color=speed_xz, cmap="plasma", linewidth=1.0, density=1.5)
        plt.colorbar(strm.lines, ax=ax2, label="|u|")

        sand_profile   = sh_np[y_mid, :]
        ground_profile = ground_heights_np[y_mid, :]
        ax2.fill_between(x_arr, ground_profile, ground_profile + sand_profile,
                         color="sandybrown", alpha=0.8, label="sable")
        ax2.fill_between(x_arr, 0, ground_profile,
                         color="sienna", alpha=0.9, label="sol")
        ax2.set_xlim(0, res_x - 1)
        ax2.set_ylim(0, res_z)
        ax2.set_xlabel("X"); ax2.set_ylabel("Z")
        ax2.set_title(f"Tranche XZ (y={y_mid}) — step {step}")
        ax2.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"xz_stream_{step:05d}.png"), dpi=80)
        plt.close(fig2)


print("Simulation terminée.")
print(f"Résultats dans : {out_dir}")
