# Mesures barkhane, définitions terrain (Hesp & Hastings 1998 via Courrech du Pont 2015) :
# H = hauteur max ; L = longueur dans l'axe du vent (ligne de la crête), pointe amont -> pied de la face d'avalanche, cornes exclues ;
# W = largeur entre les cornes (extension en y du sable > seuil) ; vitesse = avance de la crête.
import numpy as np, glob, sys
xp = sys.argv[1]; c = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3125; thr = 0.05
fs = sorted(glob.glob(f"results/sand_height_{xp}/sand_*.npy")); m0 = None; prev = None
print("step  mass%   H(m)  L_axe(m) W(m)  H/L   L/W   xcrest(m) v(m/1000pas)")
for f in fs:
    h = np.load(f) * c; s = int(f[-9:-4]); m = h.sum(); m0 = m0 or m
    iy, ix = np.unravel_index(h.argmax(), h.shape); row = h[iy]; on = np.where(row > thr)[0]
    if not len(on): print(s, "vide"); continue
    L = (on.max() - on.min() + 1) * c; ys = np.where((h > thr).any(1))[0]; W = (ys.max() - ys.min() + 1) * c
    H = h.max(); xc = ix * c; v = "" if prev is None else f"{(xc - prev[1]) / ((s - prev[0]) / 1000):.2f}"
    print(f"{s:5d} {100*m/m0:5.1f} {H:5.2f} {L:7.1f} {W:5.1f} {H/L:5.3f} {L/W:5.2f} {xc:7.1f} {v}"); prev = (s, xc)
