"""Fermeture turbulente du flux : <|u|^2 u> ≈ (|U|^2 + 2 s2) U (u' isotrope 2D, s2 = <|u'|^2>).
Test 1 : s2 vrai (= <|u|^2> - |U|^2, Stable Fluids). Test 2 : s2 = (l |grad U|)^2, l calé sur 0.75 puis appliqué aux 3 autres."""
import numpy as np, torch
X = {"0,33": (1472, "poppema_g_0_33_up"), "0,5": (1473, "poppema_g_0_5"), "0,67": (1474, "poppema_g_0_67"), "0,75": (1465, "poppema_g_0_75")}
def dep(f): return -(np.gradient(f[0], axis=1) + np.gradient(f[1], axis=0))
def load(xp, gn):
    d = torch.load(f"results/sand_height_{xp}/flux_stats.pt", map_location="cpu"); g = np.load(f"heightmaps/256/{gn}.npy")
    c = lambda a: a.numpy()[..., -256:, -256:].astype(np.float64)
    return c(d["w"]), c(d["q"]), c(d["w2"]), g <= 0
def corr(a, b, m):
    m = m & np.isfinite(a) & np.isfinite(b); return np.corrcoef(a[m], b[m])[0, 1]
def gradn(W):
    return np.sqrt(sum(np.gradient(W[i], axis=j) ** 2 for i in range(2) for j in range(2)))
res = {}
for k, (xp, gn) in X.items():
    W, Q, W2, m = load(xp, gn); m2 = m.copy()
    # masque élargi : on retire 2 cellules autour des blocs (gradients faux au bord)
    from scipy.ndimage import binary_erosion; m2 = binary_erosion(m, iterations=2)
    U2 = (W ** 2).sum(0); B = dep(Q); A = dep(U2[None] * W)
    s2 = np.clip(W2 - U2, 0, None)
    C1 = dep((U2 + 2 * s2)[None] * W)
    res[k] = (W, B, m2, U2, s2)
    print(f"{k}: corr(A,B)={corr(A,B,m2):.2f}  corr(fermeture s2 vrai, B)={corr(C1,B,m2):.2f}")
W, B, m2, U2, s2 = res["0,75"]; G = gradn(W)
best = None
for l in [0.5, 1, 1.5, 2, 3, 4, 6, 8]:
    r = corr(dep((U2 + 2 * (l * G) ** 2)[None] * W), B, m2)
    print(f"  0,75 calage l={l} cellules : corr={r:.2f}  corr(s2 modèle, s2 vrai)={corr((l*G)**2, s2, m2):.2f}")
    if best is None or r > best[1]: best = (l, r)
l = best[0]; print("l retenu", l)
for k in ["0,33", "0,5", "0,67", "0,75"]:
    W, B, m2, U2, s2 = res[k]; G = gradn(W)
    print(f"{k}: fermeture l={l} : corr={corr(dep((U2 + 2 * (l * G) ** 2)[None] * W), B, m2):.2f}")
