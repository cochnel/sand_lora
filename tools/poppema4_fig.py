"""Planche des dépôts Poppema (pas 0 -> 2000) : 4 sols x (énergie seule, réseau copié énergie, réseau copié Stable
Fluids [, xp1177 avec SF pour g_0_33]) + tableau : croissant devant, dépôts derrière les coins, masse."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
M, L = 14 / 128, 14
GR = ["poppema_g_0_33", "poppema_g_0_5", "poppema_g_0_67", "poppema_g_0_75"]
COLS = [("énergie seule", lambda s: 1329 if s == 0 else 1352 + s),
        ("U-Net copié énergie + LoRA", lambda s: 1364 + s), ("U-Net copié Stable Fluids + LoRA", lambda s: 1368 + s),
        ("A2 copié Stable Fluids + LoRA (ancien)", lambda s: 1348 + s), ("énergie + départ SF (xp1177)", lambda s: 1177 if s == 0 else None)]
fig, ax = plt.subplots(4, 5, figsize=(22, 17)); rows = []
for s, gname in enumerate(GR):
    g = np.load(f"heightmaps/128/{gname}.npy"); ys, xs = np.where(g > 0); x0, x1 = xs.min() * M, xs.max() * M
    for c, (name, fx) in enumerate(COLS):
        a = ax[s, c]; a.set_xticks([]); a.set_yticks([]); x = fx(s)
        f0, f2 = f"results/sand_height_{x}/sand_00000.npy", f"results/sand_height_{x}/sand_02000.npy"
        if x is None or not (os.path.exists(f0) and os.path.exists(f2)):
            a.set_title(f"{gname[8:]} — {name}\n(non disponible)", fontsize=9); a.axis("off"); continue
        h0, h2 = np.load(f0), np.load(f2); d = (h2 - h0) * M; d[g > 0] = np.nan
        a.imshow(d, origin="lower", cmap="RdBu_r", vmin=-0.3, vmax=0.3, extent=[0, L, 0, L])
        X = np.arange(128) * M; front = d[:, X < x0 - 0.3]; rear = d[:, (X > x1 + 0.5) & (X < x1 + 3.5)]
        rows.append((gname[8:], name, x, np.nanmax(front), np.nanmax(rear), 100 * (h2.sum() / h0.sum() - 1)))
        a.set_title(f"{gname[8:]} — {name} (xp{x})\ndevant max {rows[-1][3]:.2f} m, derrière max {rows[-1][4]:.2f} m", fontsize=9,
                    color="green" if "U-Net" in name else "black", fontweight="bold" if "U-Net" in name else "normal")
fig.suptitle("Poppema : variation de sable du pas 0 au pas 2000 (m ; rouge = dépôt, bleu = érosion ; blocs en blanc)", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.97]); os.makedirs("results/nn_poppema4", exist_ok=True)
plt.savefig("results/nn_poppema4/depots_4_poppema.png", dpi=70)
with open("results/nn_poppema4/depots_4_poppema.txt", "w", encoding="utf-8") as f:
    for r in rows:
        line = f"{r[0]:6s} | {r[1]:36s} | xp{r[2]} | dépôt devant max {r[3]:.2f} m | dépôt derrière max {r[4]:.2f} m | masse {r[5]:+.1f} %"
        print(line); f.write(line + "\n")
