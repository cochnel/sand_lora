# Vérification obligatoire avant lancement : tout en mètres, refuse si hors limites.
import numpy as np, os, sys
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
def precheck(p):
    L, n = p["domain_size"], p["res_x"]; c = L / n
    top = p.get("top") or p.get("res_z", 40); nz = p.get("res_z", 40); r = p.get("z_stretch", 1.0)
    h = np.load(os.path.join("heightmaps", str(n), p["heightmap"] + ".npy")) * c
    Hlid = top * c; Hfree = Hlid - h.mean()
    dz0 = Hfree * (r - 1) / (r ** nz - 1) if r != 1 else Hfree / nz
    relief = h.max() - np.median(h)
    rows = [("domaine", f"{L:.1f} m", ""), ("cellule", f"{c:.4f} m", ""), ("boîte de vent (plafond)", f"{Hlid:.1f} m", ""),
            ("1re couche de vent", f"{dz0:.3f} m", ""), ("sable : min / médiane / max", f"{h.min():.2f} / {np.median(h):.2f} / {h.max():.2f} m", ""),
            ("relief max / plafond", f"{relief / Hlid:.0%}", ""), ("Lsat", f"{p.get('sat_length', 0):.2f} m = {p.get('sat_length', 0) / c:.1f} cellules", ""),
            ("lecture du vent (epsilon)", f"{p.get('epsilon', 0):.2f} m", "")]
    errs = []
    if relief / Hlid > 0.15: errs.append(f"relief {relief:.2f} m = {relief/Hlid:.0%} du plafond (> 15 %)")
    if p.get("sat_length", 0) and p["sat_length"] / c < 2: errs.append("Lsat < 2 cellules")
    if Hlid < 12.0: errs.append(f"plafond {Hlid:.1f} m < 12 m")
    if dz0 > 0.1: errs.append(f"1re couche {dz0:.3f} m > 0.1 m (epsilon = 0.1 m dedans)")
    # --- bilan d'ordre de grandeur (règle 5) : obligatoire pour tout run long ---
    steps = p.get("steps", 0); tl = p.get("target_lambda"); tH = p.get("target_H"); asp = p.get("target_aspect", 0.07)
    if steps > 5000 and tl is None and tH is None:
        errs.append("run long (> 5000 pas) sans objectif déclaré : ajouter target_lambda (dune adulte, m) ou target_H (barkhane, m)")
    if tl is not None:
        Hexp = asp * tl; need = 1.2 * Hexp / 2; mean = h.mean()
        rows += [("objectif : dune adulte lambda", f"{tl:.1f} m -> H attendu {Hexp:.2f} m (H/lambda {asp})", ""),
                 ("sable moyen / nécessaire", f"{mean:.2f} / {need:.2f} m", ""), ("H attendu / plafond", f"{Hexp / Hlid:.0%}", "")]
        if mean < need: errs.append(f"pas assez de sable : {mean:.2f} m < {need:.2f} m pour une dune adulte de lambda = {tl} m")
        if Hexp / Hlid > 0.15: errs.append(f"dune adulte {Hexp:.2f} m = {Hexp/Hlid:.0%} du plafond (> 15 %)")
        if tl > L: errs.append(f"lambda visé {tl} m > domaine {L} m")
    if tH is not None and tH / Hlid > 0.15: errs.append(f"barkhane H {tH} m = {tH/Hlid:.0%} du plafond (> 15 %)")
    # --- règle 5 : tout run long doit citer un pilote TERMINÉ avec exactement la même physique ---
    if steps > 5000:
        import json, glob
        free = {"nb_xp", "steps", "save_every", "n_iter_init", "n_iter_reopti", "res_x", "domain_size", "heightmap",
                "resume", "pilot_xp", "target_lambda", "target_H", "target_aspect", "save_every_opti", "log_every"}
        px = p.get("pilot_xp")
        if px is None:
            errs.append("run long sans pilote : ajouter pilot_xp = numéro d'un pilote terminé avec la même physique")
        else:
            fp = f"results/sand_height_{px}/params.json"
            done = len(glob.glob(f"results/sand_height_{px}/sand_*.npy")) >= 2
            if not os.path.exists(fp) or not done:
                errs.append(f"pilote {px} introuvable ou pas terminé")
            else:
                q = json.load(open(fp)); diff = [k for k in set(p) | set(q) if k not in free and p.get(k) != q.get(k)]
                rows.append(("pilote", f"xp{px}" + (f" (différences : {diff})" if diff else " (même physique)"), ""))
                if diff: errs.append(f"physique différente du pilote {px} : {', '.join(f'{k}={p.get(k)} vs {q.get(k)}' for k in diff)}")
    print(f"=== PRECHECK xp{p['nb_xp']} ({p['heightmap']}) ===")
    for a, b, _ in rows: print(f"  {a:28s} {b}")
    for e in errs: print("  REFUS :", e)
    return not errs
