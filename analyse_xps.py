"""Measure every xp with the same metrics and find single-parameter pairs.
run from sand_lora root."""
import glob, json, re, itertools
import numpy as np
from scipy import ndimage

KEYS = ["res_x", "domain_size", "top", "inflow_speed", "wind_bc", "mixing_z0", "epsilon", "ustar_scale",
        "slope_mu", "slope_vector", "shadow_radius", "avalanche_converge", "sand_inflow", "sand_outflow",
        "transport", "grid", "dt_salt_base", "reopti_every", "n_iter_reopti", "normal_smooth"]
DEF = {"domain_size": 10.0, "top": None, "mixing_z0": 0.0, "ustar_scale": 1.0, "slope_mu": 0.0, "slope_vector": False,
       "shadow_radius": 0.0, "avalanche_converge": False, "sand_outflow": False, "normal_smooth": 0.0,
       "wind_bc": "inflow", "sand_inflow": "none", "transport": "legacy", "grid": "regular", "epsilon": 0.1}
num = lambda f: int(re.findall(r"(\d+)\.npy", f)[0])

rows = []
for pj in glob.glob("results/sand_height_*/params.json"):
    p = json.load(open(pj)); xp = p["nb_xp"]
    if xp >= 900: continue
    fs = sorted(glob.glob(f"results/sand_height_{xp}/sand_*.npy"), key=num)
    if not fs: continue
    cfg = {k: p.get(k, DEF.get(k)) for k in KEYS}
    hm = p.get("heightmap") or "default"
    s = np.load(fs[-1]).squeeze(); s0 = np.load(fs[0]).squeeze()
    dx = cfg["domain_size"] / cfg["res_x"]
    r = dict(xp=xp, hm=hm, step=num(fs[-1]), cfg=cfg, dx=dx)
    d = s - s.mean(); H, W = d.shape
    P = np.abs(np.fft.fft2(d)) ** 2; P[0, 0] = 0
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.fftfreq(W)[None, :]; k = np.sqrt(kx ** 2 + ky ** 2)
    if hm.startswith("flat") or hm in ("noise", "sine_dunes", "mounds"):
        r["kind"] = "bed"
        r["lam_m"] = (P / np.where(k > 0, k, np.inf)).sum() / P.sum() * dx
        r["grid"] = P[k > 1 / 8].sum() / P.sum()
        r["trans"] = P[np.abs(kx) > np.abs(ky)].sum() / P.sum()
        r["rms_m"] = d.std() * dx
    else:
        r["kind"] = "pile"
        m0 = s0.sum(); m = s.sum()
        lab, n = ndimage.label(s > 0.05)
        if n == 0:
            r.update(WL=np.nan, bare=1.0, outside=np.nan, lost=1 - m / m0); rows.append(r); continue
        sz = ndimage.sum(s, lab, range(1, n + 1)); big = sz.argmax() + 1
        rr = np.where((lab == big).any(1))[0]; cc = np.where((lab == big).any(0))[0]
        r["WL"] = len(rr) / len(cc); r["W_m"] = len(rr) * dx
        r["bare"] = 1 - (s > 0.05).any(1).mean()
        r["outside"] = (m - sz.max()) / m
        r["lost"] = 1 - m / m0
        r["hW"] = s.max() * dx / (len(rr) * dx)
    rows.append(r)

rows.sort(key=lambda r: r["xp"])
print("=== BEDS (flat start) ===")
for r in rows:
    if r["kind"] != "bed": continue
    c = r["cfg"]
    print("xp%-3d %-12s st=%-6d res=%-3d L=%-4.0f eps=%-4s us=%-5s mix=%-6s bc=%-11s slope=%s%s out=%d | lam=%.2fm grid=%.2f trans=%.2f rms=%.2fm"
          % (r["xp"], r["hm"], r["step"], c["res_x"], c["domain_size"], c["epsilon"], c["ustar_scale"], c["mixing_z0"],
             c["wind_bc"], c["slope_mu"], "v" if c["slope_vector"] else "", c["sand_outflow"],
             r["lam_m"], r["grid"], r["trans"], r["rms_m"]))
print("=== PILES ===")
for r in rows:
    if r["kind"] != "pile": continue
    c = r["cfg"]
    print("xp%-3d %-14s st=%-6d res=%-3d L=%-4.0f eps=%-4s us=%-5s mix=%-6s bc=%-11s slope=%s%s out=%d | W/L=%.2f bare=%.2f outside=%.2f lost=%.2f"
          % (r["xp"], r["hm"], r["step"], c["res_x"], c["domain_size"], c["epsilon"], c["ustar_scale"], c["mixing_z0"],
             c["wind_bc"], c["slope_mu"], "v" if c["slope_vector"] else "", c["sand_outflow"],
             r["WL"], r["bare"], r.get("outside", np.nan), r["lost"]))

print("=== SINGLE-PARAMETER PAIRS (same heightmap) ===")
for a, b in itertools.combinations(rows, 2):
    if a["hm"] != b["hm"]: continue
    diff = [k for k in KEYS if a["cfg"][k] != b["cfg"][k] and k not in ("reopti_every", "n_iter_reopti")]
    if len(diff) == 1:
        k = diff[0]
        print("xp%d vs xp%d (%s): %s %s -> %s   steps %d/%d" % (a["xp"], b["xp"], a["hm"], k, a["cfg"][k], b["cfg"][k], a["step"], b["step"]))
