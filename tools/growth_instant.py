# Croissance INSTANTANÉE de chaque mode (analyse de stabilité linéaire avec le modèle complet) :
# lit multimode (petites vagues), vent convergé, UN pas de transport (sans avalanche, sans évolution),
# dh/dt projeté sur chaque mode k : R_k = dh_k / h_k  ->  sigma_k = Re(R_k) / dt_pas (par 10k pas),
# vitesse de migration c_k = -Im(R_k) / (k_onde * dt_pas). Re-mesuré après des itérations de vent en plus
# (contrôle de convergence). Aucun changement du code de simulation.
# usage : growth_instant.py <xp> '<json overrides>' <extra_chunks> <chunk_it>
import json, os, sys, runpy
sys.path.insert(0, os.getcwd())
import importlib.util
_spec = importlib.util.spec_from_file_location('precheck', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'precheck.py'))
_pc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_pc); precheck = _pc.precheck
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, torch

xp = int(sys.argv[1]); over = json.loads(sys.argv[2]); n_chunks = int(sys.argv[3]); chunk = int(sys.argv[4])
p = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_params.json"))); p.pop("resume", None)
p.update({"nb_xp": xp, "steps": 1}); p.update(over)
if not precheck(p): sys.exit(1)
argv = ["simulation_rans_opti.py"]
for k, v in p.items():
    if v is None or v is False: continue
    argv += [f"--{k}"] if v is True else [f"--{k}", str(v)]
sys.argv = argv
G = runpy.run_path("simulation_rans_opti.py", run_name="__main__")

L, n = p["domain_size"], p["res_x"]; c = L / n
h0 = G["sand_heights"]
if h0.shape[-1] == n + 2: h0 = h0[1:-1, 1:-1]
h0 = h0.clone()
prof0 = h0.mean(0).double().cpu().numpy() * c
H0 = np.fft.rfft(prof0 - prof0.mean())
K = [k for k in range(1, 17) if abs(H0[k]) > 0.2 * np.abs(H0[1:17]).max()]

def measure(vel, tag):
    g = G["ground_heights"]
    grid = G["make_grid"](g[1:-1, 1:-1], h0)
    w2 = G["make_wind2d_deformed"](vel, grid)
    sp = G["pad_sand"](h0.clone(), for_transport=True)
    new, _, _ = G["transport_paper"].erosion_deposition(
        sp, w2, G["dt_salt"], G["v_xp"] * p.get("ustar_scale", 1.0), G["m"], g + sp,
        periodic=True, slope_mu=p["slope_mu"], slope_vector=p.get("slope_vector", False),
        shadow_cells=0, outflow_x=False, sat_cells=G["sat_field"], ustar_t=p.get("ustar_threshold", 0.0))
    dprof = (new - h0).mean(0).double().cpu().numpy() * c
    D = np.fft.rfft(dprof)
    print(f"\n=== {tag} === lambda(m) | sigma (par 10k pas) | c (m par 1000 pas) | phase dh/h (deg)", flush=True)
    for k in K:
        R = D[k] / H0[k]; kw = 2 * np.pi * k / L
        print(f"{L/k:7.2f} | {R.real*1e4:+8.3f} | {-R.imag/kw*1e3:+8.4f} | {np.degrees(np.angle(R)):+7.1f}", flush=True)

vel = G["vel"]
measure(vel, "apres vent initial")
for i in range(n_chunks):
    vel = G["reopti"](vel, chunk)
    measure(vel, f"+{(i+1)*chunk} iterations de vent")
