# Longueur de la bulle (vent inversé) derrière la crête, sable figé, pour une viscosité donnée.
# usage : bubble_test.py <xp> '<json overrides>' <extra_it>
import json, os, sys, runpy, importlib.util
sys.path.insert(0, os.getcwd()); os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
_s = importlib.util.spec_from_file_location("precheck", os.path.join(os.path.dirname(os.path.abspath(__file__)), "precheck.py"))
_pc = importlib.util.module_from_spec(_s); _s.loader.exec_module(_pc)
import numpy as np
xp = int(sys.argv[1]); over = json.loads(sys.argv[2]); extra = int(sys.argv[3])
p = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_params.json"))); p.pop("resume", None)
p.update({"nb_xp": xp, "steps": 1}); p.update(over)
if not _pc.precheck(p): sys.exit(1)
argv = ["simulation_rans_opti.py"]
for k, v in p.items():
    if v is None or v is False: continue
    argv += [f"--{k}"] if v is True else [f"--{k}", str(v)]
sys.argv = argv
G = runpy.run_path("simulation_rans_opti.py", run_name="__main__")
c = p["domain_size"] / p["res_x"]; n = p["res_x"]
h = G["sand_heights"]; h = (h[1:-1, 1:-1] if h.shape[-1] == n + 2 else h).double().cpu().numpy() * c
prof = h.mean(0); ix = int(np.argmax(prof)); H = prof.max() - prof.min()
def bubble(vel, tag):
    u = vel[0][:, :n, :n].double().cpu().numpy()          # (couches, y, x)
    u0 = u[0].mean(0)                                       # 1re couche, moyenne en y
    xs = [(ix + i) % n for i in range(1, n)]
    L = 0
    for x in xs:
        if u0[x] < 0: L += 1
        elif L > 0: break
    nrev = int((u[:4] < 0).sum())
    print(f"[{tag}] H = {H:.2f} m | bulle (u<0 au sol, derrière la crête) = {L*c:.2f} m = {L*c/H:.1f} H | "
          f"u min au sol = {u0.min():+.3f} | cellules u<0 (4 couches) = {nrev}", flush=True)
vel = G["vel"]; bubble(vel, "vent initial")
vel = G["reopti"](vel, extra); bubble(vel, f"+{extra} it")
