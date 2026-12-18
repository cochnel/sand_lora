# usage: tools/run_xp.py <xp> '<json overrides>' [--check]  -- base = tools/base_params.json (params of xp 1279), run from the repo root
import json, subprocess, os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"; os.environ["OMP_NUM_THREADS"] = "8"
py = os.environ.get("SAND_LORA_PY", os.path.expanduser("~/miniconda3/envs/sand_lora_gpu/python.exe"))
xp = int(sys.argv[1])
p = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_params.json"))); p.pop("resume", None)
p.update({"nb_xp": xp}); p.update(json.loads(sys.argv[2]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from precheck import precheck
if not precheck(p) or "--check" in sys.argv: sys.exit(1)
for _k in ("target_lambda", "target_H", "target_aspect", "pilot_xp"): p.pop(_k, None)
args = []
for k, v in p.items():
    if v is None or v is False: continue
    args += [f"--{k}"] if v is True else [f"--{k}", str(v)]
subprocess.run([py, "-u", "simulation_rans_opti.py", *args], stdout=open(f"results/logs/xp{xp}.log", "w"), stderr=subprocess.STDOUT)
