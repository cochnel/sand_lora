import json, subprocess, os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"; os.environ["OMP_NUM_THREADS"] = "8"
xp = sys.argv[1]; py = os.environ.get("SAND_LORA_PY", os.path.expanduser("~/miniconda3/envs/sand_lora_gpu/python.exe"))
p = json.load(open(f"results/sand_height_{xp}/params.json")); p["resume"] = True
args = []
for k, v in p.items():
    if v is None or v is False: continue
    args += [f"--{k}"] if v is True else [f"--{k}", str(v)]
subprocess.run([py, "-u", "simulation_rans_opti.py", *args], stdout=open(f"results/logs/xp{xp}_resume.log", "w"), stderr=subprocess.STDOUT)
