# usage : python tools/run_from_params.py <xp_base> <xp_nouveau> '<json de modifications>'
# Relance simulation_rans_opti.py avec les paramètres de results/sand_height_<xp_base>/params.json modifiés.
import json, os, subprocess, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
py = os.path.expanduser("~/miniconda3/envs/sand_lora_gpu/python.exe")
base, xp = int(sys.argv[1]), int(sys.argv[2])
p = json.load(open(f"results/sand_height_{base}/params.json"))
p.update({"nb_xp": xp, "resume": False}); p.update(json.loads(sys.argv[3]))
args = []
for k, v in p.items():
    if v is None or v is False:
        continue
    args += [f"--{k}"] if v is True else [f"--{k}", str(v)]
print(" ".join(args), flush=True)
sys.exit(subprocess.run([py, "-u", "simulation_rans_opti.py", *args],
                        stdout=open(f"results/logs/xp{xp}.log", "w"), stderr=subprocess.STDOUT).returncode)
