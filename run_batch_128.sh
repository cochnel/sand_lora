#!/bin/bash
# Batch res 128, 2000 steps, sable torique (--sand_inflow periodic), vent lu à 0.8 m.
# Lancement : bash run_batch_128.sh   (depuis le dossier sand_lora)
# Logs : results/logs/xp<N>.log   Images : results/sand_height_<N>/
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=4
PY=~/miniconda3/envs/sand_lora/python.exe
COMMON="--res_x 128 --steps 2000 --grid deformed --transport paper --wind_bc profile \
--sand_inflow periodic --epsilon 0.8 --n_iter_init 500 --reopti_every 20 --n_iter_reopti 30 \
--log_every 500 --save_every 50 --save_every_opti 0"

#   xp  heightmap  inflow_speed  dt_salt_base
RUNS="30 gaussian 5 100
31 mounds   5 100
32 flat     3 100
33 flat     5 100
34 flat     8 100
35 flat     5 50
36 flat     5 200"

while read -r XP HM U DT; do
  $PY -u simulation_rans_opti.py --nb_xp $XP --heightmap $HM --inflow_speed $U --dt_salt_base $DT $COMMON \
    > results/logs/xp$XP.log 2>&1 &
done <<< "$RUNS"
wait

# GIF d'évolution par xp
$PY -c "
from PIL import Image; import glob
for xp in range(30, 37):
    fs = sorted(glob.glob(f'results/sand_height_{xp}/step_*.png'))
    if fs:
        ims = [Image.open(f).convert('RGB') for f in fs]
        ims[0].save(f'results/sand_height_{xp}/evolution.gif', save_all=True, append_images=ims[1:], duration=120, loop=0)
"
for XP in 30 31 32 33 34 35 36; do echo "xp$XP: $(grep -E 'Step|Error|Traceback' results/logs/xp$XP.log | tail -1)"; done
