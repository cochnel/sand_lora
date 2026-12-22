#!/bin/bash
# Lance une commande GPU seulement quand moins de 2 calculs tournent (règle : 2 au maximum).
# usage : tools/gpu_wait_run.sh <commande ...>      (depuis la racine du dépôt)
# GPU_MAX=1 : attend que le GPU soit vide (mesures de temps propres). Défaut 2.
# Comptage illisible (vide, erreur) = on attend, jamais on lance.
# Verrou : un seul lanceur à la fois vérifie et démarre (le verrou est gardé 60 s, le temps que le
# nouveau calcul apparaisse dans la liste des processus) -> deux lancements simultanés ne font pas 3 calculs.
LOCK=/tmp/sand_lora_gpu_lock
count() {
  powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -match 'simulation_rans_opti|nn_wind_A|nn_battery|growth_instant|bubble_test' }).Count" | tr -d '\r\n '
}
while true; do
  if mkdir "$LOCK" 2>/dev/null; then
    n=$(count)
    if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -lt "${GPU_MAX:-2}" ]; then break; fi
    rmdir "$LOCK"
  elif [ -n "$(find "$LOCK" -maxdepth 0 -mmin +5 2>/dev/null)" ]; then
    rmdir "$LOCK"                                   # verrou orphelin (> 5 min)
  fi
  sleep 30
done
( sleep 60; rmdir "$LOCK" 2>/dev/null ) &
echo "place libre $(date) ($n calcul(s) en cours) -> $*"
exec "$@"
