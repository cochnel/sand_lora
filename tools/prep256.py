# Prépare le test barkhane sur une grille 2x plus fine (256 cellules sur 40 m, cellules de 0,156 m) :
# - formes de 1286 (pas 10000..20000 tous les 2000) interpolées x2 (périodique, cubique), hauteurs EN CELLULES x2
#   (même hauteur en mètres) ;
# - vent de départ des références = référence à 128 (results/nn_barkhane) interpolée x2 sur chaque couche sigma
#   (mêmes 96 couches, même plafond en mètres, vitesses en cellules/unité de temps inchangées).
# usage : tools/prep256.py <dossier de sortie>
import os, sys
import numpy as np
import torch
from scipy.ndimage import zoom

out = sys.argv[1]
os.makedirs(os.path.join(out, "shapes"), exist_ok=True)
os.makedirs(os.path.join(out, "ref_init"), exist_ok=True)
for n in range(10000, 20001, 2000):
    h128 = np.load(f"results/sand_height_1286/sand_{n:05d}.npy").astype(np.float64)
    h256 = zoom(h128, 2, order=3, mode="grid-wrap") * 2.0                 # x2 en plan, x2 en cellules
    h256 = np.clip(h256, 0, None).astype(np.float32)
    np.save(os.path.join(out, "shapes", f"sand_{n:05d}.npy"), h256)
    v = torch.load(f"results/nn_barkhane/vel_ref_{n:05d}.pt").numpy()      # (3, 97, 129, 129)
    v = v[:, :, :128, :128]                                               # faces périodiques : 128 indépendantes
    v2 = np.stack([np.stack([zoom(v[c, k], 2, order=1, mode="grid-wrap") for k in range(v.shape[1])])
                   for c in range(3)])                                    # (3, 97, 256, 256)
    full = np.zeros((3, v.shape[1], 257, 257), np.float32)
    full[:, :, :256, :256] = v2
    full[:, :, 256, :256] = v2[:, :, 0, :]
    full[:, :, :, 256] = full[:, :, :, 0]
    torch.save(torch.from_numpy(full), os.path.join(out, "ref_init", f"vel_init_{n:05d}.pt"))
    print(f"forme {n}: H {h128.max() * 40 / 128:.2f} m (128) -> {h256.max() * 40 / 256:.2f} m (256), "
          f"sable {h128.sum() * (40 / 128) ** 3:.0f} -> {h256.sum() * (40 / 256) ** 3:.0f} m3", flush=True)
