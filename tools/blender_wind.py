# Blender : lignes de courant du vent sur la dune (à lancer dans Scripting APRÈS le script de la dune).
# Fichiers : results/sand_height_<xp>/wind_lines_<pas>.npz, faits par
#   python tools/export_streamlines.py <xp>
# Panneau « Wind » (onglet Sand de la vue 3D) : pas du vent, suivre le pas du sable, épaisseur, afficher.
# FOLDER et Z_SCALE doivent être les mêmes que dans le script de la dune.
import bpy
import numpy as np
import os
import glob

FOLDER  = "C:/Users/Nross/Documents/code/NN/sand_lora/results/sand_height_1531/"
Z_SCALE = 1.0
N_BINS  = 8          # couleurs de vitesse (bleu = lent, rouge = rapide)
OBJ     = "Wind"

WFILES = sorted(glob.glob(os.path.join(FOLDER, "wind_lines_*.npz")),
                key=lambda f: int(os.path.basename(f)[11:16]))
WSTEPS = [int(os.path.basename(f)[11:16]) for f in WFILES]
SFILES = sorted(glob.glob(os.path.join(FOLDER, "sand_*.npy")), key=lambda f: int(os.path.basename(f)[5:-4]))
if not WFILES:
    raise RuntimeError(f"aucun wind_lines_*.npz dans {FOLDER} : lancer tools/export_streamlines.py")


def get_dune():
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith("C:/"):
            return o
    raise RuntimeError("Aucune dune 'C:/...' trouvée")


def grid_to_local(mesh, H, W):
    """Même recherche d'orientation que le script de la dune ; renvoie f(col, ligne) -> (x, y) locaux."""
    n = len(mesh.vertices)
    co = np.empty(n * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    xs, ys = co[0::3], co[1::3]
    k = np.arange(n)
    def norm(v, N):
        return np.clip(np.rint((v - v.min()) / (v.max() - v.min()) * (N - 1)).astype(int), 0, N - 1)
    best = None
    for swap, (A, B) in enumerate(((ys, xs), (xs, ys))):
        for fr in (False, True):
            for fc in (False, True):
                r, c = norm(A, H), norm(B, W)
                if fr: r = H - 1 - r
                if fc: c = W - 1 - c
                score = ((r * W + c) == k).mean()
                if best is None or score > best[0]:
                    best = (score, swap, fr, fc)
    _, swap, fr, fc = best
    A, B = ((ys, xs), (xs, ys))[swap]
    def f(col, row):
        r = (H - 1 - row) if fr else row
        c = (W - 1 - col) if fc else col
        a = A.min() + r / (H - 1) * (A.max() - A.min())
        b = B.min() + c / (W - 1) * (B.max() - B.min())
        return (b, a) if swap == 0 else (a, b)          # swap 0 : A = y, B = x
    return f


def materials():
    mats = []
    for i in range(N_BINS):
        name = f"wind_speed_{i}"
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        t = i / max(N_BINS - 1, 1)
        col = (t, 0.25 + 0.5 * (1 - abs(2 * t - 1)), 1 - t, 1.0)
        m.diffuse_color = col
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = col
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = col
                bsdf.inputs["Emission Strength"].default_value = 0.5
        mats.append(m)
    return mats


def build(i):
    sc = bpy.context.scene
    z = np.load(WFILES[i])
    P, S = z["pts"], list(z["start"]) + [len(z["pts"])]
    H, W = (int(v) for v in z["shape"])
    dune = get_dune()
    to_xy = grid_to_local(dune.data, H, W)
    cu = bpy.data.curves.get(OBJ) or bpy.data.curves.new(OBJ, "CURVE")
    cu.dimensions = "3D"
    cu.splines.clear()
    cu.materials.clear()
    for m in materials():
        cu.materials.append(m)
    x0, _ = to_xy(0, 0); x1, _ = to_xy(1, 0)
    cu.bevel_depth = sc.wind_thickness * abs(x1 - x0)          # épaisseur en cellules
    cu.bevel_resolution = 2
    vmax = float(P[:, 3].max())
    stride = max(1, sc.wind_stride)
    for a, b in zip(S[:-1], S[1:]):
        L = P[a:b:stride]
        bins = np.minimum((L[:, 3] / vmax * N_BINS).astype(int), N_BINS - 1)
        cut = np.flatnonzero(np.diff(bins)) + 1                     # un morceau par classe de vitesse
        for seg in np.split(np.arange(len(L)), cut):
            if len(seg) < 1:
                continue
            seg = np.append(seg, min(seg[-1] + 1, len(L) - 1))     # recouvre le morceau suivant
            sp = cu.splines.new("POLY")
            sp.points.add(len(seg) - 1)
            xy = [to_xy(L[j, 0], L[j, 1]) for j in seg]
            co = np.array([(x, y, L[j, 2] * Z_SCALE, 1.0) for (x, y), j in zip(xy, seg)], np.float32)
            sp.points.foreach_set("co", co.ravel())
            sp.material_index = int(bins[seg[0]])
    ob = bpy.data.objects.get(OBJ) or bpy.data.objects.new(OBJ, cu)
    if ob.name not in sc.collection.all_objects:
        sc.collection.objects.link(ob)
    ob.matrix_world = dune.matrix_world.copy()
    ob.hide_viewport = ob.hide_render = not sc.wind_show
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


def nearest_wind(sand_i):
    s = int(os.path.basename(SFILES[min(sand_i, len(SFILES) - 1)])[5:-4])
    return int(np.argmin([abs(w - s) for w in WSTEPS]))


def on_change(self, context):
    build(context.scene.wind_index)


def follow(*_):
    sc = bpy.context.scene
    if sc.wind_follow_sand and hasattr(sc, "sand_index"):
        j = nearest_wind(sc.sand_index)
        if sc.wind_index != j:
            sc.wind_index = j


class VIEW3D_PT_wind(bpy.types.Panel):
    bl_label = "Wind"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sand"
    def draw(self, context):
        sc = context.scene
        col = self.layout.column()
        col.prop(sc, "wind_show")
        col.prop(sc, "wind_index", text="Vent", slider=True)
        col.label(text=f"pas {WSTEPS[sc.wind_index]}  ({len(WFILES)} fichiers)")
        col.prop(sc, "wind_follow_sand")
        col.prop(sc, "wind_thickness")
        col.prop(sc, "wind_stride")


bpy.types.Scene.wind_index = bpy.props.IntProperty(name="Wind step", min=0, max=len(WFILES) - 1,
                                                   default=len(WFILES) - 1, update=on_change)
bpy.types.Scene.wind_show = bpy.props.BoolProperty(name="Afficher le vent", default=True, update=on_change)
bpy.types.Scene.wind_follow_sand = bpy.props.BoolProperty(name="Suivre le pas du sable", default=True)
bpy.types.Scene.wind_thickness = bpy.props.FloatProperty(name="Épaisseur (cellules)", default=0.3,
                                                         min=0.01, max=5.0, update=on_change)
bpy.types.Scene.wind_stride = bpy.props.IntProperty(name="1 point sur", default=2, min=1, max=20,
                                                    update=on_change)
try:
    bpy.utils.unregister_class(VIEW3D_PT_wind)
except RuntimeError:
    pass
bpy.utils.register_class(VIEW3D_PT_wind)

hs = bpy.app.handlers.frame_change_post
for f in [f for f in hs if f.__name__ == "follow"]:
    hs.remove(f)
hs.append(follow)
bpy.msgbus.clear_by_owner(OBJ)
if hasattr(bpy.types.Scene, "sand_index"):          # curseur « Step » du panneau Sand (script de la dune)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Scene, "sand_index"), owner=OBJ, args=(), notify=follow)

build(bpy.context.scene.wind_index)
