import bpy
import numpy as np
import os
import glob

## EXAMPLE OF PLAUSIBLE SIMS
## DESERT: 88
## BARCHAN: 95 (VANISHING), 1148
## TRANSVERSE 88 1250
## POPPEMA 1127
## POPPEMA + VENT 3D : 1545 (0.75, vent tous les 1000 pas), 1531 (vent au pas 8000)
## Vent : lancer d'abord  python tools/export_streamlines.py <xp>  (écrit wind_lines_<pas>.npz)

FOLDER  = "C:/Users/Nross/Documents/code/NN/sand_lora/results/sand_height_1545/"
Z_SCALE = 1.0

#FILES = sorted(glob.glob(os.path.join(FOLDER, "sand_*.npy")))
FILES = sorted(glob.glob(os.path.join(FOLDER, "sand_*.npy")),
               key=lambda f: int(os.path.basename(f)[5:-4]))
N_STEPS = len(FILES)
_cache = {}
_map = {}

# ---------------------------------------------------------------- vent
WFILES = sorted(glob.glob(os.path.join(FOLDER, "wind_lines_*.npz")),
                key=lambda f: int(os.path.basename(f)[11:16]))
WSTEPS = [int(os.path.basename(f)[11:16]) for f in WFILES]
N_BINS = 8          # couleurs de vitesse (bleu = lent, rouge = rapide)
WIND_OBJ = "Wind"


def load_height(i):
    f = FILES[i]
    if f not in _cache:
        _cache[f] = np.squeeze(np.load(f)).astype(np.float32)
    return _cache[f]

STATUS = {}

def get_dune():
    """Dune 'C:/...' avec autant de sommets que la grille (H x W) ; sinon en crée une (x = colonne, y = ligne)."""
    H, W = load_height(0).shape
    others = []
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith("C:/"):
            if len(o.data.vertices) == H * W:
                STATUS["dune"] = f"{o.name[-40:]} ({H}x{W})"
                return o
            others.append(o)
    name = f"C:/sand_lora_grid_{H}x{W}"
    me = bpy.data.meshes.new(name)
    r, c = np.mgrid[0:H, 0:W]
    verts = np.stack([c.ravel(), r.ravel(), np.zeros(H * W)], 1).astype(np.float32)
    q = (r[:-1, :-1] * W + c[:-1, :-1]).ravel()
    faces = np.stack([q, q + 1, q + W + 1, q + W], 1)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for o in others:                                   # ancienne dune d'une autre résolution : cachée
        if o.data.materials and not me.materials:
            me.materials.append(o.data.materials[0])
        o.hide_viewport = o.hide_render = True
    STATUS["dune"] = f"créée {name[3:]} (ancienne : {len(others)} cachée(s))"
    return ob

def best_orientation(mesh, H, W):
    """(idx, swap, fr, fc) : pixel de chaque sommet + orientation trouvée (swap 0 : lignes = y)."""
    key = (mesh.name, H, W)
    if key in _map:
        return _map[key]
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
                idx = r * W + c
                score = (idx == k).mean()
                if best is None or score > best[0]:
                    best = (score, idx, swap, fr, fc,
                            (float(A.min()), float(A.max()), float(B.min()), float(B.max())))
    _map[key] = best[1:]
    return best[1:]

def pixel_of_vertex(mesh, H, W):
    return best_orientation(mesh, H, W)[0]

def apply_step(i):
    mesh = get_dune().data
    h = load_height(i)
    H, W = h.shape
    idx = pixel_of_vertex(mesh, H, W)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co[2::3] = h.ravel()[idx] * Z_SCALE
    mesh.vertices.foreach_set("co", co)
    mesh.update()
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()

def on_index_change(self, context):
    apply_step(self.sand_index)
    wind_follow(context.scene)

def frame_handler(scene, depsgraph=None):
    if scene.sand_follow_timeline:
        i = min(max(scene.frame_current - 1, 0), N_STEPS - 1)
        if scene.sand_index != i:
            scene.sand_index = i


# ---------------------------------------------------------------- vent : lignes de courant
def grid_to_local(mesh, H, W):
    """(colonne, ligne) de la grille -> (x, y) locaux de la dune, même orientation que les hauteurs."""
    _, swap, fr, fc, (a0, a1, b0, b1) = best_orientation(mesh, H, W)
    def f(col, row):
        r = (H - 1 - row) if fr else row
        c = (W - 1 - col) if fc else col
        a = a0 + r / (H - 1) * (a1 - a0)
        b = b0 + c / (W - 1) * (b1 - b0)
        return (b, a) if swap == 0 else (a, b)
    return f

def wind_materials():
    mats = []
    for i in range(N_BINS):
        name = f"wind_speed_{i}"
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        t = i / max(N_BINS - 1, 1)
        col = (t, 0.25 + 0.5 * (1 - abs(2 * t - 1)), 1 - t, 1.0)
        m.diffuse_color = col
        if m.node_tree is None:
            m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
        if bsdf:
            bsdf.inputs["Base Color"].default_value = col
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = col
                bsdf.inputs["Emission Strength"].default_value = 0.5
        mats.append(m)
    return mats

def build_wind(i):
    sc = bpy.context.scene
    ob = bpy.data.objects.get(WIND_OBJ)
    if not WFILES:
        return
    z = np.load(WFILES[i])
    P, S = z["pts"], list(z["start"]) + [len(z["pts"])]
    H, W = (int(v) for v in z["shape"])
    dune = get_dune()
    to_xy = grid_to_local(dune.data, H, W)
    cu = bpy.data.curves.get(WIND_OBJ) or bpy.data.curves.new(WIND_OBJ, "CURVE")
    cu.dimensions = "3D"
    cu.splines.clear()
    cu.materials.clear()
    for m in wind_materials():
        cu.materials.append(m)
    x0, y0 = to_xy(0, 0); x1, y1 = to_xy(1, 0)
    cu.bevel_depth = sc.wind_thickness * float(np.hypot(x1 - x0, y1 - y0))   # épaisseur en cellules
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
    if ob is None:
        ob = bpy.data.objects.new(WIND_OBJ, cu)
    if ob.name not in sc.collection.all_objects:
        sc.collection.objects.link(ob)
    ob.matrix_world = dune.matrix_world.copy()
    ob.hide_viewport = ob.hide_render = not sc.wind_show
    STATUS["vent"] = f"{len(cu.splines)} morceaux, pas {WSTEPS[i]}"
    print(f"[vent] {STATUS['vent']} ; dune {STATUS.get('dune')}")
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()

def wind_follow(scene):
    """[Suivre le pas du sable] vent enregistré le plus proche du pas de sable affiché."""
    if not WFILES or not scene.wind_follow_sand:
        return
    s = int(os.path.basename(FILES[scene.sand_index])[5:-4])
    j = int(np.argmin([abs(w - s) for w in WSTEPS]))
    if scene.wind_index != j:
        scene.wind_index = j

def on_wind_change(self, context):
    try:
        build_wind(context.scene.wind_index)
    except Exception as e:                              # visible dans le panneau au lieu d'échouer en silence
        STATUS["vent"] = f"ERREUR {type(e).__name__}: {e}"[:80]
        print(STATUS["vent"])


class VIEW3D_PT_sand(bpy.types.Panel):
    bl_label = "Sand"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sand"
    def draw(self, context):
        sc = context.scene
        col = self.layout.column()
        col.prop(sc, "sand_index", text="Step", slider=True)
        col.label(text=os.path.basename(FILES[sc.sand_index]))
        col.prop(sc, "sand_follow_timeline")
        col.separator()
        if not WFILES:
            col.label(text="Vent : aucun wind_lines_*.npz")
            col.label(text="-> tools/export_streamlines.py")
            return
        col.label(text=f"Dune : {STATUS.get('dune', '?')}")
        col.label(text=f"Vent : {STATUS.get('vent', 'pas encore construit')}")
        col.prop(sc, "wind_show")
        col.prop(sc, "wind_index", text="Pas du vent", slider=True)
        col.label(text=f"vent au pas {WSTEPS[sc.wind_index]}  ({len(WFILES)} fichiers)")
        col.prop(sc, "wind_follow_sand")
        col.prop(sc, "wind_thickness")
        col.prop(sc, "wind_stride")

bpy.types.Scene.sand_index = bpy.props.IntProperty(
    name="Sand step", min=0, max=N_STEPS - 1, default=0, update=on_index_change)
bpy.types.Scene.sand_follow_timeline = bpy.props.BoolProperty(
    name="Suivre la timeline", default=False)
bpy.types.Scene.wind_index = bpy.props.IntProperty(
    name="Wind step", min=0, max=max(len(WFILES) - 1, 0), default=0, update=on_wind_change)
bpy.types.Scene.wind_show = bpy.props.BoolProperty(
    name="Afficher le vent", default=True, update=on_wind_change)
bpy.types.Scene.wind_follow_sand = bpy.props.BoolProperty(
    name="Suivre le pas du sable", default=True)
bpy.types.Scene.wind_thickness = bpy.props.FloatProperty(
    name="Épaisseur (cellules)", default=0.3, min=0.01, max=5.0, update=on_wind_change)
bpy.types.Scene.wind_stride = bpy.props.IntProperty(
    name="1 point sur", default=2, min=1, max=20, update=on_wind_change)

try:
    bpy.utils.unregister_class(VIEW3D_PT_sand)
except RuntimeError:
    pass
bpy.utils.register_class(VIEW3D_PT_sand)

hs = bpy.app.handlers.frame_change_post
for f in [f for f in hs if f.__name__ == "frame_handler"]:
    hs.remove(f)
hs.append(frame_handler)

bpy.context.scene.frame_end = N_STEPS
bpy.context.scene.sand_index = 0
apply_step(0)
wind_follow(bpy.context.scene)
on_wind_change(None, bpy.context)
