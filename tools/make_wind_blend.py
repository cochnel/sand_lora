# usage : blender -b --python tools/make_wind_blend.py -- <xp> <sortie.blend> [rendu.png]
# Fabrique un .blend prêt à ouvrir : dune (sable), blocs (sol), vent (lignes de courant), caméra, soleil,
# et le script tools/blender_sand_wind.py chargé dans l'éditeur de texte (panneau Sand / vent).
import bpy, sys, os, json
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
xp, out = int(argv[0]), argv[1]
png = argv[2] if len(argv) > 2 else None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = f"{ROOT}/results/sand_height_{xp}/".replace("\\", "/")
P = json.load(open(FOLDER + "params.json"))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

# script de la scène (dune + vent), FOLDER réglé sur cet xp
src = open(f"{ROOT}/tools/blender_sand_wind.py", encoding="utf-8").read()
import re
src = re.sub(r'FOLDER  = ".*?"', f'FOLDER  = "{FOLDER}"', src, count=1)
txt = bpy.data.texts.new("sand_wind.py"); txt.write(src)
exec(compile(src, "sand_wind.py", "exec"), {"__name__": "__main__"})
sc.sand_index = sc.bl_rna.properties["sand_index"].hard_max          # dernier pas de sable
dune = [o for o in bpy.data.objects if o.name.startswith("C:/")][0]

# matériau sable
ms = bpy.data.materials.new("sable"); ms.diffuse_color = (0.85, 0.62, 0.38, 1)
b = ms.node_tree.nodes.get("Principled BSDF")
if b: b.inputs["Base Color"].default_value = (0.85, 0.62, 0.38, 1); b.inputs["Roughness"].default_value = 0.9
dune.data.materials.clear(); dune.data.materials.append(ms)

# blocs (sol non érodable) : grille z = sol, faces gardées là où le sol > 0
if P.get("ground"):
    g = np.load(f"{ROOT}/heightmaps/{P['res_x']}/{P['ground']}.npy").astype(np.float32)
    H, W = g.shape
    r, c = np.mgrid[0:H, 0:W]
    verts = np.stack([c.ravel(), r.ravel(), g.ravel()], 1)
    q = (r[:-1, :-1] * W + c[:-1, :-1]).ravel()
    quads = np.stack([q, q + 1, q + W + 1, q + W], 1)
    keep = (g.ravel()[quads] > 0).any(1)
    me = bpy.data.meshes.new("Blocs"); me.from_pydata(verts.tolist(), [], quads[keep].tolist())
    ob = bpy.data.objects.new("Blocs", me); sc.collection.objects.link(ob)
    mb = bpy.data.materials.new("blocs"); mb.diffuse_color = (0.55, 0.2, 0.75, 1)
    bb = mb.node_tree.nodes.get("Principled BSDF")
    if bb: bb.inputs["Base Color"].default_value = (0.55, 0.2, 0.75, 1)
    me.materials.append(mb)
    ob.matrix_world = dune.matrix_world.copy()

# caméra + soleil
H, W = np.load(sorted(f for f in [FOLDER + x for x in os.listdir(FOLDER)] if "sand_0" in f)[0]).shape
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); sc.collection.objects.link(cam)
cam.location = (-0.35 * W, -0.45 * H, 0.55 * W); cam.rotation_euler = (1.05, 0, -0.62)
cam.data.lens = 30; sc.camera = cam
sun = bpy.data.objects.new("Soleil", bpy.data.lights.new("Soleil", "SUN")); sc.collection.objects.link(sun)
sun.rotation_euler = (0.7, 0.2, 0.8); sun.data.energy = 3
sc.world = bpy.data.worlds.new("ciel"); sc.world.color = (0.8, 0.85, 0.9)
sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys() else "BLENDER_EEVEE_NEXT"
sc.render.resolution_x, sc.render.resolution_y = 1280, 800

bpy.ops.wm.save_as_mainfile(filepath=out)
print("ENREGISTRE", out)
if png:
    sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.light = "STUDIO"
    sc.render.filepath = png; bpy.ops.render.render(write_still=True); print("RENDU", png)
