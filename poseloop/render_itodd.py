"""Synthetic ITODD-like images from the official CAD models (Blender / Cycles). Parts fall on a dark board, mostly one
class per scene, light source close to the camera.
The layout follows the public real validation images; no real image is used as pixels. usage: render_itodd.py out_dir
  first_scene n_scenes [views per scene]
writes out_dir/SSSSSS_VV.jpg (gray) and out_dir/SSSSSS.json: K and model-to-camera poses (mm). Boxes and visibility
  are added by label_itodd.py"""

from paths import BOP_DIR, WORK_DIR
import bpy
import bmesh
import cv2
import json
import math
import os
import sys
import time
import numpy as np
from mathutils import Matrix, Vector

M = BOP_DIR + "/itoddmv/models"
OUT, S0, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NV = int(sys.argv[4]) if len(sys.argv) > 4 else 4
os.makedirs(OUT, exist_ok=True)
U = 100.0
W, H = 1280, 960
TMP = f"/dev/shm/itodd_render_{os.getpid()}"
os.makedirs(TMP, exist_ok=True)
INFO = {int(k): v for k, v in json.load(open(M + "/models_info.json")).items()}
CL = sorted(INFO)
BOARDS = WORK_DIR + "/boards"


def boards(n=48, N=3072):
    os.makedirs(BOARDS, exist_ok=True)
    for i in range(n):
        p = f"{BOARDS}/b{i:03d}.png"
        if os.path.exists(p):
            continue
        r = np.random.default_rng(1000 + i)
        g = np.full((N, N), 0.45, np.float32)
        for k, a in ((4, 0.18), (12, 0.10), (48, 0.05), (300, 0.04)):
            g += cv2.resize(
                r.normal(0, a * r.uniform(0.3, 1.3), (k, k)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC
            )
        g += cv2.GaussianBlur(r.normal(0, 1, (N, N)).astype(np.float32), (0, 0), r.uniform(0.6, 1.6)) * r.uniform(
            0.02, 0.12
        )
        if r.random() < 0.5:
            # grain of wood or brushed plates
            g += cv2.blur(
                r.normal(0, 1, (N, N)).astype(np.float32), (1, 61) if r.random() < 0.5 else (61, 1)
            ) * r.uniform(0.1, 0.5)
        m = np.zeros((N, N), np.float32)
        # dirt, scratched paint, labels
        for _ in range(int(r.integers(0, 14))):
            c = r.uniform(0, N, 2)
            k = int(r.integers(8, 20))
            t = np.linspace(0, 2 * np.pi, k, False)
            q = (c + (r.uniform(8, 60) * r.uniform(0.4, 1.3, k))[:, None] * np.c_[np.cos(t), np.sin(t)]).astype(
                np.int32
            )
            cv2.fillPoly(m, [q], float(r.uniform(-0.4, 0.9)))
        for _ in range(int(r.integers(0, 12))):
            p0 = r.uniform(0, N, 2)
            a = r.uniform(0, np.pi)
            L = r.uniform(50, 1500)
            cv2.line(
                m,
                tuple(map(int, p0)),
                tuple(map(int, p0 + L * np.array([np.cos(a), np.sin(a)]))),
                float(r.uniform(-0.4, 0.5)),
                int(r.integers(1, 5)),
            )
        for _ in range(int(r.integers(0, 25))):
            c = tuple(map(int, r.uniform(0, N, 2)))
            R = int(r.uniform(5, 22))
            cv2.circle(m, c, R, float(r.uniform(-0.45, -0.1)), -1)
            cv2.circle(m, c, R, float(r.uniform(-0.1, 0.5)), 2)  # drill holes
        sp = np.zeros((N, N), np.float32)
        cs = r.uniform(0, N, (3, 2))
        # dust and chips
        for _ in range(int(np.exp(r.uniform(2, 6.5)))):
            c = cs[r.integers(3)] + r.normal(0, 350, 2) if r.random() < 0.5 else r.uniform(0, N, 2)
            cv2.ellipse(
                sp,
                tuple(map(int, c)),
                (int(np.exp(r.uniform(0, 2.2))), int(np.exp(r.uniform(0, 1.8)))),
                float(r.uniform(0, 180)),
                0,
                360,
                float(r.uniform(0.3, 1)),
                -1,
            )
        g = np.clip(g + cv2.GaussianBlur(m, (0, 0), 1.2), 0.02, 1) * 0.5
        g = np.maximum(g, cv2.GaussianBlur(sp, (0, 0), 0.7))
        cv2.imwrite(p, (np.clip(g, 0, 1) * 255).astype(np.uint8))


boards()
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
P = bpy.context.preferences.addons["cycles"].preferences
P.compute_device_type = "CUDA"
P.get_devices()
for d in P.devices:
    d.use = d.type != "CPU"
sc.render.engine = "CYCLES"
c = sc.cycles
c.device = "GPU"
c.samples = 28
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.03
c.use_denoising = True
c.denoiser = "OPENIMAGEDENOISE"
c.denoising_use_gpu = True
c.max_bounces = 4
c.caustics_reflective = c.caustics_refractive = False
c.sample_clamp_indirect = 4
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "16"
sc.view_settings.view_transform = "Raw"
sc.gravity = (0, 0, -30)
wd = bpy.data.worlds.new("w")
sc.world = wd
wd.use_nodes = True


def mesh(o):
    """CAD model in units of 100 mm, welded, smooth except at sharp edges; keeps the faces that look along each main
    axis"""
    n = f"obj{o}"
    if n in bpy.data.meshes:
        return bpy.data.meshes[n]
    bpy.ops.wm.ply_import(filepath=f"{M}/obj_{o:06d}.ply")
    ob = bpy.context.selected_objects[0]
    me = ob.data
    me.name = n
    me.use_fake_user = True
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-3)
    bmesh.ops.scale(bm, vec=(1 / U,) * 3, verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    v, f = [tuple(x.co) for x in me.vertices], [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(n)
    me.from_pydata(v, [], f)
    me.use_fake_user = True  # a new mesh: the normals stored in the file would smooth over every edge
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(28))
    return me


def material(n):
    m = bpy.data.materials.get(n)
    if m:
        return m
    m = bpy.data.materials.new(n)
    m.use_fake_user = True
    m.use_nodes = True
    N, K = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    t = N.new("ShaderNodeTexCoord")
    a = N.new("ShaderNodeTexNoise")
    a.name = "big"
    f = N.new("ShaderNodeTexNoise")
    f.name = "fine"
    mp = N.new("ShaderNodeMapping")
    mp.name = "map"
    inf = N.new("ShaderNodeObjectInfo")
    K.new(t.outputs["Object"], a.inputs["Vector"])
    K.new(t.outputs["Object"], mp.inputs["Vector"])
    K.new(mp.outputs["Vector"], f.inputs["Vector"])

    def ramp(nm, src, dst):  # value = lo + (hi - lo) * src
        q = N.new("ShaderNodeMapRange")
        q.name = nm
        K.new(src, q.inputs["Value"])
        K.new(q.outputs["Result"], dst)

    mix = N.new("ShaderNodeMath")
    mix.operation = "MULTIPLY"
    ramp("col", a.outputs["Fac"], mix.inputs[0])
    ramp("var", inf.outputs["Random"], mix.inputs[1])
    K.new(mix.outputs["Value"], b.inputs["Base Color"])
    ramp("rough", a.outputs["Fac"], b.inputs["Roughness"])
    u = N.new("ShaderNodeBump")
    u.name = "bump"
    K.new(f.outputs["Fac"], u.inputs["Height"])
    K.new(u.outputs["Normal"], b.inputs["Normal"])
    return m


def setmat(m, r, kind):
    N = m.node_tree.nodes
    b = N["Principled BSDF"]
    if kind == "dark":
        c, me, ro = np.exp(r.uniform(np.log(0.008), np.log(0.08))), float(r.random() < 0.3), r.uniform(0.25, 0.65)
    elif kind == "gray":
        c, me, ro = r.uniform(0.08, 0.5), float(r.random() < 0.5), r.uniform(0.35, 0.75)
    else:
        c, me, ro = r.uniform(0.45, 0.9), 1.0, r.uniform(0.15, 0.5)
    d = r.uniform(0, 0.5)
    v = r.uniform(0, 0.25)
    for n, lo, hi in (
        ("col", c * (1 - d), c * (1 + d)),
        ("var", 1 - v, 1 + v),
        ("rough", max(0.08, ro - r.uniform(0, 0.15)), ro + r.uniform(0, 0.15)),
    ):
        N[n].inputs["From Min"].default_value, N[n].inputs["From Max"].default_value = (
            (0.3, 0.7) if n != "var" else (0, 1)
        )
        N[n].inputs["To Min"].default_value, N[n].inputs["To Max"].default_value = lo, hi
    b.inputs["Metallic"].default_value = me
    b.inputs["Specular IOR Level"].default_value = r.uniform(0.2, 0.8)
    N["big"].inputs["Scale"].default_value = np.exp(r.uniform(0, 3))
    N["big"].inputs["Detail"].default_value = 4
    N["fine"].inputs["Scale"].default_value = np.exp(r.uniform(2.5, 4.5))
    N["fine"].inputs["Detail"].default_value = 2
    N["map"].inputs["Scale"].default_value = (1, 1, 1) if r.random() < 0.7 else tuple(r.permutation([1, 1, 0.03]))
    N["bump"].inputs["Strength"].default_value = r.uniform(0, 0.12)
    N["bump"].inputs["Distance"].default_value = 0.02


def boardmat():
    m = bpy.data.materials.new("board")
    m.use_nodes = True
    N, K = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    t = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.name = "map"
    i = N.new("ShaderNodeTexImage")
    i.name = "img"
    i.extension = "MIRROR"
    q = N.new("ShaderNodeMapRange")
    q.name = "col"
    q.clamp = False
    K.new(t.outputs["Object"], mp.inputs["Vector"])
    K.new(mp.outputs["Vector"], i.inputs["Vector"])
    K.new(i.outputs["Color"], q.inputs["Value"])
    K.new(q.outputs["Result"], b.inputs["Base Color"])
    return m


bd = bpy.data.meshes.new("board")
bd.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)])
BO = bpy.data.objects.new("board", bd)
sc.collection.objects.link(BO)
BM = boardmat()
bd.materials.append(BM)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.sensor_width = 36
cam.data.clip_start = 0.1
LI = []
for i in range(3):
    l = bpy.data.objects.new(f"l{i}", bpy.data.lights.new(f"l{i}", "AREA"))
    l.data.shape = "DISK"
    sc.collection.objects.link(l)
    LI.append(l)


def prim(r, k):
    """unlabelled distractor"""
    s = r.uniform(0.05, 0.5, 3)
    kind = r.integers(4)
    if kind == 0:
        bpy.ops.mesh.primitive_cube_add(size=1, scale=tuple(s * 1.2))
    elif kind == 1:
        bpy.ops.mesh.primitive_cylinder_add(radius=s[0] * 0.6, depth=s[1] * 2.5, vertices=48)
    elif kind == 2:
        bpy.ops.mesh.primitive_torus_add(major_radius=0.15 + s[0] * 0.7, minor_radius=0.02 + s[1] * 0.15)
    else:
        bpy.ops.mesh.primitive_cone_add(radius1=s[0] * 0.7, radius2=s[1] * 0.5, depth=s[2] * 2)
    ob = bpy.context.object
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.name = f"prim{k}"
    ob.data.materials.append(material("mprim"))
    return ob


def rq(r):
    q = r.normal(size=4)
    q /= np.linalg.norm(q)
    return q


def scene(s):
    r = np.random.default_rng([77, s])
    main = CL[s % len(CL)]
    u = r.random()
    d = INFO[main]["diameter"]
    cap = int(np.clip(0.75 * 312 * 234 / (0.5 * d * d), 1, 40))
    piled = False
    if u < 0.35:
        n = int(r.integers(1, 3))
    elif u < 0.7:
        n = int(r.integers(2, 7))
    else:
        n = int(r.integers(min(5, cap), cap + 1))
        piled = r.random() < 0.5
    n = min(n, max(cap, 2))
    L = [main] * n
    if r.random() < 0.2:
        L += [int(x) for x in r.choice([c for c in CL if INFO[c]["diameter"] < 180], int(r.integers(1, 5)))]
    obs = []
    for k, o in enumerate(L):
        ob = bpy.data.objects.new(f"o{k}", mesh(o))
        sc.collection.objects.link(ob)
        obs.append((ob, o))
    if r.random() < 0.15:
        obs += [(prim(r, k), 0) for k in range(int(r.integers(1, 5)))]
    # physics: spread out over the board, or dropped in layers on top of each other
    if sc.rigidbody_world:
        bpy.ops.rigidbody.world_remove()
    bpy.ops.rigidbody.world_add()
    rw = sc.rigidbody_world
    rw.substeps_per_frame = 12
    rw.solver_iterations = 20
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, 130
    col = bpy.data.collections.new("rb")
    rw.collection = col
    walls = []
    for x, y, sx, sy in (
        (2.05, 0, 0.1, 4),
        (-2.05, 0, 0.1, 4),
        (0, 1.65, 4.4, 0.1),
        (0, -1.65, 4.4, 0.1),
        (0, 0, 18, 18),
    ):
        me = bpy.data.meshes.new("wall")
        hh = 8.0 if sx != 18 else 0.5
        z0 = 0.0 if sx != 18 else -1.0
        v = [(a * sx / 2, b * sy / 2, z0 + c * 2 * hh) for a in (-1, 1) for b in (-1, 1) for c in (0, 1)]
        me.from_pydata(v, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
        w = bpy.data.objects.new("wall", me)
        w.location = (x, y, 0)
        w.hide_render = True
        sc.collection.objects.link(w)
        col.objects.link(w)
        w.rigid_body.type = "PASSIVE"
        w.rigid_body.collision_shape = "BOX" if sx != 18 else "CONVEX_HULL"
        w.rigid_body.friction = 0.8
        walls.append(w)
    pos = []
    spread = r.uniform(0.35, 1.0)
    for k, (ob, o) in enumerate(obs):
        dd = (INFO[o]["diameter"] if o else 60) / U
        best = None
        for _ in range(60):
            p = np.array(
                [r.uniform(-1, 1) * max(0.2, 1.45 - 0.45 * dd), r.uniform(-1, 1) * max(0.15, 1.08 - 0.45 * dd)]
            ) * (spread * 0.6 if piled else 1)
            q = min([np.linalg.norm(p - a[:2]) - 0.5 * (dd + a[2]) for a in pos] + [9])
            if best is None or q > best[0]:
                best = (q, p)
            if q > 0:
                break
        under = sum(a[2] for a in pos if np.linalg.norm(best[1] - a[:2]) < 0.5 * (dd + a[2]))
        pos.append((*best[1], dd))
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = rq(r)
        ob.location = (*best[1], 0.55 * dd + under + 0.05)
        col.objects.link(ob)
        b = ob.rigid_body
        b.type = "ACTIVE"
        b.collision_shape = "CONVEX_HULL"
        b.friction = 0.7
        b.restitution = 0.05
        b.use_margin = True
        b.collision_margin = 0.003
        b.linear_damping = 0.1
        b.angular_damping = 0.3
        b.mass = 1
    for f in range(1, 131):
        sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    mw = [ob.evaluated_get(dg).matrix_world.copy() for ob, _ in obs]
    bpy.ops.rigidbody.world_remove()
    for (ob, _), m in zip(obs, mw):
        ob.matrix_world = m
    for w in walls:
        me = w.data
        bpy.data.objects.remove(w)
        bpy.data.meshes.remove(me)
    bpy.data.collections.remove(col)
    sc.frame_set(1)
    bpy.context.view_layer.update()
    live = [m.translation.z > -0.2 and max(abs(m.translation.x), abs(m.translation.y)) < 3 for m in mw]
    V = []
    ctr = np.mean([[m.translation.x, m.translation.y] for m, a in zip(mw, live) if a] or [[0, 0]], 0)
    for v in range(NV):
        kinds = r.choice(["dark", "gray", "bright"], 3, p=[0.4, 0.35, 0.25])
        used = sorted({o for _, o in obs if o})
        # every class has one finish; some have machined faces
        for o in used:
            me = mesh(o)
            me.materials.clear()
            a, b_ = material(f"m{o}a"), material(f"m{o}b")
            me.materials.append(a)
            me.materials.append(b_)
            k = str(r.choice(["dark", "gray", "bright"], p=[0.38, 0.4, 0.22]))
            setmat(a, r, k)
            setmat(b_, r, "bright")
            idx = np.zeros(len(me.polygons), np.int32)
            if r.random() < 0.25:
                nr = np.zeros(len(me.polygons) * 3, np.float32)
                me.polygons.foreach_get("normal", nr)
                idx[np.abs(nr.reshape(-1, 3)[:, r.integers(3)]) > 0.97] = 1
            me.polygons.foreach_set("material_index", idx)
            me.update()
        if "mprim" in bpy.data.materials:
            setmat(bpy.data.materials["mprim"], r, str(r.choice(["dark", "gray", "bright"])))
        N = BM.node_tree.nodes
        i = r.integers(48)
        im = bpy.data.images.get(f"b{i:03d}.png") or bpy.data.images.load(f"{BOARDS}/b{i:03d}.png")
        im.colorspace_settings.name = "Non-Color"
        N["img"].image = im
        N["map"].inputs["Scale"].default_value = (1 / r.uniform(6, 9),) * 3
        N["map"].inputs["Location"].default_value = (*r.uniform(0, 1, 2), 0)
        N["map"].inputs["Rotation"].default_value = (0, 0, r.uniform(0, 6.28))
        alb = np.exp(r.uniform(np.log(0.02), np.log(0.25)))
        ct = r.uniform(0.3, 1)
        N["col"].inputs["From Min"].default_value, N["col"].inputs["From Max"].default_value = 0, 0.5
        N["col"].inputs["To Min"].default_value, N["col"].inputs["To Max"].default_value = alb * (1 - ct), alb * (
            1 + ct
        )
        bs = N["Principled BSDF"]
        bs.inputs["Roughness"].default_value = r.uniform(0.4, 0.9)
        bs.inputs["Specular IOR Level"].default_value = r.uniform(0.1, 0.6)
        z = (r.normal(730, 25) if r.random() < 0.7 else r.uniform(600, 1100)) / U
        f = 2998 * r.uniform(0.98, 1.02)
        cx, cy = 634 + r.normal(0, 12), 490 + r.normal(0, 12)
        tilt = np.deg2rad(abs(r.normal(0, 4)))
        az = r.uniform(0, 6.28)
        yaw = r.choice([0, math.pi]) + r.normal(0, 0.12)
        at = Vector((*(ctr * r.uniform(0, 0.6) + r.normal(0, 0.12, 2)), 0))
        D = Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)))
        Rm = D.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(yaw, 4, "Z")
        cam.matrix_world = Matrix.Translation(at + D * z) @ Rm
        cam.data.lens = f * 36 / W
        cam.data.shift_x = (W / 2 - cx) / W
        cam.data.shift_y = (cy - H / 2) / W
        # projector next to the camera, plus weak room light
        for j, l in enumerate(LI):
            on = j == 0 or r.random() < 0.35
            e = (r.uniform(0.2, 3.5) if j == 0 else r.uniform(5, 15)) * np.array(
                [math.cos(q := r.uniform(0, 6.28)), math.sin(q)]
            )
            p = cam.matrix_world @ Vector((e[0], e[1], r.uniform(-1, 1)))
            l.location = p
            l.rotation_mode = "QUATERNION"
            l.rotation_quaternion = (p - at).to_track_quat("Z", "Y")
            l.data.size = r.uniform(0.05, 0.9) if j == 0 else r.uniform(1, 6)
            l.data.energy = (3000 if j == 0 else 3000 * r.uniform(0.02, 0.5)) if on else 0
        wd.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
        wd.node_tree.nodes["Background"].inputs[1].default_value = r.uniform(0, 0.25) * (r.random() < 0.6)
        c.seed = int(r.integers(1 << 30))
        sc.render.filepath = TMP + "/r.exr"
        bpy.ops.render.render(write_still=True)
        g = cv2.imread(TMP + "/r.exr", cv2.IMREAD_UNCHANGED)[..., 1].astype(np.float32)
        g = np.nan_to_num(g, posinf=1e3)
        tg = np.exp(r.normal(np.log(42), 0.45)) / 255
        gm = r.uniform(1, 1.8)
        x = np.clip(g * tg**gm / max(np.median(g), 1e-6), 0, 1.6) ** (1 / gm)
        b = r.uniform(0, 1.1)
        if b > 0.35:
            x = cv2.GaussianBlur(x, (0, 0), b)
        x = x + r.normal(0, 1, x.shape) * np.sqrt(np.clip(x, 0, 1) * r.uniform(0, 4e-4) + r.uniform(0, 6e-5))
        fn = f"{s:06d}_{v:02d}.jpg"
        cv2.imwrite(f"{OUT}/{fn}", (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
        CV = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1))) @ cam.matrix_world.inverted()
        ps = []
        for (ob, o), m, a in zip(obs, mw, live):
            T = np.array(CV @ m)
            T[:3, 3] *= U
            if a:
                ps.append(dict(obj_id=o, prim=ob.name if not o else "", T=T[:3].round(6).tolist()))
        V.append(dict(file_name=fn, K=[f, 0, cx, 0, f, cy, 0, 0, 1], poses=ps))
    PM = {ob.name: np.array([x.co for x in ob.data.vertices]).round(4).tolist() for ob, o in obs if not o}
    PF = {ob.name: [list(p.vertices) for p in ob.data.polygons] for ob, o in obs if not o}
    json.dump(dict(scene=s, views=V, prim_v=PM, prim_f=PF), open(f"{OUT}/{s:06d}.json", "w"))
    for ob, o in obs:
        me = ob.data
        bpy.data.objects.remove(ob)
        if not o:
            bpy.data.meshes.remove(me)
    if len(bpy.data.images) > 12:
        [bpy.data.images.remove(i) for i in list(bpy.data.images) if i.name.startswith("b") and i is not N["img"].image]


os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
t0 = time.time()
done = 0
for s in range(S0, S0 + NS):
    if os.path.exists(f"{OUT}/{s:06d}.json"):
        continue
    scene(s)
    done += 1
    if done % 5 == 0 or done == 1:
        print(f"scene {s}: {(time.time() - t0) / (done * NV):.2f}s per image", flush=True)
print("RENDER_DONE", S0, NS, f"{(time.time() - t0) / max(1, done * NV):.2f}s per image", flush=True)
