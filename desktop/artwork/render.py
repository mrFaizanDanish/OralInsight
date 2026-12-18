"""Renders the pictures of the page from the meshes of teeth.py. Runs inside Blender (Cycles):

    blender -b -P render.py -- MESH_FOLDER OUT_FOLDER logo|arch [WIDTH] [SAMPLES]

logo.png and arch.png have a transparent background; arch.json holds where every tooth is in the picture (0 to 1).
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

given = sys.argv[sys.argv.index("--") + 1:]
MESHES, OUT, WHAT = Path(given[0]), Path(given[1]), given[2]
WIDTH, SAMPLES = int(given[3]) if len(given) > 3 else 900, int(given[4]) if len(given) > 4 else 64
MISSING = 46


def start():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cards = bpy.context.preferences.addons["cycles"].preferences
    cards.compute_device_type = "CUDA"
    cards.get_devices()
    for device in cards.devices:
        device.use = True
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling, scene.cycles.sample_clamp_indirect = False, 4
    scene.cycles.samples, scene.cycles.use_denoising = SAMPLES, True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - High Contrast"
    return scene


def material(name, colour, rough, under=0.0, under_colour=(1, 1, 1), coat=0.0, depth=1.0):
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    shader = made.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*colour, 1)
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Subsurface Weight"].default_value = under
    shader.inputs["Subsurface Radius"].default_value = under_colour
    shader.inputs["Subsurface Scale"].default_value = depth
    shader.inputs["Coat Weight"].default_value, shader.inputs["Coat Roughness"].default_value = coat, 0.06
    shader.inputs["IOR"].default_value = 1.55
    return made


def enamel(root_below=None):
    """White with a warm neck: the colour follows the height, as in a real tooth."""
    made = material("enamel", (0.86, 0.88, 0.86), 0.20, 0.35, (1.0, 0.75, 0.55), 0.55, 1.6)
    nodes, links = made.node_tree.nodes, made.node_tree.links
    place, split, ramp = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeMapRange")
    mix = nodes.new("ShaderNodeValToRGB")
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = (-2.5, 5.0) if root_below is None else root_below
    mix.color_ramp.elements[0].color, mix.color_ramp.elements[1].color = (0.74, 0.60, 0.40, 1), (0.87, 0.89, 0.88, 1)
    links.new(place.outputs["Object"], split.inputs[0])
    links.new(split.outputs["Z"], ramp.inputs["Value"])
    links.new(ramp.outputs[0], mix.inputs[0])
    links.new(mix.outputs[0], nodes["Principled BSDF"].inputs["Base Color"])
    return made


def load(name, look):
    data = np.load(MESHES / f"{name}.npz")
    points = data["points"][:, [0, 2, 1]] * np.array([1, -1, 1])          # y up to z up; the lip side looks to -y
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], data["faces"].tolist())
    mesh.update()
    mesh.shade_smooth()
    mesh.materials.append(look)
    return mesh


def put(scene, mesh, where=None):
    thing = bpy.data.objects.new(mesh.name, mesh)
    if where:
        thing.matrix_world = where
    scene.collection.objects.link(thing)
    return thing


def lamp(scene, at, towards, size, power, colour):
    light = bpy.data.lights.new("lamp", "AREA")
    light.size, light.energy, light.color = size, power, colour
    thing = put(scene, light)
    thing.location = at
    thing.rotation_euler = (Vector(towards) - Vector(at)).to_track_quat("-Z", "Y").to_euler()


def world(scene, colour, strength):
    scene.world = bpy.data.worlds.new("world")
    scene.world.use_nodes = True
    back = scene.world.node_tree.nodes["Background"]
    back.inputs[0].default_value, back.inputs[1].default_value = (*colour, 1), strength


def camera(scene, at, towards, lens):
    eye = bpy.data.cameras.new("eye")
    eye.lens = lens
    thing = put(scene, eye)
    thing.location = at
    thing.rotation_euler = (Vector(towards) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = thing
    return thing


def logo():
    scene = start()
    scene.render.resolution_x = scene.render.resolution_y = WIDTH
    put(scene, load("logo", enamel((-5.0, 0.5)))).rotation_euler = (0, 0, math.radians(24))
    world(scene, (0.65, 0.85, 0.85), 0.8)
    lamp(scene, (-22, -26, 34), (0, 0, 0), 12, 34000, (1.0, 0.97, 0.93))
    lamp(scene, (30, -14, 4), (0, 0, -2), 14, 9000, (0.45, 0.95, 0.90))
    lamp(scene, (8, 34, 18), (0, 0, 0), 14, 16000, (0.35, 0.95, 0.88))
    camera(scene, (0, -62, 27), (0, 0, -0.6), 100)
    scene.render.filepath = str(OUT / "logo.png")
    bpy.ops.render.render(write_still=True)


def arch():
    scene = start()
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, int(WIDTH * 0.80)
    look = enamel()
    meshes = {p.stem: load(p.stem, look) for p in MESHES.glob("*.npz") if p.stem not in ("logo", "gum")}
    places = json.loads((MESHES / "places.json").read_text())
    teeth = {}
    for fdi, place in places.items():
        along = Vector((place["along"][0], -place["along"][1], 0)).normalized()
        out = Vector((along.y, -along.x, 0))                              # towards the lip
        side = -1 if place["mirrored"] else 1
        turned = Matrix(((along.x * side, -out.x, 0, place["at"][0]), (along.y * side, -out.y, 0, -place["at"][1]), (0, 0, 1, 0), (0, 0, 0, 1)))
        if int(fdi) != MISSING:
            teeth[fdi] = put(scene, meshes[place["kind"]], turned)
    gum = material("gum", (0.010, 0.120, 0.116), 0.36, 0.25, (0.2, 1.0, 0.9), 0.25, 2.0)
    put(scene, load("gum", gum))
    world(scene, (0.30, 0.62, 0.62), 0.35)
    lamp(scene, (-60, -70, 95), (0, -20, 0), 45, 110000, (1.0, 0.97, 0.93))
    lamp(scene, (85, -30, 40), (0, -20, 0), 40, 42000, (0.45, 0.95, 0.90))
    lamp(scene, (0, 75, 45), (0, -15, 0), 50, 90000, (0.40, 0.95, 0.90))
    eye = camera(scene, (-30, -132, 118), (0.4, -21.5, -1.5), 78)
    bpy.context.view_layer.update()
    spots = {}
    for fdi, place in places.items():
        thing = teeth.get(fdi)
        if thing:
            corners = [thing.matrix_world @ v.co for v in list(thing.data.vertices)[::7] if v.co.z > 0.6]
        else:
            a, b = Vector((place["along"][0], -place["along"][1], 0)).normalized(), Vector((place["at"][0], -place["at"][1], 1.5))
            corners = [b + a * s * 4.6 + Vector((a.y, -a.x, 0)) * t * 4.2 for s in (-1, 1) for t in (-1, 1)]
        seen = [world_to_camera_view(scene, eye, c) for c in corners]
        spots[fdi] = [min(s.x for s in seen), 1 - max(s.y for s in seen), max(s.x for s in seen), 1 - min(s.y for s in seen)]
    (OUT / "arch.json").write_text(json.dumps(spots))
    scene.render.filepath = str(OUT / "arch.png")
    bpy.ops.render.render(write_still=True)


{"logo": logo, "arch": arch}[WHAT]()
