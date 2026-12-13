"""Build an animated Blender scene (.blend) from a saved rollout.

With Blender:          blender -b -P render_blender.py -- outputs/breakdancing
With the bpy module:   python render_blender.py outputs/breakdancing

Writes <folder>/rollout.blend plus <folder>/rollout_cache/*.pc2, which hold the per-frame vertices.
The .blend points to the cache with a relative path, so keep the two side by side.
"""
import argparse
import ast
import math
from pathlib import Path
import struct
import sys

import numpy as np

# Same colors as render.py.
_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]
_BODY_COLOR = "#b8bfc7"
_FIRST_FRAME = 1


def to_blender(points: np.ndarray) -> np.ndarray:
    """Rotate Y-up simulation coordinates into Blender's Z-up frame."""
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


def read_render_settings(path: Path) -> dict:
    """Read the `render:` block of plan.yaml without PyYAML, which Blender's Python does not ship."""
    settings, inside = {}, False
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            inside = line.split("#")[0].strip() == "render:"
        elif inside:
            key, value = line.split("#")[0].split(":", 1)
            settings[key.strip()] = ast.literal_eval(value.strip())
    return settings


def split_surfaces(data) -> list[dict]:
    """One surface for the body and one per cloth component, each with compact vertex indices."""
    faces, body_faces, components = data["faces"], data["body_faces"], data["component_id"]
    if "face_component_id" in data:
        face_components = data["face_component_id"]
    else:
        face_components = components[faces[:, 0]]

    parts = [("Body", "body_positions", body_faces, _BODY_COLOR)] if len(body_faces) else []
    for comp in np.unique(face_components):
        color = _PALETTE[int(comp) % len(_PALETTE)]
        parts.append((f"Cloth {comp}", "positions", faces[face_components == comp], color))

    surfaces = []
    for name, key, triangles, color in parts:
        ids, local = np.unique(triangles, return_inverse=True)
        surfaces.append({
            "name": name, "key": key, "ids": ids, "faces": local.reshape(-1, 3), "color": color,
            "cache": name.lower().replace(" ", "_") + ".pc2",
        })
    return surfaces


def write_pc2(path: Path, positions: np.ndarray, ids: np.ndarray):
    """Write vertex positions as a PC2 point cache, streaming one frame at a time."""
    with path.open("wb") as handle:
        handle.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, len(ids), 0.0, 1.0, len(positions)))
        for frame in positions:
            handle.write(to_blender(frame[ids]).astype("<f4").tobytes())


def write_caches(arrays: dict, surfaces: list[dict], cache_dir: Path):
    if len(arrays["positions"]) < 2:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    for surface in surfaces:
        write_pc2(cache_dir / surface["cache"], arrays[surface["key"]], surface["ids"])


def _linear_rgba(color: str) -> tuple:
    srgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return (*linear.tolist(), 1.0)


def _smooth(track: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along time, so that the camera does not shake with the bounding box."""
    radius = int(math.ceil(3 * sigma))
    if radius == 0 or len(track) == 1:
        return track
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(track, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)], axis=1)


def _material(bpy, name: str, color: str, roughness: float):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = _linear_rgba(color)
    shader.inputs["Roughness"].default_value = roughness
    material.diffuse_color = _linear_rgba(color)
    return material


def _mesh_object(bpy, collection, name: str, vertices: np.ndarray, faces: np.ndarray, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.shade_smooth()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def build_scene(arrays: dict, surfaces: list[dict], render: dict, dt: float, output: Path, cache_dir: Path):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    frame_count = len(arrays["positions"])
    has_body = arrays["body_positions"].shape[1] > 0
    framing = arrays["body_positions"] if has_body else arrays["positions"]

    # Timeline.
    scene.frame_start = scene.frame_current = _FIRST_FRAME
    scene.frame_end = _FIRST_FRAME + frame_count - 1
    scene.render.fps = max(round(1.0 / dt), 1)
    scene.render.fps_base = scene.render.fps * dt
    scene.sync_mode = "FRAME_DROP"

    # Simulated surfaces, driven by the point caches.
    rollout = bpy.data.collections.new("Rollout")
    stage = bpy.data.collections.new("Stage")
    scene.collection.children.link(rollout)
    scene.collection.children.link(stage)
    for surface in surfaces:
        vertices = to_blender(arrays[surface["key"]][0, surface["ids"]])
        material = _material(bpy, surface["name"], surface["color"], 0.5 if surface["name"] == "Body" else 0.8)
        obj = _mesh_object(bpy, rollout, surface["name"], vertices, surface["faces"], material)
        if frame_count > 1:
            cache = obj.modifiers.new("Rollout", "MESH_CACHE")
            cache.cache_format = "PC2"
            cache.filepath = str(cache_dir / surface["cache"])
            cache.play_mode = "SCENE"
            cache.time_mode = "FRAME"
            cache.frame_start = _FIRST_FRAME
            cache.interpolation = "LINEAR"

    # Floor: the simulation has none, so it is placed close to the lowest point that the rollout usually reaches.
    if has_body:
        lowest = np.minimum(arrays["positions"][:, :, 1].min(1), framing[:, :, 1].min(1))
        height = float(np.percentile(lowest, 25)) - 0.002
        corners = np.array([[-20, -20, height], [20, -20, height], [20, 20, height], [-20, 20, height]])
        _mesh_object(bpy, stage, "Floor", corners, np.array([[0, 1, 2, 3]]), _material(bpy, "Floor", "#b5b5b5", 1.0))

    # Camera: same direction and vertical extent as render.py, in perspective, following the subject.
    if "center" in render:
        track = np.asarray(render["center"], dtype=float)[None]
    else:
        track = _smooth((framing.min(1) + framing.max(1)) / 2, sigma=0.25 / dt)
    track = to_blender(track)
    target = bpy.data.objects.new("Camera Target", None)
    target.empty_display_size = 0.1
    stage.objects.link(target)
    target.location = track[0]
    if len(track) > 1:
        for index, location in enumerate(track):
            target.location = location
            target.keyframe_insert("location", frame=_FIRST_FRAME + index)

    camera = bpy.data.cameras.new("Camera")
    camera.sensor_fit = "VERTICAL"
    camera.sensor_height = 24.0
    camera.lens = 50.0
    camera.clip_start = 0.01
    half_height = render.get("parallel_scale", max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1))
    direction = Vector(to_blender(np.array(render.get("direction", [0.0, 0.0, 3.0]), dtype=float))).normalized()
    camera_object = bpy.data.objects.new("Camera", camera)
    stage.objects.link(camera_object)
    camera_object.parent = target
    camera_object.location = direction * (half_height / math.tan(camera.angle_y / 2))
    camera_object.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    scene.camera = camera_object

    # Lighting: a soft key from above the camera's right shoulder, plus ambient.
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 3.0
    sun.angle = math.radians(8)
    sun_object = bpy.data.objects.new("Sun", sun)
    stage.objects.link(sun_object)
    azimuth = math.atan2(direction.x, -direction.y)
    sun_object.rotation_euler = (math.radians(45), 0.0, azimuth + math.radians(35))
    sun_object.location = track[0] + np.array([0.0, 0.0, 3.0])
    world = bpy.data.worlds.new("World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = 0.6

    # Output and viewport.
    scene.render.resolution_x, scene.render.resolution_y = render.get("resolution", [1080, 1080])
    scene.view_settings.view_transform = "Standard"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D" and screen.name == "Layout":
                area.spaces.active.shading.type = "MATERIAL"
                area.spaces.active.region_3d.view_perspective = "CAMERA"

    # Relative paths only resolve in a saved file: save once, make them relative, then save again (without a .blend1).
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)
    for obj in rollout.objects:
        for cache in obj.modifiers:
            cache.filepath = f"//{cache_dir.name}/{Path(cache.filepath).name}"
    bpy.ops.wm.save_mainfile(compress=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="Rollout output directory containing rollout.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output path (default: <folder>/rollout.blend)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing .blend")
    args = parser.parse_args(argv)

    output = (args.output or (args.folder / "rollout.blend")).resolve()
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = output.with_name(output.stem + "_cache")

    data = np.load(args.folder / "rollout.npz")
    render = read_render_settings(args.folder / "plan.yaml")
    arrays = {key: data[key] for key in ("positions", "body_positions")}
    surfaces = split_surfaces(data)

    write_caches(arrays, surfaces, cache_dir)
    build_scene(arrays, surfaces, render, float(data["dt"]), output, cache_dir)
    print(f"Saved {output} ({len(arrays['positions'])} frames, {len(surfaces)} meshes)", flush=True)


if __name__ == "__main__":
    main()
