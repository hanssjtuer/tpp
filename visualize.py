#!/usr/bin/env python3
"""View the original mesh, segmentation colors and reference lines and cross-sections in Open3D."""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d

DEFAULT_MODEL = "/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply"

def parse_color(text: str) -> np.ndarray:
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected 'r,g,b' with 3 values in [0, 1]")
    return np.array(parts, dtype=float)


def ply_has_faces(path):
    if path.suffix.lower() != ".ply":
        return False
    with path.open("rb") as stream:
        for _ in range(1024):
            line = stream.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element face "):
                return int(line.split()[-1]) > 0
            if line == "end_header" or not line:
                break
    return False


def load_surface(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():
        raise ValueError(f"Model must contain triangle faces, use the original mesh PLY: {path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def tint_surface_from_overlay(mesh, foreground):
    """Transfer coincident overlay colours onto mesh vertices, retaining EVERY face."""
    if not foreground.has_colors():
        return 0
    color = np.asarray(foreground.colors)
    selected = np.ptp(color, axis=1) > .1
    if not selected.any():
        return 0

    def keys(points):
        xyz = np.array(points, dtype=np.float32, order="C", copy=True)
        xyz[xyz == 0] = 0
        return xyz.view(np.dtype((np.void, 12))).ravel()

    overlay_keys, indices = np.unique(keys(np.asarray(foreground.points)[selected]), return_index=True)
    vertex_keys = keys(np.asarray(mesh.vertices))
    locations = np.searchsorted(overlay_keys, vertex_keys)
    bounded = np.minimum(locations, len(overlay_keys) - 1)
    matched = (locations < len(overlay_keys)) & (overlay_keys[bounded] == vertex_keys)
    np.asarray(mesh.vertex_colors)[matched] = color[selected][indices[bounded[matched]]]
    return int(matched.sum())



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=str(Path(__file__).resolve().parent / "output/segmented.ply"))
    parser.add_argument("--context", nargs="?", const=DEFAULT_MODEL, metavar="MESH.ply",
                        help="overlay the original mesh; defaults to the project part")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--line-width", type=float, default=2.0)
    parser.add_argument("--background", type=parse_color, default=parse_color("0.1,0.1,0.1"))
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--screenshot", metavar="OUT.png", help="save the view and exit")
    args = parser.parse_args()
    for name in ("point_size", "line_width"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(name.replace("_", "-") + " must be positive and finite")
    path = Path(args.input)
    if not path.is_file():
        parser.error(f"input not found: {path}")

    scene = []
    cloud = None
    if ply_has_faces(path):
        geometry = load_surface(path)
        if args.no_color or not geometry.has_vertex_colors():
            geometry.paint_uniform_color([0.7, 0.7, 0.7])
        print(f"surface: {len(geometry.vertices)} vertices, {len(geometry.triangles)} triangles")
    elif path.name.endswith("_lines.ply"):
        geometry = o3d.io.read_line_set(str(path))
        if geometry.is_empty():
            parser.error(f"no lines found: {path}")
        if args.no_color or not geometry.has_colors():
            geometry.paint_uniform_color([0.0, 0.53, 0.92])
        print(f"lines: {len(geometry.lines)} segments")
    else:
        cloud = o3d.io.read_point_cloud(str(path))
        if cloud.is_empty():
            parser.error(f"no points found: {path}")
        if args.no_color or not cloud.has_colors():
            cloud.paint_uniform_color([0.7, 0.7, 0.7])
        geometry = cloud
        print(f"point cloud: {len(cloud.points)} points")
    scene.append(geometry)
    if args.context:
        context = load_surface(args.context)
        context.paint_uniform_color([0.35, 0.35, 0.35])
        if cloud is not None:
            painted = tint_surface_from_overlay(context, cloud)
            # The full mesh carries the segmentation colors; duplicate points are unnecessary.
            scene.remove(cloud)
            print(f"segmentation colors transferred to {painted} mesh vertices")
        scene.append(context)

    vis = o3d.visualization.Visualizer()
    if not vis.create_window(window_name=path.name, width=1280, height=800):
        raise RuntimeError("Cannot open the 3D window; run in a graphical desktop session")
    for item in scene:
        vis.add_geometry(item)
    options = vis.get_render_option()
    options.mesh_show_back_face = True
    options.background_color = args.background
    options.point_size = args.point_size
    options.line_width = args.line_width
    if args.context or ply_has_faces(path):
        view = vis.get_view_control()
        view.set_up([0, 0, 1])
        view.set_front([1, -1, .65])
        view.set_zoom(.7)
    if args.screenshot:
        for _ in range(30):
            vis.poll_events()
            vis.update_renderer()
        vis.capture_screen_image(args.screenshot, do_render=True)
    else:
        vis.run()
    vis.destroy_window()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
