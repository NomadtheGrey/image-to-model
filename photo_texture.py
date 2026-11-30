"""Project the input photo onto a generated mesh as a UV texture.

TripoSR paints vertex colors only, and the neural field smears them — the
Rubik's cube came back with watercolor stickers and a blue-heavy back. This
module takes the finished mesh and the SAME photo the model saw (background
removed, in the model frame) and stamps the photo's real pixels onto the
mesh as a texture map, so the faces the camera saw get photographic detail
instead of the field's blur.

How it works:
- The camera is the one TripoSR assumed for the input photo, calibrated
  Nov 30 from the cube by silhouette matching (IoU 0.887). Once pinned it
  is a constant — every model from this pipeline uses the same assumed camera.
- Each vertex is projected through that camera into the photo. Visibility
  is decided by ray casting from the camera: a vertex is visible only when
  the first thing the ray hits is (approximately) the vertex itself.
- Visible vertices get UVs at their photo pixel and their vertex color set
  to white, so the texture shows the pure photo color. Occluded vertices
  keep their original vertex color and point at a single white texel, so
  the unseen back keeps the field's hallucinated paint instead of smearing
  the photo across it.
- The original vertex-colored GLB is never touched: this writes a separate
  `_textured.glb` next to it.
"""
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

# TripoSR's assumed input camera, in the exported (Gradio-frame) mesh space.
# Calibrated 2026-11-30 from the Rubik's cube by silhouette matching
# (IoU 0.887 here, vs 0.84 at the 120-degree rotations and 0.77 at the
# earlier candidate). Once pinned it is a constant — every model from this
# pipeline uses the same assumed camera. The first calibration (64.5/29)
# was wrong: it divided by the along-axis coordinate instead of the depth,
# which puts the camera at the origin and mirrors half the mesh — the
# z-buffer caught it when visibility came back 674/31506. Color agreement
# against the mesh's own vertex colors was tried as a second signal and
# failed: the field's colors are a gray-blue wash on all six faces (mean
# saturation 26-36 everywhere), too smeared to arbitrate. The silhouette
# is the only signal that held up; the browser render of the textured cube
# is the final check that the stickers land on the flat faces, not the wedge.
CAMERA_AZIMUTH_DEG = 316.5
CAMERA_ELEVATION_DEG = -1.0
CAMERA_DISTANCE = 3.0

# A vertex counts as visible when the ray from the camera first hits within
# this fraction of the mesh's bounding-sphere radius of the vertex.
VISIBILITY_TOLERANCE_FRAC = 0.02


def camera_basis(azimuth_deg=CAMERA_AZIMUTH_DEG, elevation_deg=CAMERA_ELEVATION_DEG):
    """Orbit camera: position, and the camera-space axes, in mesh space."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    d = CAMERA_DISTANCE
    pos = d * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    z_cam = pos / d
    x_cam = np.cross([0, 1, 0], z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return pos, x_cam, y_cam, z_cam


def _project_points(verts, x_cam, y_cam, z_cam):
    """Perspective projection (focal 1) of mesh vertices into camera space.

    Returns (px, py, depth): px/py are the projected image-plane coords and
    depth is the distance from the camera along the viewing direction.
    The divisor is the depth (camera distance minus the along-axis
    coordinate), NOT the along-axis coordinate itself: dividing by v.z_cam
    puts the camera at the origin and mirrors half the mesh. That bug cost
    an afternoon of calibration (2026-11-30) before the z-buffer caught it.
    """
    xc = verts @ x_cam
    yc = verts @ y_cam
    zc = verts @ z_cam
    depth = CAMERA_DISTANCE - zc
    return xc / depth, yc / depth, depth


def _project_to_photo(verts, photo_rgba, x_cam, y_cam, z_cam):
    """Project vertices into the photo's pixel frame.

    Returns (col, row, zc): float pixel coordinates and camera-space depth.
    The projected convex hull's bounding box is mapped onto the photo's
    object bounding box (alpha > 0). This absorbs focal length and camera
    distance, which are degenerate with scale here — the two angles are the
    only things the calibration had to find.
    """
    px, py, zc = _project_points(verts, x_cam, y_cam, z_cam)
    pts = np.stack([px, py], axis=1)
    hull = ConvexHull(pts)
    hp = pts[hull.vertices]
    mn, mx = hp.min(axis=0), hp.max(axis=0)

    alpha = np.asarray(photo_rgba)[..., 3] > 0
    ys, xs = np.where(alpha)
    y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = alpha.shape

    # projected coords -> photo pixels (x right, y up in the frame)
    col = (px - mn[0]) / (mx[0] - mn[0]) * (x2 - x1) + x1
    row_up = (py - mn[1]) / (mx[1] - mn[1]) * (y2 - y1) + y1
    # image rows run top-down
    row = (h - 1) - row_up
    return col, row, zc


def _photo_uvs(verts, photo_rgba, x_cam, y_cam, z_cam):
    """Map every vertex to a (u, v) in the photo (glTF v=0 is the top)."""
    h, w = np.asarray(photo_rgba).shape[:2]
    col, row, _ = _project_to_photo(verts, photo_rgba, x_cam, y_cam, z_cam)
    u = np.clip(col / w, 0.0, 1.0)
    v = np.clip(row / h, 0.0, 1.0)
    return np.stack([u, v], axis=1)


def _visible_vertices(mesh, photo_rgba, x_cam, y_cam, z_cam):
    """Boolean per vertex: this vertex is the frontmost surface at its pixel.

    A small software z-buffer: every triangle is rasterized into the photo's
    pixel frame, keeping the nearest camera-space depth per pixel. A vertex
    is visible when its own depth matches the buffer at its pixel. This is
    the same question ray casting answers, but trimesh's ray intersector
    (rtree candidate arrays over a 63k-face mesh) blew the sandbox's memory
    twice — the rasterizer is dependency-free and runs in seconds.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    h, w = np.asarray(photo_rgba).shape[:2]
    col, row, zc = _project_to_photo(verts, photo_rgba, x_cam, y_cam, z_cam)

    # depth is distance from the camera, so the frontmost surface at a
    # pixel is the MINIMUM depth.
    depth = np.full((h, w), np.inf)
    c = col[faces]
    r = row[faces]
    z = zc[faces]
    # twice the signed screen area of each triangle
    den = (r[:, 1] - r[:, 2]) * (c[:, 0] - c[:, 2]) + (c[:, 2] - c[:, 1]) * (r[:, 0] - r[:, 2])
    for i in range(len(faces)):
        if abs(den[i]) < 1e-12:
            continue
        x0 = max(int(np.floor(c[i].min())), 0)
        x1 = min(int(np.ceil(c[i].max())), w - 1)
        y0 = max(int(np.floor(r[i].min())), 0)
        y1 = min(int(np.ceil(r[i].max())), h - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        xs = xs.ravel().astype(np.float64)
        ys = ys.ravel().astype(np.float64)
        w0 = ((r[i, 1] - r[i, 2]) * (xs - c[i, 2]) + (c[i, 2] - c[i, 1]) * (ys - r[i, 2])) / den[i]
        w1 = ((r[i, 2] - r[i, 0]) * (xs - c[i, 2]) + (c[i, 0] - c[i, 2]) * (ys - r[i, 2])) / den[i]
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        xs, ys = xs[inside], ys[inside]
        d = w0[inside] * z[i, 0] + w1[inside] * z[i, 1] + w2[inside] * z[i, 2]
        flat = (ys.astype(np.int64) * w + xs.astype(np.int64))
        np.minimum.at(depth.ravel(), flat, d)

    radius = np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)) / 2.0
    tol = max(VISIBILITY_TOLERANCE_FRAC * radius, 1e-3)
    cx = np.clip(np.round(col).astype(int), 0, w - 1)
    cy = np.clip(np.round(row).astype(int), 0, h - 1)
    buf = depth[cy, cx]
    return np.abs(zc - buf) < tol


def project_photo_texture(mesh, photo_rgba, texture_size=None,
                          azimuth_deg=None, elevation_deg=None):
    """Return a copy of `mesh` with the photo projected on as a UV texture.

    mesh: a trimesh.Trimesh (vertex colors expected; works without them).
    photo_rgba: PIL Image in RGBA, in the model frame — the same image the
        model saw after background removal (object centered, ~85% of frame).
    texture_size: max texture dimension; None keeps the photo's own size.
    azimuth_deg / elevation_deg: override the calibrated camera (default
        CAMERA_AZIMUTH_DEG / CAMERA_ELEVATION_DEG).

    The returned mesh carries TextureVisuals (UVs + the photo as its texture
    image). Visible vertices are painted white so the texture shows the pure
    photo color; occluded vertices keep their original vertex color and
    point at a white texel, so the unseen sides keep the field's paint.
    """
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh = mesh.copy()
    verts = np.asarray(mesh.vertices, dtype=np.float64)

    photo = photo_rgba.convert("RGBA")
    if texture_size is not None:
        w, h = photo.size
        scale = min(1.0, texture_size / max(w, h))
        if scale < 1.0:
            photo = photo.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    # Composite the photo over WHITE, not transparency: an opaque glTF
    # material reads the texture's RGB and ignores its alpha, so a
    # transparent texel renders as its RGB — black. The first version left
    # the background transparent and the unseen faces came back black in
    # the viewer; with a white backing, any texel outside the object (and
    # the white texel occluded vertices point at) multiplies the vertex
    # color by white, i.e. leaves it unchanged.
    tex = np.array(photo).copy()
    alpha = tex[..., 3:4].astype(np.float32) / 255.0
    tex[..., :3] = (tex[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    tex[..., 3] = 255
    texture_image = Image.fromarray(tex)

    cam_pos, x_cam, y_cam, z_cam = camera_basis(
        azimuth_deg if azimuth_deg is not None else CAMERA_AZIMUTH_DEG,
        elevation_deg if elevation_deg is not None else CAMERA_ELEVATION_DEG,
    )
    uvs = _photo_uvs(verts, photo, x_cam, y_cam, z_cam)
    visible = _visible_vertices(mesh, photo, x_cam, y_cam, z_cam)

    # occluded vertices -> the white texel (top-left corner of the texture)
    white_uv = np.array([0.5 / photo.size[0], 0.5 / photo.size[1]])
    uvs[~visible] = white_uv

    # vertex colors: visible -> white (texture shows pure photo color),
    # occluded -> original (multiplied by the white texel = unchanged)
    if getattr(mesh.visual, "vertex_colors", None) is not None:
        colors = np.array(mesh.visual.vertex_colors, dtype=np.uint8).copy()
    else:
        colors = np.full((len(verts), 4), 255, dtype=np.uint8)
    colors[visible] = [255, 255, 255, 255]

    out = trimesh.Trimesh(vertices=verts, faces=np.asarray(mesh.faces), process=False)
    visual = trimesh.visual.TextureVisuals(uv=uvs, image=texture_image)
    # COLOR_0 rides alongside the texture: the exporter writes it when the
    # visual's vertex_attributes hold "color" (TextureVisuals takes no
    # vertex_colors argument of its own).
    visual.vertex_attributes["color"] = colors
    out.visual = visual
    return out, {
        "visible_vertices": int(visible.sum()),
        "total_vertices": len(verts),
        "camera_azimuth_deg": azimuth_deg if azimuth_deg is not None else CAMERA_AZIMUTH_DEG,
        "camera_elevation_deg": elevation_deg if elevation_deg is not None else CAMERA_ELEVATION_DEG,
    }


def project_file(mesh_path, photo_path, output_path, texture_size=None,
                 azimuth_deg=None, elevation_deg=None):
    """Project the photo at `photo_path` onto the mesh at `mesh_path`.

    Writes a textured GLB to `output_path` and returns (output_path, stats).
    The input mesh file is never modified.
    """
    mesh = trimesh.load(mesh_path)
    photo = Image.open(photo_path)
    textured, stats = project_photo_texture(
        mesh, photo, texture_size=texture_size,
        azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
    )
    textured.export(output_path)
    return output_path, stats
