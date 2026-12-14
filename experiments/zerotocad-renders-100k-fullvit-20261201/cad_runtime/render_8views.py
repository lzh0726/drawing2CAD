"""Pure-CPU OCCT/NumPy/PIL 8-view B-Rep renderer calibrated to ADSKAILab/Zero-To-CAD renders.

Zero OpenGL/X11/EGL/OSMesa dependencies — works cleanly inside offline bwrap sandboxes.
Produces 8 x 256x256 RGB orthographic views with warm bronze Phong shading and hidden-line-removed
black B-Rep wireframe edges on a white background.
"""
import io
import math
import numpy as np
from PIL import Image


# Exact 8 cube-corner camera directions calibrated to ADSKAILab/Zero-To-CAD image_0..7
DEFAULT_CAM_DIRS = [
    (1.0, -1.0, 1.0),
    (-1.0, -1.0, 1.0),
    (-1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
    (1.0, 1.0, -1.0),
    (1.0, -1.0, -1.0),
    (-1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
]


def tessellate_shape(shape, linear_deflection: float = 0.006, angular_deflection: float = 0.22):
    """Extract triangulated mesh (verts, tris, face_normals) and discretized B-Rep edge polylines."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection

    bb = shape.BoundingBox()
    diag = math.sqrt(bb.xlen**2 + bb.ylen**2 + bb.zlen**2)
    defl = max(1e-4, diag * linear_deflection)
    occ_shape = shape.wrapped
    BRepMesh_IncrementalMesh(occ_shape, defl, False, angular_deflection, True)

    verts_list = []
    tris_list = []
    v_offset = 0

    exp_f = TopExp_Explorer(occ_shape, TopAbs_FACE)
    while exp_f.More():
        face = TopoDS.Face_s(exp_f.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            n_tris = tri.NbTriangles()
            f_verts = np.empty((n_nodes, 3), dtype=np.float32)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i)
                p.Transform(trsf)
                f_verts[i - 1, 0] = p.X()
                f_verts[i - 1, 1] = p.Y()
                f_verts[i - 1, 2] = p.Z()
            rev = (face.Orientation() == TopAbs_REVERSED)
            f_tris = np.empty((n_tris, 3), dtype=np.int32)
            for j in range(1, n_tris + 1):
                t = tri.Triangle(j)
                i1, i2, i3 = t.Get()
                if rev:
                    f_tris[j - 1] = (v_offset + i1 - 1, v_offset + i3 - 1, v_offset + i2 - 1)
                else:
                    f_tris[j - 1] = (v_offset + i1 - 1, v_offset + i2 - 1, v_offset + i3 - 1)
            verts_list.append(f_verts)
            tris_list.append(f_tris)
            v_offset += n_nodes
        exp_f.Next()

    if not verts_list:
        raise ValueError("Empty triangulation")
    verts = np.concatenate(verts_list, axis=0)
    tris = np.concatenate(tris_list, axis=0)

    # Discretize unique B-Rep edges for crisp black outlines
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    edge_segs = []
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(occ_shape, TopAbs_EDGE, emap)
    for idx_e in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge_s(emap.FindKey(idx_e))
        try:
            if not BRep_Tool.Degenerated_s(edge):
                curve = BRepAdaptor_Curve(edge)
                disc = GCPnts_QuasiUniformDeflection(curve, max(1e-4, diag * 0.006))
                if disc.IsDone() and disc.NbPoints() >= 2:
                    npts = disc.NbPoints()
                    pts = np.empty((npts, 3), dtype=np.float32)
                    for k in range(1, npts + 1):
                        p = disc.Value(k)
                        pts[k - 1] = (p.X(), p.Y(), p.Z())
                    edge_segs.append(pts)
        except Exception:
            pass

    return verts, tris, edge_segs


def _camera_basis(cam_dir):
    d = np.array(cam_dir, dtype=np.float64)
    fwd = d / np.linalg.norm(d)  # points from origin TOWARD camera (+z in camera space)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(fwd, up_world)) > 0.999:
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(up_world, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)
    return right.astype(np.float32), up.astype(np.float32), fwd.astype(np.float32)


def render_single_view(verts, tris, edge_segs, cam_dir, size: int = 256, margin: float = 0.005):
    right, up, fwd = _camera_basis(cam_dir)
    # Orthographic camera coordinates
    x = verts @ right
    y = verts @ up
    z = verts @ fwd

    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    usable = size * (1.0 - 2.0 * margin)
    scale = usable / span

    sx = (x - cx) * scale + 0.5 * size
    sy = 0.5 * size - (y - cy) * scale  # image y goes down
    zmin, zmax = float(z.min()), float(z.max())
    z_eps = max(1e-4, 0.008 * max(zmax - zmin, span))

    # Face normals in camera space (for Phong shading matching Zero-To-CAD warm bronze)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    valid_f = (fn_len[:, 0] > 1e-12)
    fn = fn / np.maximum(fn_len, 1e-12)

    # Headlight + slight upper-left fill light matching Zero-To-CAD warm bronze
    l_dir = (0.25 * right + 0.35 * up + 0.90 * fwd)
    l_dir /= np.linalg.norm(l_dir)
    h_dir = l_dir + fwd
    h_dir /= np.linalg.norm(h_dir)

    ndotl = np.abs(fn @ l_dir)  # two-sided shading safe for any orientation
    ndoth = np.abs(fn @ h_dir)
    base_rgb = np.array([172.0, 134.0, 84.0], dtype=np.float32)
    ambient = 0.30
    diffuse = 0.70 * ndotl[:, None]
    spec = 0.16 * (ndoth[:, None] ** 14)
    tri_colors = np.clip(base_rgb[None, :] * (ambient + diffuse) + 255.0 * spec, 0, 255).astype(np.uint8)

    zbuf = np.full((size, size), -1e30, dtype=np.float32)
    img = np.full((size, size, 3), 255, dtype=np.uint8)

    x0s = sx[tris[:, 0]]; y0s = sy[tris[:, 0]]; z0s = z[tris[:, 0]]
    x1s = sx[tris[:, 1]]; y1s = sy[tris[:, 1]]; z1s = z[tris[:, 1]]
    x2s = sx[tris[:, 2]]; y2s = sy[tris[:, 2]]; z2s = z[tris[:, 2]]

    areas = (x1s - x0s) * (y2s - y0s) - (y1s - y0s) * (x2s - x0s)
    keep = valid_f & (np.abs(areas) > 1e-5)

    for idx in np.nonzero(keep)[0]:
        ax, ay, az = float(x0s[idx]), float(y0s[idx]), float(z0s[idx])
        bx, by, bz = float(x1s[idx]), float(y1s[idx]), float(z1s[idx])
        cx_, cy_, cz = float(x2s[idx]), float(y2s[idx]), float(z2s[idx])
        area = float(areas[idx])
        if area < 0:
            bx, cx_ = cx_, bx
            by, cy_ = cy_, by
            bz, cz = cz, bz
            area = -area

        min_x = max(0, int(math.floor(min(ax, bx, cx_))))
        max_x = min(size - 1, int(math.ceil(max(ax, bx, cx_))))
        min_y = max(0, int(math.floor(min(ay, by, cy_))))
        max_y = min(size - 1, int(math.ceil(max(ay, by, cy_))))
        if min_x > max_x or min_y > max_y:
            continue

        px = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        py = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(px, py)

        w0 = (bx - gx) * (cy_ - gy) - (by - gy) * (cx_ - gx)
        w1 = (cx_ - gx) * (ay - gy) - (cy_ - gy) * (ax - gx)
        w2 = (ax - gx) * (by - gy) - (ay - gy) * (bx - gx)
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        inv_a = 1.0 / area
        zv = (w0 * az + w1 * bz + w2 * cz) * inv_a
        sub_z = zbuf[min_y:max_y + 1, min_x:max_x + 1]
        mask = inside & (zv > sub_z)
        if np.any(mask):
            sub_z[mask] = zv[mask]
            img[min_y:max_y + 1, min_x:max_x + 1][mask] = tri_colors[idx]

    # Hidden-line-removed crisp 1px black B-Rep edge outlines
    for pts in edge_segs:
        ex = (pts @ right - cx) * scale + 0.5 * size
        ey = 0.5 * size - (pts @ up - cy) * scale
        ez = pts @ fwd
        for k in range(len(pts) - 1):
            dx = float(ex[k + 1] - ex[k])
            dy = float(ey[k + 1] - ey[k])
            steps = max(1, int(math.ceil(max(abs(dx), abs(dy)) * 1.5)))
            t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
            xs = np.rint(ex[k] + dx * t).astype(np.int32)
            ys = np.rint(ey[k] + dy * t).astype(np.int32)
            zs = ez[k] + float(ez[k + 1] - ez[k]) * t
            ok = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
            xs, ys, zs = xs[ok], ys[ok], zs[ok]
            vis = zs >= (zbuf[ys, xs] - z_eps)
            img[ys[vis], xs[vis]] = (0, 0, 0)

    return img


def render_8views_png_bytes(shape, cam_dirs=None, size: int = 256):
    """Render shape from 8 camera views and return list of 8 PNG bytes."""
    dirs = cam_dirs if cam_dirs is not None else DEFAULT_CAM_DIRS
    verts, tris, edge_segs = tessellate_shape(shape)
    out = []
    for d in dirs:
        arr = render_single_view(verts, tris, edge_segs, d, size=size)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
        out.append(buf.getvalue())
    return out
