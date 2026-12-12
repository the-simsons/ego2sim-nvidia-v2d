"""Object mesh by multi-view depth fusion: TSDF from stereo depth inside the object's mask + silhouette carving.

  python depth_fusion.py EP_DIR MASK_ID OUT_MESH (--vo [--still 0.015] | --poses FP_POSE_DIR) [--depth stereo_fs]
                         [--voxel 0.003] [--trunc 0.01] [--every 2] [--margin 0.03]

Grid frame: world (--vo, camera_vo.npz camera_to_world; only for an object that does not move) or the object frame of
a FoundationPose track (--poses; any mesh, e.g. our own reconstruction, so no scan is used). Per frame, each voxel
projects to a pixel:
  - inside the (unoccluded) object mask with valid depth: TSDF update, sdf = depth - z clamped to [-trunc, trunc]
    (skipped behind the surface, sdf < -trunc);
  - outside the dilated object mask and not under a hand / another object: carved (empty, +1);
  - elsewhere (occluded, no depth, off-image): no update.
Voxels never updated stay inside (-1), so unseen parts are closed by the visual hull; everything below the support
plane (RANSAC on the depth in a ring around the mask; --no-table to skip) is empty. Marching cubes at 0, largest
connected component, OBJ out (grid frame, metres).

Video-only meshes for EgoFeed takes (no scan, no measured size, no shape prior):
  python depth_fusion.py EP_DIR MASK_ID OUT_MESH --camera camera_vo_pi3.npz --depth-dir EP/fused_depth --still 0.015 \
      --voxel 0 --canonical --color-frames CLIPS/CLIP/frames
--camera: camera_to_world from any npz (e.g. Pi3X before the pose graph, so no tracker or mesh is needed first).
--voxel 0: chosen from the object's extent (~1/80, 1.5-5 mm). --canonical: mesh frame = table up (+z), footprint axes
from its minimum-area rectangle, origin at the bounding-box centre (OUT_MESH.json has the extents and world_T_mesh).
--color-frames: per-vertex colour, the median over fused frames where the vertex is visible.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R
from skimage import measure


def read_depth(d, i):
    raw = cv2.imread(str(Path(d) / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    raw = raw.astype(np.float32)
    z = 65535.0 / np.maximum(raw, 1.0) - 1.0
    z[(raw >= 65535) | (raw <= 0)] = 0
    return z


def read_mask(p, shape):
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros(shape, bool)
    return cv2.resize(m, shape[::-1], interpolation=cv2.INTER_NEAREST) > 127


def load_pose(p):
    j = json.load(open(p))
    w, x, y, z = j["rotation"]
    T = np.eye(4)
    T[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = j["translation"]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ep_dir"); ap.add_argument("mask_id"); ap.add_argument("out_mesh")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--vo", action="store_true")
    g.add_argument("--camera", help="camera_to_world npz (world grid, like --vo)")
    g.add_argument("--poses")
    ap.add_argument("--depth", default="stereo_fs")
    ap.add_argument("--depth-dir", help="depth PNG directory (overrides EP_DIR/DEPTH/stereo_depth)")
    ap.add_argument("--canonical", action="store_true", help="table-up, footprint-aligned, centred mesh frame")
    ap.add_argument("--color-frames", help="RGB frames directory for per-vertex colour")
    ap.add_argument("--footprint", action="store_true",
                    help="unseen volume only under observed surface (resting object seen from above; needs the table plane)")
    ap.add_argument("--tsdf-erode", type=int, default=3, help="px the mask is eroded for TSDF updates (with --edge-filter)")
    ap.add_argument("--edge-filter", type=float, default=0.0,
                    help="m; TSDF ignores mask pixels whose depth differs from the 5x5 median by more (0 = off)")
    ap.add_argument("--voxel", type=float, default=0.003)
    ap.add_argument("--trunc", type=float, default=0.01)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--carve-dilate", type=int, default=7, help="px the mask is dilated before carving")
    ap.add_argument("--no-table", dest="table", action="store_false",
                    help="do not carve below the support plane (fitted to the depth around the object mask)")
    ap.add_argument("--table-offset", type=float, default=0.002, help="m above the plane where carving stops")
    ap.add_argument("--still", type=float, default=None,
                    help="with --vo: fuse only the longest run of frames whose object depth centroid stays within this "
                         "many m of the run's median (the object sits still); needs >= 20 frames")
    a = ap.parse_args()
    E = Path(a.ep_dir)
    D = Path(a.depth_dir) if a.depth_dir else E / a.depth / "stereo_depth"
    Kj = json.load(open(E / "stereo" / "intrinsics_undist.json"))
    n = len(list((E / "masks" / a.mask_id).glob("*.png")))
    if a.vo or a.camera:
        c2w = np.load(a.camera or E / "camera_vo.npz")["camera_to_world"].astype(float)
        n = min(n, len(c2w))
        cam_T_grid = {i: np.linalg.inv(c2w[i]) for i in range(n)}
    else:
        cam_T_grid = {int(p.stem): load_pose(p) for p in sorted(Path(a.poses).glob("[0-9]*.json"))}
    frames = [i for i in range(0, n, a.every) if i in cam_T_grid]
    dc_dirs = sorted((E / "hand_masks").iterdir()) + [p for p in sorted((E / "masks").iterdir()) if p.name != a.mask_id]
    z0 = read_depth(D, 0)
    H, W = z0.shape
    sx, sy = W / Kj["width"], H / Kj["height"]
    fx, fy, cx, cy = Kj["fx"] * sx, Kj["fy"] * sy, Kj["cx"] * sx, Kj["cy"] * sy

    def load(i):
        z = read_depth(D, i)
        m = read_mask(E / "masks" / a.mask_id / f"{i:06d}.png", z.shape)
        dc = np.zeros(z.shape, bool)
        for d in dc_dirs:
            dc |= read_mask(d / f"{i:06d}.png", z.shape)
        dc = cv2.dilate(dc.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        return z, m, dc

    def obj_points(i, z, m, dc):
        mm = (cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~dc & (z > 0)
        mm &= np.abs(z - cv2.medianBlur(z, 5)) < 0.015
        v, u = np.nonzero(mm)
        zz = z[v, u]
        P = np.stack([(u - cx) * zz / fx, (v - cy) * zz / fy, zz, np.ones_like(zz)], 1)
        return (P @ np.linalg.inv(cam_T_grid[i]).T)[:, :3]

    if a.still is not None:  # longest run of frames whose object depth centroid (grid frame) stays put
        cen = {}
        for i in sorted(cam_T_grid):
            z, m, dc = load(i)
            p = obj_points(i, z, m, dc)
            if len(p) >= 300:
                cen[i] = np.median(p, 0)
        ids = sorted(cen)
        best = (0, 0)
        for s in range(len(ids)):
            for e in range(s + best[1] - best[0], len(ids)):
                c = np.array([cen[j] for j in ids[s:e + 1]])
                if np.linalg.norm(c - np.median(c, 0), axis=1).max() > a.still:
                    break
                if ids[e] - ids[s] > 1.5 * (e - s) + 5:  # too many frames without a centroid
                    break
                if e - s > best[1] - best[0]:
                    best = (s, e)
        run = ids[best[0]:best[1] + 1]
        if len(run) < 20:
            raise SystemExit(f"no still run of >= 20 frames within {a.still * 100:.1f} cm (longest {len(run)})")
        frames = [i for i in run[:: a.every]]
        print(f"still run: frames {run[0]}-{run[-1]} ({len(run)} with a centroid, of {n}); using {len(frames)}")

    # grid bounds from the object's own depth points in the grid frame
    pts = []
    for i in frames[:: max(1, len(frames) // 30)]:
        z, m, dc = load(i)
        p = obj_points(i, z, m, dc)
        pts.append(p[:: max(1, len(p) // 3000)])
    pts = np.vstack(pts)
    plane = None
    if a.table:  # support plane from the depth in a ring around the object mask
        ring = []
        for i in frames[:: max(1, len(frames) // 30)]:
            z, m, dc = load(i)
            mm = m.astype(np.uint8)
            rr = (cv2.dilate(mm, np.ones((61, 61), np.uint8)) > 0) & ~(cv2.dilate(mm, np.ones((15, 15), np.uint8)) > 0)
            rr &= ~dc & (z > 0)
            v, u = np.nonzero(rr)
            zz = z[v, u]
            P = np.stack([(u - cx) * zz / fx, (v - cy) * zz / fy, zz, np.ones_like(zz)], 1)
            ring.append((P @ np.linalg.inv(cam_T_grid[i]).T)[:, :3][:: max(1, len(P) // 2000)])
        ring = np.vstack(ring)
        if len(ring) < 200:   # the ring lies on another object (resting on or in it): fit the support without excluding it
            hand_dc = [d for d in dc_dirs if d.parent.name == "hand_masks"]
            ring = []
            for i in frames[:: max(1, len(frames) // 30)]:
                z = read_depth(D, i)
                m = read_mask(E / "masks" / a.mask_id / f"{i:06d}.png", z.shape)
                hd = np.zeros(z.shape, bool)
                for d in hand_dc:
                    hd |= read_mask(d / f"{i:06d}.png", z.shape)
                mm = m.astype(np.uint8)
                rr = (cv2.dilate(mm, np.ones((61, 61), np.uint8)) > 0) & ~(cv2.dilate(mm, np.ones((15, 15), np.uint8)) > 0)
                rr &= ~(cv2.dilate(hd.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (z > 0)
                v, u = np.nonzero(rr)
                zz = z[v, u]
                P = np.stack([(u - cx) * zz / fx, (v - cy) * zz / fy, zz, np.ones_like(zz)], 1)
                ring.append((P @ np.linalg.inv(cam_T_grid[i]).T)[:, :3][:: max(1, len(P) // 2000)])
            ring = np.vstack(ring)
            print(f"support ring: other objects included ({len(ring)} points)")
        rng = np.random.default_rng(0)
        best = (0, None)
        for _ in range(500):
            s = ring[rng.choice(len(ring), 3, replace=False)]
            nv = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(nv) < 1e-9:
                continue
            nv /= np.linalg.norm(nv)
            inl = np.abs((ring - s[0]) @ nv) < 0.004
            if inl.sum() > best[0]:
                best = (inl.sum(), inl)
        q = ring[best[1]]
        c0 = q.mean(0)
        nv = np.linalg.svd(q - c0, full_matrices=False)[2][2]
        if np.median((pts - c0) @ nv) < 0:
            nv = -nv  # normal toward the object
        plane = (nv, c0)
        print(f"table plane: {best[0]}/{len(ring)} ring points within 4 mm; object points above it "
              f"{np.mean((pts - c0) @ nv > 0):.1%}")
    if a.voxel <= 0:   # from the object's own extent: ~80 voxels across, 1.5-5 mm
        ext = float(np.max(np.percentile(pts, 99, 0) - np.percentile(pts, 1, 0)))
        a.voxel = float(np.clip(ext / 80, 0.0015, 0.005))
        a.trunc = max(a.trunc, 3 * a.voxel) if a.trunc else 3 * a.voxel
        a.margin = min(a.margin, max(0.01, ext / 3))
        print(f"voxel {a.voxel * 1000:.1f} mm (object extent ~{ext * 100:.1f} cm), trunc {a.trunc * 1000:.0f} mm")
    lo = np.percentile(pts, 1, 0) - a.margin
    hi = np.percentile(pts, 99, 0) + a.margin
    dims = np.ceil((hi - lo) / a.voxel).astype(int)
    print(f"grid {dims.tolist()} ({np.prod(dims)/1e6:.1f} M voxels), extent cm {np.round((hi - lo) * 100, 1).tolist()}, "
          f"{len(frames)} frames")
    ax = [lo[k] + a.voxel * (np.arange(dims[k]) + 0.5) for k in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    Xh = np.column_stack([X, np.ones(len(X))])
    tsdf = np.full(len(X), -1.0, np.float32)
    wsum = np.zeros(len(X), np.float32)
    carved = np.zeros(len(X), np.int32)
    seen = np.zeros(len(X), np.int32)
    k_carve = np.ones((a.carve_dilate, a.carve_dilate), np.uint8)
    for i in frames:
        z, m, dc = load(i)
        mc = cv2.dilate(m.astype(np.uint8), k_carve) > 0
        Pc = Xh @ cam_T_grid[i].T
        zc = Pc[:, 2]
        ok = zc > 0.05
        u = np.full(len(X), -1, np.int64); v = np.full(len(X), -1, np.int64)
        u[ok] = np.round(fx * Pc[ok, 0] / zc[ok] + cx).astype(np.int64)
        v[ok] = np.round(fy * Pc[ok, 1] / zc[ok] + cy).astype(np.int64)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(ok)[0]
        uu, vv = u[idx], v[idx]
        d = z[vv, uu]
        mt = m
        if a.edge_filter:   # drop flying pixels at depth edges (they stretch the surface along the view rays)
            mt = (cv2.erode(m.astype(np.uint8), np.ones((a.tsdf_erode, a.tsdf_erode), np.uint8)) > 0) & (np.abs(z - cv2.medianBlur(z, 5)) < a.edge_filter)
        inm = mt[vv, uu] & ~dc[vv, uu] & (d > 0)
        sdf = d - zc[idx]
        upd = inm & (sdf > -a.trunc)
        j = idx[upd]
        s = np.clip(sdf[upd] / a.trunc, -1, 1)
        tsdf[j] = np.where(wsum[j] > 0, (tsdf[j] * wsum[j] + s) / (wsum[j] + 1), s)
        wsum[j] += 1
        seen[idx[inm]] += 1
        cv_ = ~mc[vv, uu] & ~dc[vv, uu]
        carved[idx[cv_]] += 1
    # a voxel is empty if carved in any view where it was never part of the depth surface band
    empty = (carved > 0) & (wsum == 0)
    vol = tsdf.copy()
    vol[empty] = 1.0
    if plane is not None:
        vol[(X - plane[1]) @ plane[0] < a.table_offset] = 1.0  # nothing below the support plane
    if a.footprint and plane is not None:
        # an object resting on the table, seen from above, occupies only table area under a surface that was observed:
        # unseen voxels whose table column holds no observed surface (the volume hidden behind the object) are empty
        nv, c0 = plane
        e1 = np.cross(nv, [1.0, 0, 0]) if abs(nv[0]) < 0.9 else np.cross(nv, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nv, e1)
        cu = np.floor((X - c0) @ e1 / a.voxel).astype(int)
        cv2_ = np.floor((X - c0) @ e2 / a.voxel).astype(int)
        cu -= cu.min(); cv2_ -= cv2_.min()
        surf = (wsum > 0) & (np.abs(tsdf) < 0.5)
        fp = np.zeros((cu.max() + 1, cv2_.max() + 1), np.uint8)
        fp[cu[surf], cv2_[surf]] = 1
        k = max(3, int(round(0.004 / a.voxel)) * 2 + 1)
        fp = cv2.morphologyEx(fp, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        cnts, _ = cv2.findContours(fp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(fp, cnts, -1, 1, -1)             # fill holes inside the footprint
        off = (fp[cu, cv2_] == 0) & (wsum == 0)
        print(f"footprint: {fp.sum() * a.voxel ** 2 * 1e4:.0f} cm2 of observed surface; emptied {np.mean(off & (vol < 0)):.1%} of voxels")
        vol[off] = 1.0
    vol = vol.reshape(dims)
    print(f"voxels: depth-updated {np.mean(wsum > 0):.1%}, carved {np.mean(empty):.1%}, unseen-inside "
          f"{np.mean((wsum == 0) & ~empty):.1%}")
    verts, faces, _, _ = measure.marching_cubes(np.pad(vol, 1, constant_values=1.0), 0.0, spacing=(a.voxel,) * 3)
    verts += lo - a.voxel * 0.5
    mesh = trimesh.Trimesh(verts, faces, process=True)
    parts = mesh.split(only_watertight=False)
    mesh = max(parts, key=lambda p: p.area)
    world_T_mesh = np.eye(4)
    if a.canonical:
        up = plane[0] if plane is not None else np.array([0.0, 0.0, 1.0])
        e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        uv = np.c_[mesh.vertices @ e1, mesh.vertices @ e2].astype(np.float32)
        (_, _), (w_, h_), ang = cv2.minAreaRect(uv)
        t = np.radians(ang if w_ >= h_ else ang + 90)       # x along the longer footprint side
        ax = np.cos(t) * e1 + np.sin(t) * e2
        Rw = np.c_[ax, np.cross(up, ax), up]                # mesh axes in the grid frame
        vl = mesh.vertices @ Rw
        c = (vl.min(0) + vl.max(0)) / 2
        world_T_mesh[:3, :3] = Rw
        world_T_mesh[:3, 3] = Rw @ c
        mesh = trimesh.Trimesh(vl - c, mesh.faces, process=False)
    if a.color_frames:
        imgs = sorted(p for p in Path(a.color_frames).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
        Vg = (np.c_[mesh.vertices, np.ones(len(mesh.vertices))] @ world_T_mesh.T)
        nrm = mesh.vertex_normals @ world_T_mesh[:3, :3].T
        acc = np.zeros((len(Vg), 3)); cnt = np.zeros(len(Vg))
        for i in frames[:: max(1, len(frames) // 25)]:
            if i >= len(imgs):
                continue
            img = cv2.resize(cv2.imread(str(imgs[i]))[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA)
            z, m, dc = load(i)
            Pc = Vg @ cam_T_grid[i].T
            zc = Pc[:, 2]
            cam_dir = -(Pc[:, :3] / np.linalg.norm(Pc[:, :3], axis=1, keepdims=True))
            facing = (nrm @ cam_T_grid[i][:3, :3].T * cam_dir).sum(1) > 0.2
            u = np.round(fx * Pc[:, 0] / np.maximum(zc, 1e-6) + cx).astype(int)
            v = np.round(fy * Pc[:, 1] / np.maximum(zc, 1e-6) + cy).astype(int)
            ok = (zc > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & facing
            j = np.nonzero(ok)[0]
            vis = m[v[j], u[j]] & ~dc[v[j], u[j]] & (np.abs(z[v[j], u[j]] - zc[j]) < max(0.015, 3 * a.voxel))
            j = j[vis]
            acc[j] += img[v[j], u[j]]
            cnt[j] += 1
        rgb = np.where(cnt[:, None] > 0, acc / np.maximum(cnt[:, None], 1), np.median(acc[cnt > 0] / cnt[cnt > 0, None], 0))
        mesh.visual.vertex_colors = np.c_[np.clip(rgb, 0, 255), np.full(len(rgb), 255)].astype(np.uint8)
        print(f"colour: {np.mean(cnt > 0):.0%} of vertices seen, median RGB {np.median(rgb, 0).astype(int).tolist()}")
    mesh.export(a.out_mesh)
    if a.canonical:
        json.dump({"extents_m": np.round(mesh.extents, 4).tolist(), "world_T_mesh": world_T_mesh.tolist(),
                   "voxel_m": a.voxel, "frames": [int(frames[0]), int(frames[-1])], "n_frames": len(frames),
                   "depth": str(D), "camera": str(a.camera or ""), "source": "video (depth fusion, no scan or size input)"},
                  open(str(a.out_mesh) + ".json", "w"), indent=1)
    print(f"{a.out_mesh}: {len(mesh.vertices)} verts {len(mesh.faces)} faces, extents cm "
          f"{np.round(np.sort(mesh.extents)[::-1] * 100, 1).tolist()}, {len(parts)} components (kept largest)")


if __name__ == "__main__":
    main()
