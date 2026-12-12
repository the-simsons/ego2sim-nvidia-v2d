"""Measure a box-shaped object from video-only data (object mask + metric depth) and build its mesh.

For each clip, over the frames before the first hand contact (the object rests on the table), the object's mask is
back-projected with the depth; the table plane is fitted (RANSAC) to depth around the object, masks excluded. The
object's height is the 95th percentile of its points' height above the table, and its footprint the minimum-area
rectangle of its points projected on the table (top-face points only, so the visible sides do not widen it). Clips are
pooled by median. The mesh is centred on its bounding box, extents along x, y (footprint, long side x) and z (height).

    python tools/measure_cuboid_mesh.py --root DATA --clips cb1,cb2 --object-id 1 --name box --out box.obj \
        [--open-top --wall 0.012] [--color-from-frames]
--open-top builds a five-sided box (floor + four walls of thickness --wall) open towards +z.
Writes OUT (OBJ with vertex colours from the masked pixels) and OUT.json (per-clip measurements)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2s.masks import hand_contact, mask_dirs, union  # noqa: E402


def decode(p):
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
    d = 65535.0 / np.maximum(raw, 1.0) - 1.0
    d[(raw >= 65535) | (raw <= 0)] = 0
    return d


def backproject(d, K, mask, step=2):
    v, u = np.nonzero(mask[::step, ::step] & (d[::step, ::step] > 0.1))
    u, v = u * step, v * step
    z = d[v, u]
    return np.c_[(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z]


def plane(P, rng, iters=400, thresh=0.006):
    best = (0, None)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < thresh
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    Q = P[best[1]]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    if n @ c > 0:          # normal towards the camera = up
        n = -n
    return n, c


def measure_clip(root, clip, obj_id, rng, max_frames=20, depth_dir="fused_depth"):
    E = Path(root) / "ep" / clip
    K = json.load(open(E / "stereo" / "intrinsics_undist.json"))
    depth = E / depth_dir
    omask = E / "masks" / str(obj_id)
    n = len(list(omask.glob("*.png")))
    contact = hand_contact(omask, E / "hand_masks", n, px=25)
    still = np.nonzero(~contact)[0]
    still = still[still < (np.argmax(contact) if contact.any() else n)][:max_frames]
    if len(still) < 3:
        still = np.nonzero(~contact)[0][:max_frames]
    others = mask_dirs([E / "masks"]) + mask_dirs(E / "hand_masks")
    dims, colours = [], []
    for i in still:
        d = decode(depth / f"{i:06d}.png")
        m = cv2.imread(str(omask / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None or (m > 0).sum() < 200:
            continue
        m = cv2.erode((m > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        P = backproject(d, K, m)
        ex = cv2.dilate(union(others, i, d.shape), np.ones((25, 25), np.uint8)) > 0
        T = backproject(d, K, ~ex)
        c0 = np.median(P, 0)
        T = T[np.linalg.norm(T - c0, axis=1) < 0.45]
        if len(P) < 100 or len(T) < 500:
            continue
        T = T[rng.choice(len(T), min(6000, len(T)), replace=False)]
        nrm, pc = plane(T, rng)
        h = (P - pc) @ nrm
        H = float(np.percentile(h, 95))
        top = P[h > 0.8 * H]                       # the top face: its outline is the footprint
        e1 = np.cross(nrm, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(nrm, e1)
        uv = np.c_[(top - pc) @ e1, (top - pc) @ e2].astype(np.float32)
        (_, _), (a, b), _ = cv2.minAreaRect(uv)
        dims.append([max(a, b), min(a, b), H])
        im = cv2.imread(str(Path(root) / "clips" / clip / "frames" / f"{i:06d}.jpg"))
        colours.append(np.median(im[m][:, ::-1], 0))
    if not dims:
        return None
    D = np.array(dims)
    return {"clip": clip, "frames": int(len(dims)), "dims_m": np.median(D, 0).tolist(), "dims_p10": np.percentile(D, 10, 0).tolist(),
            "dims_p90": np.percentile(D, 90, 0).tolist(), "rgb": np.median(colours, 0).tolist()}


def build(dims, open_top, wall, rgb):
    import trimesh
    L, W, H = dims
    if not open_top:
        m = trimesh.creation.box(extents=(L, W, H))
    else:
        parts = [trimesh.creation.box(extents=(L, W, wall), transform=trimesh.transformations.translation_matrix((0, 0, -H / 2 + wall / 2)))]
        for sx in (-1, 1):
            parts.append(trimesh.creation.box(extents=(wall, W, H), transform=trimesh.transformations.translation_matrix((sx * (L - wall) / 2, 0, 0))))
        for sy in (-1, 1):
            parts.append(trimesh.creation.box(extents=(L - 2 * wall, wall, H), transform=trimesh.transformations.translation_matrix((0, sy * (W - wall) / 2, 0))))
        m = trimesh.util.concatenate(parts)
    for _ in range(3):
        m = m.subdivide()
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile(list(np.clip(rgb, 0, 255).astype(int)) + [255], (len(m.vertices), 1)))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--object-id", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-top", action="store_true")
    ap.add_argument("--wall", type=float, default=0.012)
    ap.add_argument("--depth-dir", default="fused_depth", help="depth folder name under ep/<clip>/")
    ap.add_argument("--dry-run", action="store_true", help="measure and print only; write no mesh")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    per = [r for r in (measure_clip(a.root, c, a.object_id, rng, depth_dir=a.depth_dir) for c in a.clips.split(",")) if r]
    if not per:
        raise SystemExit("no usable frames")
    dims = np.median([r["dims_m"] for r in per], 0)
    rgb = np.median([r["rgb"] for r in per], 0)
    if a.dry_run:
        print(f"{a.name} ({a.depth_dir}): {np.round(dims * 100, 1)} cm; " + ", ".join(f"{r['clip']} {np.round(np.array(r['dims_m']) * 100, 1)}" for r in per))
        return
    m = build(dims, a.open_top, a.wall, rgb)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.export(a.out)
    rec = {"name": a.name, "dims_m": dims.tolist(), "open_top": a.open_top, "wall_m": a.wall if a.open_top else None,
           "per_clip": per, "source": "video only: object mask + fused depth (LiDAR-scaled Depth Pro 2), still frames",
           "trajectory_source": "video"}
    json.dump(rec, open(Path(a.out).with_suffix(".json"), "w"), indent=1)
    print(f"{a.name}: {np.round(dims * 100, 1)} cm (L, W, H) from {len(per)} clips: " +
          ", ".join(f"{r['clip']} {np.round(np.array(r['dims_m']) * 100, 1)}" for r in per) + f" -> {a.out}")


if __name__ == "__main__":
    main()
