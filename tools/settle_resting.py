"""Settle resting objects onto the table (plans/RECONSTRUCTION_PLAN.md P3.3, physical constraints). Video only.

A resting object lies on the table in a stable pose. Small objects tracked from far away come out sunk into the table
and tilted (cube-box block: bottom 3-5 cm below the table, ~1.5-3.5 cm low). Per object:
  1. world poses = camera path x tracker poses; table plane = RANSAC on the depth of the first frames, in the world.
  2. resting stretches = runs of frames where no hand touches the object (hand vs object masks), or a hand touches
     it but it does not turn (a hand leaning on it); a still stretch well above every support is held in the air.
  3. each stretch's mean pose is snapped: the mesh axis closest to the table normal is turned onto it (yaw kept), then
     the pose is moved along the normal so the lowest vertex touches its support: the highest upward-facing surface
     (the table, or a --supports object's top or inside floor) no more than --tol above the tracked bottom, under the
     object's footprint. The stretch is held at that pose.
  4. the correction (mean^-1 x snapped, in the object's own frame) is interpolated between stretches (slerp + lerp),
     so the handled motion keeps its shape and joins the resting poses without jumps. No vertex goes below the table.

    python tools/settle_resting.py --poses fp_block_rep --camera camera_vo.npz --mesh block.obj --depth fused_depth \
        --intrinsics K.json --object-masks masks/0 --hand-masks hand_masks --out fp_block_settled         [--supports fp_box_settled=box.obj]   (settle the supporting object first)
Writes camera <- mesh JSONs and OUT/settle.json (stretches, corrections)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2s.geometry import load_pose_dir, mean_pose, pose_to_dict, resting, runs  # noqa: E402
from e2s.masks import hand_contact, mask_dirs, union  # noqa: E402


def decode(p):
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
    d = 65535.0 / np.maximum(raw, 1.0) - 1.0
    d[(raw >= 65535) | (raw <= 0)] = 0
    return d


def table_plane_world(depth_dir, K, c2w, excl_dirs, frames, rng):
    P = []
    for i in frames:
        d = decode(Path(depth_dir) / f"{i:06d}.png")
        ex = cv2.dilate(union(excl_dirs, i, d.shape), np.ones((25, 25), np.uint8)) > 0
        v, u = np.nonzero((d > 0.2) & (d < 2.5) & ~ex)
        s = rng.choice(len(v), min(4000, len(v)), replace=False)
        v, u = v[s], u[s]
        z = d[v, u]
        Pc = np.c_[(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z]
        P.append((c2w[i, :3, :3] @ Pc.T).T + c2w[i, :3, 3])
    P = np.concatenate(P)
    best = (0, None)
    for _ in range(600):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < 0.006
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    Q = P[best[1]]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]
    cam = c2w[frames[0], :3, 3]
    if n @ (cam - c0) < 0:      # up = towards the camera
        n = -n
    return n, c0, float(best[0] / len(P))


def load_mesh(p):
    V, F = [], []
    for l in open(p):
        if l.startswith("v "):
            V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            F.append([int(x.split("/")[0]) - 1 for x in l.split()[1:4]])
    return np.array(V), np.array(F)


def support_heights(M_obj, V_obj, supports, n, c0, e1, e2):
    """Heights above the table of upward-facing support surfaces under the object's footprint (always includes 0)."""
    Vw = (M_obj[:3, :3] @ V_obj.T).T + M_obj[:3, 3]
    uv = np.c_[(Vw - c0) @ e1, (Vw - c0) @ e2]
    lo, hi = uv.min(0) - 0.005, uv.max(0) + 0.005
    hs = [0.0]
    for Ms, Vs, Fs in supports:
        Vsw = (Ms[:3, :3] @ Vs.T).T + Ms[:3, 3]
        a, b, c = Vsw[Fs[:, 0]], Vsw[Fs[:, 1]], Vsw[Fs[:, 2]]
        nf = np.cross(b - a, c - a)
        nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-12)
        cen = (a + b + c) / 3
        up = nf @ n > 0.9
        cuv = np.c_[(cen - c0) @ e1, (cen - c0) @ e2]
        inside = up & (cuv >= lo).all(1) & (cuv <= hi).all(1)
        hs += list(((cen[inside] - c0) @ n))
        # A low-poly support (a lid made of two big triangles) has no face centre under a small object, so also take
        # the support's height at points of the object's footprint that fall inside an upward face.
        pts = np.array([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], lo, hi, [lo[0], hi[1]], [hi[0], lo[1]]])
        A, Bv, Cv = (np.c_[(p[up] - c0) @ e1, (p[up] - c0) @ e2] for p in (a, b, c))
        hA, hB, hC = ((p[up] - c0) @ n for p in (a, b, c))
        d0, d1 = Bv - A, Cv - A
        den = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
        good = np.abs(den) > 1e-12
        for q in pts:
            r = q - A
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (r[:, 0] * d1[:, 1] - r[:, 1] * d1[:, 0]) / den
                v = (d0[:, 0] * r[:, 1] - d0[:, 1] * r[:, 0]) / den
            hit = good & (u >= 0) & (v >= 0) & (u + v <= 1)
            hs += list(hA[hit] + u[hit] * (hB[hit] - hA[hit]) + v[hit] * (hC[hit] - hA[hit]))
    return np.array(hs)


def snap(M, V, n, c0, lift=0.001, base=0.0):
    R = M[:3, :3]
    axes = np.c_[R, -R]                        # world directions of +-x, +-y, +-z of the mesh
    k = int(np.argmax(axes.T @ n))
    a = axes[:, k]
    v = np.cross(a, n)
    s = np.linalg.norm(v)
    Rf = Rot.from_rotvec(v / s * np.arctan2(s, a @ n)).as_matrix() if s > 1e-9 else np.eye(3)
    S = np.eye(4)
    S[:3, :3] = Rf @ R
    centre = (V.min(0) + V.max(0)) / 2
    cw = R @ centre + M[:3, 3]                 # turn about the mesh centre
    S[:3, 3] = cw - S[:3, :3] @ centre
    h = ((S[:3, :3] @ V.T).T + S[:3, 3] - c0) @ n
    S[:3, 3] += n * (base + lift - h.min())
    return S, float(np.degrees(np.arctan2(s, a @ n))), float(h.min()), ["+x", "+y", "+z", "-x", "-y", "-z"][k]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("poses", "camera", "mesh", "depth", "intrinsics", "object-masks", "hand-masks", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--min-rest-frames", type=int, default=8)
    ap.add_argument("--supports", default="", help="comma list of POSE_DIR=MESH of objects this one may rest on")
    ap.add_argument("--air", type=float, default=0.08, help="a touched still stretch this far above its support is held (m)")
    ap.add_argument("--tol", type=float, default=0.04, help="a support may sit at most this far above the tracked bottom (m)")
    a = ap.parse_args(argv)
    K = json.loads(Path(a.intrinsics).read_text()) if Path(a.intrinsics).is_file() else json.loads(a.intrinsics)
    c2w = np.load(a.camera)["camera_to_world"].astype(float)
    T = load_pose_dir(a.poses, len(c2w))
    N = len(c2w)
    ok = ~np.isnan(T[:, 0, 0])
    V, _ = load_mesh(a.mesh)
    W = c2w @ np.nan_to_num(T)
    rng = np.random.default_rng(0)
    excl = mask_dirs(Path(a.object_masks).parent) + mask_dirs(a.hand_masks)
    n, c0, inl = table_plane_world(a.depth, K, c2w, excl, list(range(0, min(N, 30), 6)), rng)
    e1 = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    sup = []
    for spec in [x for x in a.supports.split(",") if x]:
        sd, sm = spec.split("=")
        Vs, Fs = load_mesh(sm)
        sup.append((c2w @ np.nan_to_num(load_pose_dir(sd, N)), Vs, Fs))
    contact = hand_contact(a.object_masks, a.hand_masks, N, px=15)
    # a hand leaning on it does not end a rest, as long as it neither turns nor rises (a grasp that lifts it does)
    hc = np.where(ok, (W[:, :3, 3] - c0) @ n, np.nan)
    w = 5
    flat = np.zeros(N, bool)
    flat[w:N - w] = np.abs(hc[2 * w:] - hc[:N - 2 * w]) < 0.01
    stretches = runs((~contact | (resting(contact, c2w @ T) & flat)) & ok, a.min_rest_frames)
    corr, info, skipped = [], [], []
    for s0, s1 in stretches:
        M = mean_pose(W[s0:s1][ok[s0:s1]])
        S0, tilt, h0, _ = snap(M, V, n, c0)                 # first pass: flat on the table, to get the footprint
        hs = support_heights(S0, V, [(mean_pose(Ws[s0:s1]), Vs, Fs) for Ws, Vs, Fs in sup], n, c0, e1, e2)
        cand = hs[hs <= h0 + a.tol]
        base = float(cand.max()) if len(cand) else 0.0
        if h0 > base + a.air and contact[s0:s1].mean() > 0.5:   # touched and well above any support: held in the air
            skipped.append([int(s0), int(s1)])
            continue
        S, tilt, h0, up = snap(M, V, n, c0, base=base)
        corr.append((s0, s1, np.linalg.inv(M) @ S, S))     # correction in the object's own frame: W' = W D
        info.append({"frames": [int(s0), int(s1)], "tilt_fixed_deg": round(tilt, 1), "bottom_was_cm": round(h0 * 100, 1),
                     "rests_on_cm": round(base * 100, 1), "mesh_axis_up": up})
    Wn = W.copy()
    if corr:
        keys_t, keys_C = [], []
        for s0, s1, C, S in corr:
            Wn[s0:s1] = S
            keys_t += [s0, s1 - 1]
            keys_C += [C, C]
        kt = np.array(keys_t, float)
        sl = Slerp(kt, Rot.from_matrix(np.stack([C[:3, :3] for C in keys_C])))
        tr = np.stack([C[:3, 3] for C in keys_C])
        held = np.zeros(N, bool)
        for s0, s1, _, _ in corr:
            held[s0:s1] = True
        for i in np.nonzero(~held & ok)[0]:
            t = float(np.clip(i, kt[0], kt[-1]))
            C = np.eye(4)
            C[:3, :3] = sl(t).as_matrix()
            C[:3, 3] = [np.interp(t, kt, tr[:, j]) for j in range(3)]
            Wn[i] = W[i] @ C          # object-frame correction: moves with the object while it is carried
            hlow = (((Wn[i, :3, :3] @ V.T).T + Wn[i, :3, 3] - c0) @ n).min()
            if hlow < 0:              # never below the table
                Wn[i, :3, 3] += n * (0.001 - hlow)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in np.nonzero(ok)[0]:
        json.dump(pose_to_dict(np.linalg.inv(c2w[i]) @ Wn[i]), open(out / f"{i:06d}.json", "w"), indent=1)
    hmin = np.array([(((Wn[i, :3, :3] @ V.T).T + Wn[i, :3, 3] - c0) @ n).min() for i in np.nonzero(ok)[0]])
    rec = {"table": {"normal": n.tolist(), "point": c0.tolist(), "inliers": inl}, "stretches": info, "held_in_air": skipped,
           "lowest_vertex_cm": {"min": float(hmin.min() * 100), "p5": float(np.percentile(hmin, 5) * 100), "median": float(np.median(hmin) * 100)},
           "trajectory_source": "video", "source": str(a.poses)}
    json.dump(rec, open(out / "settle.json", "w"), indent=1)
    print(f"{out}: {len(info)} resting stretches {info} (held in air, skipped: {skipped}); lowest vertex after: min {hmin.min() * 100:.1f} cm, "
          f"p5 {np.percentile(hmin, 5) * 100:.1f}, median {np.median(hmin) * 100:.1f}")


if __name__ == "__main__":
    main()
