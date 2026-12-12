"""Ingest one EgoFeed take (iPhone app: wide / ultra-wide / telephoto video, LiDAR depth, iOS intrinsics, IMU) into the
clip layout the reconstruction tools use. Video only: OptiTrack files beside the take are not read here.

    python tools/egofeed_ingest.py --take RUN_DIR/egofeed --clip cb1 --root DATA [--camera wide] [--manifest OUT.json]

Writes, under DATA:
  clips/<clip>/frames/NNNNNN.jpg        the camera's frames, sensor-native orientation (matches the calibration)
  clips/<clip>/frame_times.json         {"pts": [t_s, ...]} on the take's shared clock
  ep/<clip>/stereo/cam_a_undist.mp4     the same frames as H.264 (FoundationPose / SAM 2 / hand tools read a video)
  ep/<clip>/stereo/intrinsics_undist.json   fx, fy, cx, cy from iOS (first frame; per-frame values vary < 0.1%)
  ep/<clip>/lidar_depth/NNNNNN.png      LiDAR depth (wide camera only), upsampled to the frame size, v2d encoding
                                        (pixel = 65535 / (depth_m + 1); 65535 = no depth)
and a manifest (inputs only) when --manifest is given. Lens distortion: iOS gives a radial table for the wide lens only;
its size at the image corner is reported (stats.json) and the frames are left as recorded (pinhole assumed)."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def read_csv(p):
    lines = Path(p).read_text().splitlines()
    head = lines[0].split(",")
    rows = [dict(zip(head, l.split(","))) for l in lines[1:] if l.strip()]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--take", required=True, help="the take's egofeed/ directory")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--camera", default="wide", choices=("wide", "ultrawide", "telephoto"))
    ap.add_argument("--manifest")
    ap.add_argument("--session", default="")
    a = ap.parse_args(argv)
    take, root = Path(a.take), Path(a.root)
    cal = json.load(open(take / "calibration.json"))
    man = json.load(open(take / "manifest.json"))
    cam = cal["cameras"][a.camera]
    K = np.array(cam["intrinsics_first_frame"], float)
    W, H = cam["image_width"], cam["image_height"]
    clip_dir, ep = root / "clips" / a.clip, root / "ep" / a.clip
    (clip_dir / "frames").mkdir(parents=True, exist_ok=True)
    (ep / "stereo").mkdir(parents=True, exist_ok=True)

    video = take / f"{a.camera}.mov"
    if not (clip_dir / "frames" / "000000.jpg").exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-noautorotate", "-i", str(video), "-vsync", "0", "-start_number", "0",
                        "-q:v", "2", str(clip_dir / "frames" / "%06d.jpg")], check=True)
    frames = sorted((clip_dir / "frames").glob("*.jpg"))
    rows = read_csv(take / f"{a.camera}_frames.csv")
    pts = np.array([float(r["t_s"]) for r in rows])
    n = min(len(frames), len(pts))
    if len(frames) != len(pts):
        print(f"note: {len(frames)} decoded frames vs {len(pts)} rows in {a.camera}_frames.csv; using {n}")
    for f in frames[n:]:
        f.unlink()
    json.dump({"pts": pts[:n].tolist(), "source": f"{a.camera}_frames.csv t_s"}, open(clip_dir / "frame_times.json", "w"))
    fx = np.array([float(r["fx"]) for r in rows[:n]])
    intr = {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]), "width": W, "height": H,
            "source": f"iOS AVFoundation intrinsics ({a.camera}, first frame); per-frame fx {fx.min():.2f}..{fx.max():.2f}"}
    json.dump(intr, open(ep / "stereo" / "intrinsics_undist.json", "w"), indent=1)
    mp4 = ep / "stereo" / "cam_a_undist.mp4"
    if not mp4.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(clip_dir / "frames" / "%06d.jpg"),
                        "-frames:v", str(n), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(mp4)], check=True)

    stats = {"frames": int(n), "camera": a.camera, "intrinsics": intr, "duration_s": float(pts[n - 1] - pts[0]),
             "device": man.get("device", {}), "display_rotation_cw_deg": man.get("display_rotation_cw_deg")}
    ld = cal.get("lidar_depth")
    if ld:
        tab = np.array(ld["lens_distortion_lookup_table"], float)
        c = np.array(ld["lens_distortion_center"], float)
        rmax = np.linalg.norm(np.maximum(c, [W - c[0], H - c[1]]))
        stats["wide_lens_distortion"] = {"table_last": float(tab[-1]), "corner_shift_px": float(abs(tab[-1]) * rmax),
                                         "note": "Apple table: radial magnification - 1 vs normalised radius; frames not undistorted"}
    if a.camera == "wide" and ld:
        s = man["streams"]["lidar_depth"]
        dw, dh = s.get("width", ld["depth_width"]), s.get("height", ld["depth_height"])
        raw = np.fromfile(take / s["file"], dtype="<f2").reshape(-1, dh, dw).astype(np.float32)
        drows = read_csv(take / s["frames_csv"])
        dt = np.array([float(r["t_s"]) for r in drows])
        out = ep / "lidar_depth"
        out.mkdir(exist_ok=True)
        gaps = []
        for i in range(n):
            j = int(np.argmin(np.abs(dt - pts[i])))
            gaps.append(abs(dt[j] - pts[i]))
            d = raw[j]
            d = np.where(np.isfinite(d) & (d > 0.05) & (d < 10), d, 0)
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            png = np.where(d > 0, np.clip(65535.0 / (d + 1.0), 1, 65534), 65535).astype(np.uint16)
            cv2.imwrite(str(out / f"{i:06d}.png"), png)
        stats["lidar"] = {"maps": int(len(raw)), "size": [dw, dh], "max_time_gap_ms": float(max(gaps) * 1000),
                          "valid_fraction_median": float(np.median([float(r["valid_fraction"]) for r in drows]))}
    json.dump(stats, open(ep / "ingest.json", "w"), indent=1)
    if a.manifest:
        m = {"clip": a.clip, "dataset": "egofeed", "split": "train", "session": a.session,
             "notes": "Unscored: no usable motion capture for this take (bench/clips_unscored).",
             "inputs": {"video": str(video), "frames": f"clips/{a.clip}/frames", "frame_times": f"clips/{a.clip}/frame_times.json",
                        "video_undist": f"ep/{a.clip}/stereo/cam_a_undist.mp4", "intrinsics": intr,
                        "depth_source": "lidar+depthpro2", "depth": f"ep/{a.clip}/fused_depth",
                        "lidar_depth": f"ep/{a.clip}/lidar_depth" if a.camera == "wide" else None,
                        "object_masks": {}, "hand_masks": f"ep/{a.clip}/hand_masks", "object_meshes": {}},
             "ground_truth": {"status": "unavailable"}, "outputs_dir": f"ep/{a.clip}"}
        Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(a.manifest, "w"), indent=1)
    print(f"{a.clip}: {n} frames {W}x{H}, fx {intr['fx']:.1f}, {stats.get('lidar', {})}, distortion {stats.get('wide_lens_distortion', {}).get('corner_shift_px', 'n/a')} px at the corner")


if __name__ == "__main__":
    main()
