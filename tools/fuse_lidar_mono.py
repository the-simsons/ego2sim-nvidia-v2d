"""Fuse coarse metric LiDAR depth with sharp monocular depth (Depth Pro 2): mono x a correction map.

The correction is ratio = LiDAR / mono at LiDAR resolution (320 x 240), so large surfaces take LiDAR's geometry (the
monocular model flattens heights seen from above: a 21 cm box read as ~11 cm) while edges and small things keep the
monocular detail. Inside --keep-mono masks (dilated; small objects that LiDAR's grid blurs, e.g. a 4 cm block read as
~2 cm) the ratio is not measured but filled in from around them, so those objects keep the monocular shape at the local
metric scale. Missing LiDAR pixels are filled the same way.

    python tools/fuse_lidar_mono.py --lidar LIDAR_DIR --mono MONO_DIR --out OUT_DIR [--keep-mono MASKDIR[,MASKDIR]]
Inputs and outputs are v2d depth PNGs (pixel = 65535 / (depth_m + 1)); LiDAR PNGs are nearest-upsampled maps from
tools/egofeed_ingest.py. Prints the per-frame median correction (how far the monocular scale was off)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2s.masks import mask_dirs, union  # noqa: E402


def decode(p):
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
    d = 65535.0 / np.maximum(raw, 1.0) - 1.0
    d[(raw >= 65535) | (raw <= 0)] = 0
    return d


def encode(d):
    return np.where(d > 0, np.clip(65535.0 / (d + 1.0), 1, 65534), 65535).astype(np.uint16)


def fill(r, w, sizes=(3, 7, 15, 31, 63)):
    """Fill r where w == 0 by normalised convolution with growing windows; keep measured values."""
    out = r.copy()
    have = w > 0
    for s in sizes:
        if have.all():
            break
        num = cv2.blur(np.where(have, out, 0).astype(np.float32), (s, s))
        den = cv2.blur(have.astype(np.float32), (s, s))
        new = (den > 1e-3) & ~have
        out[new] = num[new] / den[new]
        have = have | new
    out[~have] = np.median(out[have]) if have.any() else 1.0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--mono", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-mono", default="", help="mask dirs whose regions keep the monocular shape")
    ap.add_argument("--lidar-size", default="320x240")
    ap.add_argument("--dilate", type=int, default=31, help="full-resolution dilation of the keep-mono masks (px)")
    a = ap.parse_args(argv)
    lw, lh = (int(x) for x in a.lidar_size.split("x"))
    keep = mask_dirs(a.keep_mono) if a.keep_mono else []
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meds = []
    for f in sorted(Path(a.mono).glob("[0-9]*.png")):
        M = decode(f)
        lp = Path(a.lidar) / f.name
        if not lp.is_file():
            continue
        H, W = M.shape
        L = cv2.resize(decode(lp), (lw, lh), interpolation=cv2.INTER_NEAREST)
        Ms = cv2.resize(M, (lw, lh), interpolation=cv2.INTER_AREA)
        ok = (L > 0.1) & (L < 4) & (Ms > 0.1) & (Ms < 4)
        if keep:
            km = cv2.dilate(union(keep, int(f.stem), (H, W)), np.ones((a.dilate, a.dilate), np.uint8))
            ok &= cv2.resize(km, (lw, lh), interpolation=cv2.INTER_NEAREST) == 0
        r = np.where(ok, L / np.maximum(Ms, 1e-3), 0).astype(np.float32)
        r = fill(r, ok.astype(np.float32))
        r = cv2.medianBlur(r, 3)
        meds.append(float(np.median(r[ok])) if ok.any() else np.nan)
        R = cv2.resize(r, (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out / f.name), encode(np.where(M > 0, M * R, 0)))
    m = np.array(meds)
    json.dump({"frames": int(len(m)), "correction_median": float(np.nanmedian(m)), "correction_p10_p90":
               [float(np.nanpercentile(m, 10)), float(np.nanpercentile(m, 90))], "keep_mono": a.keep_mono}, open(out / "fuse.json", "w"), indent=1)
    print(f"{out}: {len(m)} frames; LiDAR/mono correction median {np.nanmedian(m):.3f} (p10 {np.nanpercentile(m, 10):.3f}, p90 {np.nanpercentile(m, 90):.3f})")


if __name__ == "__main__":
    main()
