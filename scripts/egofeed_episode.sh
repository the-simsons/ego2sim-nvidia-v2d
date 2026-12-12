#!/usr/bin/env bash
# One EgoFeed take (iPhone wide camera + LiDAR) -> a FlashCHORD-ready multi-object floating-Sharpa reference, video only.
#   egofeed_episode.sh CLIP GPU NAME=MASK_ID[=MESH[=ASSET]] [NAME=MASK_ID[=MESH[=ASSET]] ...]
# MESH omitted or "auto" (the default): the mesh is built from this take alone (tools/depth_fusion.py on the fused
# depth over the frames where the object sits still, Pi3X camera; no scan, no measured size, no shape prior) into
# DATA/ep/CLIP/mesh_auto/NAME.obj, with asset name NAME_CLIP. ASSET (default NAME) is the simulator asset name; give a
# new one whenever the mesh changes (the loader refuses to reuse a name with a different mesh).
# Needs (tools/egofeed_ingest.py + stage 1): DATA/clips/CLIP/frames, DATA/ep/CLIP/{stereo/, masks/<id>, hand_masks/,
# fused_depth/ (Depth Pro 2 scaled to LiDAR)}. The object listed with REST=1 in the env (default: the last one) is the
# resting anchor for the joint camera refinement; jump repair runs on every object.
# Chain: Pi3X camera (scaled to the depth) -> video-only meshes -> FoundationPose per object -> joint camera/object
#   pose graph -> fp_repair
#   -> settle resting objects on their support (the anchor first, on the table; the others may rest on it)
#   -> hands (WiLoR + SAM 2 masks + depth) -> clean / object gap fill -> bundle -> loader -> retarget -> merge objects.
# Env: E2S_DATA (data root), REF_FPS (default 30.0), DEVICE (loader + retarget, default cuda:0), REST (anchor object name).
# Output: ~/v2d/ego2sim/train/CLIP/{processed/sequence_id=CLIP/robot_name=sharpa_wave, reconstructed_stage}, with a
# provenance.json (trajectory_source video) in the partition. Stages are skipped when their output exists.
set -uo pipefail
CLIP=${1:?clip}; GPU=${2:?gpu}; shift 2
OBJS=("$@"); [ ${#OBJS[@]} -gt 0 ] || { echo "need NAME=MASK_ID=MESH[=ASSET]"; exit 2; }
source ~/v2d/env.sh >/dev/null 2>&1
REPO=$(cd "$(dirname "$0")/.." && pwd)
B=/usr1/e2s/rborah_v2d; R=${E2S_DATA:?set E2S_DATA}; E=$R/ep/$CLIP; S=$E/stereo; W=~/v2d/ego2sim; T=$W/train/$CLIP
RECON=~/v2d/vtd_pinned/reconstruction; HOST=~/v2d/envs/recon_host/.venv/bin/python; CV=~/v2d/envs/v2d_sam2/.venv/bin/python
RGPY=~/v2d/envs/rg_retarget/.venv/bin/python; FPY=~/v2d/envs/v2d_foundation_pose/.venv/bin/python; HAMER=~/v2d/envs/v2d_hamer/.venv/bin/python; PI3=$B/envs/pi3/bin/python
export CUDA_VISIBLE_DEVICES=$GPU
t0=$SECONDS; lap() { echo "[$CLIP $((SECONDS - t0)) s] $*"; }
retry() { for t in 1 2 3; do "$@" && return 0; echo "  attempt $t failed; retrying in 60 s"; sleep 60; done; return 1; }
K=$S/intrinsics_undist.json
KJ=$($CV -c "import json; k = json.load(open('$K')); print(json.dumps({x: k[x] for x in ('fx', 'fy', 'cx', 'cy')}))")
names=(); ids=(); meshes=(); assets=()
for o in "${OBJS[@]}"; do
  IFS='=' read -r nm id ms as <<< "$o"; names+=("$nm"); ids+=("$id")
  if [ -z "$ms" ] || [ "$ms" = auto ]; then meshes+=("$E/mesh_auto/$nm.obj"); assets+=("${as:-${nm}_$CLIP}")
  else meshes+=("$ms"); assets+=("${as:-$nm}"); fi
done
REST=${REST:-${names[-1]}}

# 0. camera: Pi3X scaled to the depth (needs no tracker or mesh)
if [ ! -f $E/camera_vo_pi3.npz ]; then
  retry env HF_HOME=$B/hf HF_HUB_OFFLINE=1 $PI3 -W ignore $REPO/tools/pi3_camera.py --frames $R/clips/$CLIP/frames \
    --out $E/camera_vo_pi3.npz --scale-depth $E/fused_depth \
    --exclude "$(for id in "${ids[@]}"; do echo -n "$E/masks/$id,"; done)$E/hand_masks" > $E/pi3.log 2>&1 \
    || { echo "Pi3X failed"; tail -5 $E/pi3.log; exit 1; }
fi
lap "camera: Pi3X"

# 0b. meshes from this take alone (depth fusion over the still frames; CPU)
for i in "${!names[@]}"; do
  ms=${meshes[$i]}; [ "$ms" = "$E/mesh_auto/${names[$i]}.obj" ] || continue; [ -f "$ms" ] && continue
  mkdir -p $E/mesh_auto
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 $FPY -I $REPO/tools/depth_fusion.py $E ${ids[$i]} "$ms" --camera $E/camera_vo_pi3.npz     --depth-dir $E/fused_depth --still 0.015 --voxel 0 --canonical --footprint --edge-filter 0.01 --carve-dilate 3     --color-frames $R/clips/$CLIP/frames > "$ms.log" 2>&1 || { echo "mesh ${names[$i]} failed"; tail -5 "$ms.log"; exit 1; }
  echo "  mesh ${names[$i]}: $(grep -E 'extents' "$ms.log" | sed -E 's/.*extents/extents/' | cut -c1-80)"
done

# 1. object tracks
for i in "${!names[@]}"; do
  nm=${names[$i]}; [ -n "$(ls $E/fp_$nm 2>/dev/null)" ] && continue
  fp() { (cd $RECON && $HOST -c "
from v2d.foundation_pose.docker.run_video_to_poses import run_video_to_poses
run_video_to_poses('$S/cam_a_undist.mp4', '$E/fused_depth', '$E/masks/${ids[$i]}', '$K', '${meshes[$i]}', '$E/fp_$nm',
                   'data/weights/foundation_pose', backend='nvlabs_pytorch', target_width=1014, target_height=760,
                   mask_depth=True, reregister_iou_thresh=0.3, n_particles=16)" > $E/fp_$nm.log 2>&1); }
  retry fp || { echo "FoundationPose $nm failed"; tail -8 $E/fp_$nm.log; exit 1; }
done
lap "FoundationPose: $(for nm in "${names[@]}"; do echo -n "$nm $(ls $E/fp_$nm/*.json | wc -l) "; done)"

# 2. camera: joint pose graph with the resting anchor object
for i in "${!names[@]}"; do [ "${names[$i]}" = "$REST" ] && rid=${ids[$i]}; done
[ -f $E/camera_vo.npz ] || CUDA_VISIBLE_DEVICES= $CV -W ignore $REPO/tools/camera_pose_graph.py --vo $E/camera_vo_pi3.npz \
  --poses $E/fp_$REST --mesh "$(for i in "${!names[@]}"; do [ "${names[$i]}" = "$REST" ] && echo "${meshes[$i]}"; done)" \
  --depth $E/fused_depth --intrinsics "$KJ" --object-masks $E/masks/$rid --hand-masks $E/hand_masks \
  --out $E/camera_vo.npz --no-table --scale-every 10 | cut -c1-200
lap "camera: Pi3X + joint refinement on $REST"
for i in "${!names[@]}"; do
  nm=${names[$i]}; [ -n "$(ls $E/fp_${nm}_rep 2>/dev/null)" ] && continue
  CUDA_VISIBLE_DEVICES= $CV -W ignore $REPO/tools/fp_repair.py --poses $E/fp_$nm --camera $E/camera_vo.npz --mesh "${meshes[$i]}" \
    --intrinsics "$KJ" --object-masks $E/masks/${ids[$i]} --hand-masks $E/hand_masks --out $E/fp_${nm}_rep | cut -c1-200
done

# 2b. settle resting objects (anchor first; the others may rest on the anchor)
order=(); for i in "${!names[@]}"; do [ "${names[$i]}" = "$REST" ] && order=("$i" "${order[@]}") || order+=("$i"); done
for i in "${order[@]}"; do
  nm=${names[$i]}; [ -n "$(ls $E/fp_${nm}_settled 2>/dev/null)" ] && continue
  sup=""; [ "$nm" != "$REST" ] && sup="--supports $E/fp_${REST}_settled=$(for j in "${!names[@]}"; do [ "${names[$j]}" = "$REST" ] && echo "${meshes[$j]}"; done)"
  CUDA_VISIBLE_DEVICES= $CV -W ignore $REPO/tools/settle_resting.py --poses $E/fp_${nm}_rep --camera $E/camera_vo.npz --mesh "${meshes[$i]}"     --depth $E/fused_depth --intrinsics "$KJ" --object-masks $E/masks/${ids[$i]} --hand-masks $E/hand_masks --out $E/fp_${nm}_settled $sup | cut -c1-400
done

# 3. hands
hand_ids=$(ls $E/hand_masks | tr '\n' ',' | sed 's/,$//')
objm=$(for id in "${ids[@]}"; do echo -n "$E/masks/$id,"; done | sed 's/,$//')
[ -d $E/hands/hands_by_side ] || retry $HOST ~/v2d/tools/ego_hands.py $S $E/hands --hands "$hand_ids" --hand-masks $E/hand_masks \
  --object-masks "$objm" --depth-dir $E/fused_depth --gpu 0 > $E/ego_hands.log 2>&1 || { echo "hands failed"; tail -8 $E/ego_hands.log; exit 1; }
echo "  $(grep -E 'votes|real aligned|after filling' $E/ego_hands.log | tr '\n' ';' | cut -c1-300)"
nfr=$(ls $R/clips/$CLIP/frames | wc -l)
fps_dirs=$(for i in "${!names[@]}"; do echo -n "$E/fp_${names[$i]}_settled=${meshes[$i]},"; done | sed 's/,$//')
for side in left right; do
  [ -n "$(ls $E/hands/hands_by_side/$side 2>/dev/null)" ] || continue
  [ -d $E/hands/clean/$side ] || $CV ~/v2d/tools/clean_hand_tracks.py $E/camera_vo.npz $E/hands/hands_by_side/$side $E/hands/clean/$side \
    --fps 30 2>&1 | grep -v -i warn | tail -1
  [ -d $E/hands/objfill/$side ] || $HAMER ~/v2d/tools/fill_hand_gaps_object.py $E/camera_vo.npz $E/hands/clean/$side \
    $E/hands/objfill/$side --objects "$fps_dirs" --frames "$nfr" 2>&1 | grep -v -i warn | tail -1
done
hand_dir() { [ -n "$(ls $E/hands/objfill/$1 2>/dev/null)" ] && echo "$E/hands/objfill/$1" || true; }
lap "hands: left $(ls $E/hands/objfill/left 2>/dev/null | wc -l), right $(ls $E/hands/objfill/right 2>/dev/null | wc -l) of $nfr frames"

# 4. bundle -> loader -> retarget -> support, one object at a time, then merge into one partition
excl=$(ls -d $E/masks/* $E/hand_masks/* | tr '\n' ',' | sed 's/,$//')
objargs=(); for i in "${!names[@]}"; do objargs+=("${assets[$i]}=$E/fp_${names[$i]}_settled=${meshes[$i]}"); done
LEFT_HAND=$(hand_dir left) RIGHT_HAND=$(hand_dir right) RETARGET_ARGS="--smooth_reference --adaptive_offset" REF_FPS=${REF_FPS:-30.0} \
  TRAJ_SOURCE=video DEPTH_SOURCE=lidar+depthpro2 DEVICE=${DEVICE:-cuda:0} GPU=0 \
  bash $REPO/scripts/ego2sim_episode.sh "$CLIP" "$S" "$E/camera_vo.npz" "$excl" "${objargs[@]}" > $E/episode.log 2>&1
rc=$?
grep -E "Loaded|table top|rror|Traceback|Reusing" $E/episode.log | cut -c1-220 | tail -8
[ $rc -eq 0 ] || { echo "ego2sim_episode.sh failed (exit $rc): see $E/episode.log"; exit 1; }
specs=(); for as in "${assets[@]}"; do
  pq=$(ls $W/processed/sequence_id=${CLIP}_$as/robot_name=sharpa_wave/*.parquet 2>/dev/null | head -1)
  [ -n "$pq" ] || { echo "no retargeted parquet for ${CLIP}_$as"; exit 1; }
  specs+=("${CLIP}_$as::$pq::$W/bundles/${CLIP}_$as/outputs/result")
done
rm -rf "$T"; mkdir -p "$T/processed" "$T/reconstructed_stage"
(cd ~/v2d/vtd_pinned/robotic_grounding && $RGPY ~/v2d/tools/merge_sharpa_objects.py "$T/processed" "$CLIP" "$W/reconstructed_stage" \
  "${specs[@]}" 2>&1 | grep -E "merged|support:|rror" | cut -c1-200)
cp "$W/reconstructed_stage/${CLIP}_sharpa_wave_support.usda" "$T/reconstructed_stage/" 2>/dev/null
P=$T/processed/sequence_id=$CLIP/robot_name=sharpa_wave
ls $P/*.parquet > /dev/null 2>&1 || { echo "merge produced no parquet in $P"; exit 1; }
$CV -c "
import sys; sys.path.insert(0, '$REPO')
from e2s import provenance
provenance.write('$P', provenance.make('video', depth_source='lidar+depthpro2', builder='scripts/egofeed_episode.sh',
                 clip='$CLIP', camera='camera_vo.npz (Pi3X + joint pose graph)', objects='${names[*]}'))"
$RGPY ~/v2d/tools/check_reference_contacts.py "$P" --every 100000 2>&1 | grep -v -i warn | grep -E "jumps|frames within" | cut -c1-220
lap "ready: $P"
