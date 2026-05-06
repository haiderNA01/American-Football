#!/usr/bin/env python3
"""
Milestone 1 — Flag Football Player Detection + Pose Estimation + Tracking
Detector  : YOLOv11n-pose  (17-keypoint COCO pose model)
Tracker   : BoT-SORT  (built into ultralytics)

One model call per frame: detection, pose estimation, and tracking run together.
The bounding boxes feed BoT-SORT; keypoints are drawn on top for visualisation.

Usage:
    python milestone1_tracking.py <video.mp4> <metadata.json> [--output-dir ./output_m1]
"""

import cv2
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ─────────────────────────── CONFIGURATION ───────────────────────────────────

YOLO_MODEL   = "yolo11n-pose.pt"  # pose model: detects + estimates 17 keypoints
CONF_THRESH  = 0.40               # detection confidence (raised from default 0.25)
IOU_THRESH   = 0.45               # NMS IoU
IMG_SIZE     = 1280               # inference resolution; larger = better for far players

# Annotation — bounding box + track label
TRACK_COLOR    = (0, 165, 255)    # orange (BGR) — neutral, no team info yet
TEXT_BG_COLOR  = (0, 110, 190)
TEXT_COLOR     = (255, 255, 255)
BOX_THICKNESS  = 2
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.55
FONT_THICKNESS = 2

# Annotation — pose skeleton
KP_RADIUS      = 4    # keypoint dot radius (px)
KP_CONF_THRESH = 0.4  # only draw a keypoint if its confidence is above this
SKEL_THICKNESS = 2

# COCO-17 skeleton connections with left/right/center colour grouping (BGR)
# Each entry: (kp_a, kp_b, colour)
SKELETON = [
    # head
    (0, 1,  (200, 200,  50)),   # nose  → left eye    — yellow-ish
    (0, 2,  (200, 200,  50)),   # nose  → right eye
    (1, 3,  (200, 200,  50)),   # left eye  → left ear
    (2, 4,  (200, 200,  50)),   # right eye → right ear
    # left arm  (blue side)
    (5, 7,  (255, 100,   0)),   # left shoulder → elbow
    (7, 9,  (255, 180,   0)),   # left elbow    → wrist
    # right arm  (red side)
    (6, 8,  (  0,  60, 255)),   # right shoulder → elbow
    (8, 10, (  0, 120, 255)),   # right elbow    → wrist
    # torso
    (5,  6, (  0, 220,   0)),   # shoulders
    (5, 11, (  0, 220,   0)),   # left shoulder  → left hip
    (6, 12, (  0, 220,   0)),   # right shoulder → right hip
    (11,12, (  0, 220,   0)),   # hips
    # left leg  (blue side)
    (11,13, (255, 100,   0)),
    (13,15, (255, 180,   0)),
    # right leg  (red side)
    (12,14, (  0,  60, 255)),
    (14,16, (  0, 120, 255)),
]

# Keypoint colours (by joint index 0-16)
KP_COLORS = [
    (200,200,50),(200,200,50),(200,200,50),(200,200,50),(200,200,50),  # 0-4 head
    (255,100,0),(0,60,255),                                             # 5-6 shoulders
    (255,100,0),(0,60,255),                                             # 7-8 elbows
    (255,180,0),(0,120,255),                                            # 9-10 wrists
    (255,100,0),(0,60,255),                                             # 11-12 hips
    (255,100,0),(0,60,255),                                             # 13-14 knees
    (255,180,0),(0,120,255),                                            # 15-16 ankles
]

# BoT-SORT hyperparameters tuned for flag football
# Key changes from defaults:
#   track_high_thresh 0.25→0.40  : matches CONF_THRESH; filters sideline phantoms
#   track_low_thresh  0.10→0.20  : second-stage still recovers briefly occluded players
#   new_track_thresh  0.25→0.40  : only start new track on confident detection
#   track_buffer      30→45      : ~1.5 s at 30 fps — handles pile-up occlusion
#   match_thresh      0.80→0.75  : tighter IoU to reduce ID swaps when players cross
#   gmc sparseOptFlow            : global motion compensation for panning camera
BOTSORT_YAML = """\
tracker_type: botsort
track_high_thresh: 0.40
track_low_thresh: 0.20
new_track_thresh: 0.40
track_buffer: 45
match_thresh: 0.75
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: False
model: auto
"""

# Suppress phantom/sideline tracks from annotation
# A track must be seen at least this many frames within the current play
# before its box+skeleton is drawn. Does not affect JSON (all tracks saved).
MIN_HITS_TO_DRAW = 4

# A track is "confirmed" in the summary stats if it has this many frames total
CONFIRMED_MIN_FRAMES = 15

# ─────────────────────────── HELPERS ─────────────────────────────────────────

def time_to_seconds(t: str) -> float:
    """'HH:MM:SS.mmm' → float seconds."""
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_play_segments(json_path: str, fps: float) -> list[dict]:
    """Load play start/end times from metadata JSON, return frame-range dicts."""
    with open(json_path) as f:
        data = json.load(f)
    segs = []
    for i, play in enumerate(data.get("plays", [])):
        s = time_to_seconds(play["start_time"])
        e = time_to_seconds(play["end_time"])
        segs.append({
            "play_index":  i,
            "start_time":  play["start_time"],
            "end_time":    play["end_time"],
            "start_frame": int(s * fps),
            "end_frame":   int(e * fps),
        })
    return segs


def play_index_for_frame(frame_idx: int, segs: list[dict]) -> int | None:
    """Return play_index if frame is inside a play window, else None."""
    for seg in segs:
        if seg["start_frame"] <= frame_idx <= seg["end_frame"]:
            return seg["play_index"]
        if seg["start_frame"] > frame_idx:
            break   # segments are sorted ascending
    return None


def open_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Try H.264 (avc1) first, fall back to mp4v."""
    for fcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fcc), fps, (width, height))
        if writer.isOpened():
            print(f"  VideoWriter codec : {fcc}")
            return writer
    raise RuntimeError("Could not open VideoWriter")


# ─────────────────────── DRAWING FUNCTIONS ───────────────────────────────────

def draw_box_label(frame: np.ndarray,
                   x1: float, y1: float, x2: float, y2: float,
                   track_id: int, conf: float) -> None:
    """Bounding box + track-ID label."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), TRACK_COLOR, BOX_THICKNESS)

    label = f"#{track_id}  {conf:.2f}"
    (tw, th), bl = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
    pad = 3
    cv2.rectangle(frame,
                  (x1, y1 - th - bl - pad * 2),
                  (x1 + tw + pad * 2, y1),
                  TEXT_BG_COLOR, -1)
    cv2.putText(frame, label, (x1 + pad, y1 - bl - pad),
                FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)


def draw_pose(frame: np.ndarray,
              kp_xy: np.ndarray,
              kp_conf: np.ndarray | None) -> None:
    """Draw 17-keypoint skeleton on frame.

    kp_xy   : shape (17, 2) — pixel coordinates
    kp_conf : shape (17,)   — per-keypoint confidence, or None if unavailable
    """
    if kp_conf is None:
        kp_conf = np.ones(17, dtype=np.float32)

    # Skeleton limbs
    for (a, b, color) in SKELETON:
        if kp_conf[a] >= KP_CONF_THRESH and kp_conf[b] >= KP_CONF_THRESH:
            xa, ya = int(kp_xy[a, 0]), int(kp_xy[a, 1])
            xb, yb = int(kp_xy[b, 0]), int(kp_xy[b, 1])
            if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                cv2.line(frame, (xa, ya), (xb, yb), color, SKEL_THICKNESS, cv2.LINE_AA)

    # Joint dots (drawn after lines so they appear on top)
    for k in range(17):
        if kp_conf[k] >= KP_CONF_THRESH:
            x, y = int(kp_xy[k, 0]), int(kp_xy[k, 1])
            if x > 0 and y > 0:
                cv2.circle(frame, (x, y), KP_RADIUS, KP_COLORS[k], -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), KP_RADIUS, (0, 0, 0), 1, cv2.LINE_AA)  # thin outline


# ─────────────────────────── MAIN PIPELINE ───────────────────────────────────

def process_video(video_path: str, json_path: str,
                  output_dir: str = "./output_m1") -> dict:
    """
    Run detection + pose estimation + tracking on play segments of a video.

    Writes:
      - <video_id>_tracked.mp4  : annotated video (same resolution as input)
      - <video_id>_milestone1.json : per-track, per-frame detections + keypoints
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vid_id    = Path(video_path).stem
    out_video = out_dir / f"{vid_id}_tracked.mp4"
    out_json  = out_dir / f"{vid_id}_milestone1.json"

    cfg_path = out_dir / "botsort_football.yaml"
    cfg_path.write_text(BOTSORT_YAML.strip())

    # ── Video properties ──────────────────────────────────────────────────────
    cap     = cv2.VideoCapture(video_path)
    fps     = cap.get(cv2.CAP_PROP_FPS)
    W       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n{'='*65}")
    print(f"  Video  : {video_path}")
    print(f"  Size   : {W}×{H}  |  FPS: {fps:.3f}  |  "
          f"Frames: {n_total}  ({n_total/fps:.1f} s)")

    # ── Play segments ─────────────────────────────────────────────────────────
    segs = load_play_segments(json_path, fps)
    play_frames = sum(s["end_frame"] - s["start_frame"] + 1 for s in segs)
    print(f"  Plays  : {len(segs)}  "
          f"({play_frames} play frames = {play_frames/fps:.1f} s of action)")
    print()
    for seg in segs:
        dur = (seg["end_frame"] - seg["start_frame"]) / fps
        print(f"    [{seg['play_index']:2d}]  {seg['start_time']} → {seg['end_time']}"
              f"  ({dur:.1f}s,  frames {seg['start_frame']}–{seg['end_frame']})")

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\n  Loading {YOLO_MODEL} …")
    model = YOLO(YOLO_MODEL)

    # ── Output writer ─────────────────────────────────────────────────────────
    print(f"  Output : {out_video}")
    writer = open_writer(out_video, fps, W, H)

    # ── Tracking state ────────────────────────────────────────────────────────
    all_tracks: dict[int, dict] = {}   # track_id → accumulated track record
    track_hits: dict[int, int]  = {}   # track_id → hit count within current play
    prev_play_idx = None

    frame_idx = 0
    t0        = time.time()
    print(f"\n  Processing … (detection + pose + tracking)\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        play_idx = play_index_for_frame(frame_idx, segs)

        if play_idx is not None:

            # ── Tracker reset at every play boundary ──────────────────────────
            # We don't call model.track() during inter-play frames, so the tracker
            # clock doesn't advance and stale play-N tracks would contaminate
            # play-N+1 matching. Resetting active tracks forces a clean start.
            # BaseTrack._count is intentionally NOT reset so IDs stay globally
            # unique across the whole video.
            if play_idx != prev_play_idx:
                if prev_play_idx is not None and \
                        hasattr(model, "predictor") and model.predictor is not None:
                    for trk in model.predictor.trackers:
                        trk.reset()
                track_hits.clear()
                prev_play_idx = play_idx

            # ── Detect + pose + track ─────────────────────────────────────────
            results = model.track(
                frame,
                conf=CONF_THRESH,
                iou=IOU_THRESH,
                imgsz=IMG_SIZE,
                tracker=str(cfg_path),
                persist=True,
                verbose=False,
            )

            r = results[0]

            if r.boxes is not None and r.boxes.id is not None:
                # keypoints tensor: shape (N, 17, 3) — x, y, conf
                kp_data = r.keypoints          # may be None if model has no kps
                kp_xy   = kp_data.xy.cpu().numpy()    if kp_data is not None else None
                kp_cf   = kp_data.conf.cpu().numpy()  if kp_data is not None else None

                for i, (box, tid, conf) in enumerate(
                        zip(r.boxes.xyxy, r.boxes.id, r.boxes.conf)):

                    tid_int = int(tid.item())
                    conf_f  = float(conf.item())
                    x1, y1, x2, y2 = box.tolist()

                    # Track hit counter (within current play)
                    track_hits[tid_int] = track_hits.get(tid_int, 0) + 1

                    # Keypoints for this detection (index i aligns with box i)
                    det_kp_xy   = kp_xy[i].tolist()  if kp_xy  is not None else None
                    det_kp_conf = kp_cf[i].tolist()  if kp_cf  is not None else None

                    # ── Store detection in JSON accumulator ───────────────────
                    if tid_int not in all_tracks:
                        all_tracks[tid_int] = {
                            "track_id":    tid_int,
                            "detections":  [],
                            "first_frame": frame_idx,
                            "last_frame":  frame_idx,
                        }
                    all_tracks[tid_int]["detections"].append({
                        "frame":      frame_idx,
                        "time_s":     round(frame_idx / fps, 4),
                        "play_index": play_idx,
                        "bbox": {
                            "x": int(x1), "y": int(y1),
                            "w": int(x2 - x1), "h": int(y2 - y1),
                        },
                        "confidence":  round(conf_f, 4),
                        # COCO-17 keypoints [nose, l_eye, r_eye, l_ear, r_ear,
                        #   l_shoulder, r_shoulder, l_elbow, r_elbow,
                        #   l_wrist, r_wrist, l_hip, r_hip,
                        #   l_knee, r_knee, l_ankle, r_ankle]
                        "keypoints":   det_kp_xy,    # [[x,y], ...] 17 points
                        "kp_conf":     det_kp_conf,  # [conf, ...] 17 values
                    })
                    all_tracks[tid_int]["last_frame"] = frame_idx

                    # ── Annotate frame once track is confirmed ────────────────
                    if track_hits[tid_int] >= MIN_HITS_TO_DRAW:
                        draw_box_label(frame, x1, y1, x2, y2, tid_int, conf_f)
                        if det_kp_xy is not None:
                            draw_pose(frame,
                                      np.array(det_kp_xy,   dtype=np.float32),
                                      np.array(det_kp_conf, dtype=np.float32)
                                      if det_kp_conf else None)

        writer.write(frame)

        # Progress every 300 frames
        if frame_idx % 300 == 0 and frame_idx > 0:
            el  = time.time() - t0
            fps_proc = frame_idx / el
            eta      = (n_total - frame_idx) / fps_proc if fps_proc > 0 else 0
            pct      = frame_idx / n_total * 100
            print(f"    frame {frame_idx:5d}/{n_total}  ({pct:.1f}%)  "
                  f"{fps_proc:.1f} f/s  ETA {eta:.0f}s  "
                  f"tracks: {len(all_tracks)}")

        frame_idx += 1

    cap.release()
    writer.release()

    elapsed = time.time() - t0
    rt_factor = (n_total / fps) / elapsed
    print(f"\n  Done in {elapsed:.1f}s  ({rt_factor:.2f}x realtime)")

    # ── Finalize track records ────────────────────────────────────────────────
    for t in all_tracks.values():
        t["frame_count"] = len(t["detections"])
        t["plays_seen"]  = sorted(set(d["play_index"] for d in t["detections"]))
        t["avg_conf"]    = round(
            sum(d["confidence"] for d in t["detections"]) / max(1, t["frame_count"]), 4
        )

    # ── Per-play stats ────────────────────────────────────────────────────────
    per_play_stats: dict[int, dict] = {}
    for seg in segs:
        pi    = seg["play_index"]
        p_len = seg["end_frame"] - seg["start_frame"] + 1
        p_tracks = [
            t for t in all_tracks.values()
            if any(d["play_index"] == pi for d in t["detections"])
        ]
        p_confirmed = [
            t for t in p_tracks
            if sum(1 for d in t["detections"] if d["play_index"] == pi)
               >= CONFIRMED_MIN_FRAMES
        ]
        cov = [
            sum(1 for d in t["detections"] if d["play_index"] == pi) / p_len
            for t in p_confirmed
        ] or [0.0]
        per_play_stats[pi] = {
            "play_index":       pi,
            "total_tracks":     len(p_tracks),
            "confirmed_tracks": len(p_confirmed),
            "avg_coverage":     round(sum(cov) / len(cov), 3),
            "max_coverage":     round(max(cov), 3),
        }

    # ── Build output JSON ─────────────────────────────────────────────────────
    confirmed_total = sum(1 for t in all_tracks.values()
                          if t["frame_count"] >= CONFIRMED_MIN_FRAMES)
    output = {
        "video_info": {
            "video_path":   str(video_path),
            "video_fps":    fps,
            "video_width":  W,
            "video_height": H,
            "total_frames": n_total,
            "duration_s":   round(n_total / fps, 3),
            "processed_at": datetime.now().isoformat(),
        },
        "pipeline": {
            "detector":              YOLO_MODEL,
            "tracker":               "BoT-SORT",
            "conf_threshold":        CONF_THRESH,
            "iou_threshold":         IOU_THRESH,
            "img_size":              IMG_SIZE,
            "min_hits_to_annotate":  MIN_HITS_TO_DRAW,
            "confirmed_min_frames":  CONFIRMED_MIN_FRAMES,
            "pose_keypoints":        "COCO-17",
            "tracker_config":        BOTSORT_YAML.strip(),
        },
        "play_segments":  segs,
        "tracks":         all_tracks,
        "per_play_stats": per_play_stats,
        "summary": {
            "total_unique_tracks": len(all_tracks),
            "confirmed_tracks":    confirmed_total,
            "plays_processed":     len(segs),
            "play_frames_total":   play_frames,
            "processing_fps":      round(n_total / elapsed, 1),
            "realtime_factor":     round(rt_factor, 2),
            "processing_time_s":   round(elapsed, 1),
        },
    }

    with open(out_json, "w") as f:
        json.dump(output, f, indent=2)

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n  {'─'*58}")
    print(f"  Annotated video  : {out_video}")
    print(f"  Track JSON       : {out_json}")
    print(f"  Total tracks     : {len(all_tracks)}")
    print(f"  Confirmed tracks : {confirmed_total}  (≥{CONFIRMED_MIN_FRAMES} frames)")
    print()
    print(f"  {'Play':>4}  {'All tracks':>10}  {'Confirmed':>9}  {'MaxCov':>7}")
    for pi, s in sorted(per_play_stats.items()):
        print(f"  {pi:>4}  {s['total_tracks']:>10}  "
              f"{s['confirmed_tracks']:>9}  {s['max_coverage']:>7.1%}")
    print(f"  {'─'*58}\n")

    return output


# ─────────────────────────── CLI ENTRY POINT ─────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Milestone 1: Flag Football Detection + Pose + Tracking"
    )
    ap.add_argument("video",        help="Input .mp4 video path")
    ap.add_argument("json",         help="Metadata .json with play timestamps")
    ap.add_argument("--output-dir", default="./output_m1",
                    help="Directory for outputs (default: ./output_m1)")
    args = ap.parse_args()
    process_video(args.video, args.json, args.output_dir)
