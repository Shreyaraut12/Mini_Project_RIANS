"""
main.py — RIANS: Risk-Aware Intelligent Assistive Navigation System
Main detection loop with DroidCam support, frame skipping, and risk overlay.

Camera priority:
  1. DroidCam WiFi  → http://<PHONE_IP>:4747/video
  2. Webcam fallback → cv2.VideoCapture(0)

Run: python main.py
Stop: press ESC
"""

import csv
import os
import signal
import cv2
import time
import logging

from audio_server import start_server
start_server()

from detector import ObjectDetector
from tracker import ObjectTracker
from risk_scoring import (
    get_object_weight, get_distance_zone,
    get_direction, get_zone_weight,
    compute_risk, RISK_COLORS, STATIC_OBJECTS,
)
from audio_alert import AudioAlertSystem
from utils import draw_navigation_zones

# ── Constants ────────────────────────────────────────────────────────────────
PHONE_IP        = "10.198.113.152"   # Update if DroidCam IP changes
CAMERA_SOURCE   = f"http://{PHONE_IP}:8080/video"
INFERENCE_EVERY = 2                 # Run YOLO every N frames (CPU performance)
RECONNECT_AFTER = 30                # Consecutive drop limit before reconnect
MAX_RECONNECTS  = 5                 # Give up after this many reconnect attempts

# ── Init ─────────────────────────────────────────────────────────────────────
detector = ObjectDetector()
tracker  = ObjectTracker()
audio    = AudioAlertSystem()

# ── CSV logger ────────────────────────────────────────────────────────────────
_LOG_PATH    = "rians_log.csv"
_log_file    = open(_LOG_PATH, "a", newline="", encoding="utf-8")
_csv         = csv.writer(_log_file)
if os.path.getsize(_LOG_PATH) == 0:
    _csv.writerow([
        "timestamp", "track_id", "class_name", "risk_score",
        "risk_level", "zone", "motion", "distance_label",
        "spoken", "suppressed_reason",
    ])
    _log_file.flush()


def open_camera(source) -> cv2.VideoCapture:
    """Open a VideoCapture source and set resolution to 640×480."""
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def process_boxes(boxes, names: dict, id_offset: int,
                  frame_area: float, frame_width: int,
                  color_override=None) -> list[dict]:
    """
    Score all detections from one model and return a list of result dicts.

    Static objects (stair, door, pole, etc.) always get M=1.0 / "stationary"
    because they cannot move — only the user moves toward them.

    Args:
        boxes:          Ultralytics Boxes object (may be None or have id=None).
        names:          Model class names dict {id: name}.
        id_offset:      Added to raw track IDs (0=custom, 10000=COCO).
        frame_area:     Frame pixel area (height × width).
        frame_width:    Frame pixel width for zone calculation.
                        Must be frame.shape[1] (NOT frame.shape[0]).
        color_override: Force a specific BGR color (for COCO model objects).

    Returns:
        List of scored object dicts.
    """
    scored = []
    if boxes is None or boxes.id is None:
        return scored

    conf_threshold = 0.4 if id_offset == 0 else 0.5

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id   = int(box.cls[0])
        cls_name = names[cls_id]
        track_id = int(box.id[0]) + id_offset

        # Zone uses the bounding box CENTER x-coordinate, not the left edge.
        # frame_width comes from frame.shape[1].
        cx        = (x1 + x2) / 2
        direction = get_direction(cx, frame_width)
        box_area  = (x2 - x1) * (y2 - y1)

        W                    = get_object_weight(cls_name)
        dist_label, D        = get_distance_zone(box_area, frame_area)
        motion_label, M      = tracker.get_motion(track_id, box_area)

        # Bug 2 fix: static objects cannot approach the user — the user walks
        # toward them. Force motion to stationary so risk score is not inflated
        # and audio never says "approaching" or "moving toward you".
        if cls_name in STATIC_OBJECTS:
            motion_label = "stationary"
            M            = 1.0

        Z                    = get_zone_weight(direction)
        risk_level, risk_score = compute_risk(W, D, M, Z)

        color = color_override if color_override else RISK_COLORS[risk_level]

        scored.append({
            "track_id":   track_id,
            "class_name": cls_name,
            "bbox":       (x1, y1, x2, y2),
            "direction":  direction,
            "dist_label": dist_label,
            "motion":     motion_label,
            "risk_level": risk_level,
            "risk_score": risk_score,
            "color":      color,
            "W": W, "D": D, "M": M, "Z": Z,
        })

    return scored


def draw_detections(frame, all_scored: list[dict]) -> None:
    """
    Draw bounding boxes, labels, and HIGH-risk markers on frame in-place.

    HIGH risk objects get a red double-border and the W×D×M×Z breakdown.
    """
    for obj in all_scored:
        x1, y1, x2, y2 = [int(v) for v in obj["bbox"]]
        color = obj["color"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = (f"{obj['class_name']} | {obj['direction']} | "
                 f"{obj['dist_label']} | R:{obj['risk_score']:.2f} | "
                 f"{obj['risk_level']}")
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if obj["risk_level"] == "HIGH":
            # Red outer border
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                          (0, 0, 255), 3)
            cv2.putText(frame, "! HIGH RISK !",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            # W×D×M×Z formula breakdown
            formula = (f"W:{obj['W']} x D:{obj['D']:.2f} x "
                       f"M:{obj['M']} x Z:{obj['Z']}")
            cv2.putText(frame, formula, (x1, y2 + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


# ── Camera setup ─────────────────────────────────────────────────────────────
print(f"Connecting to DroidCam at {CAMERA_SOURCE}...")
cap = open_camera(CAMERA_SOURCE)
time.sleep(3)   # Give HTTP stream more time to stabilize

# isOpened() alone is unreliable for HTTP streams — verify by reading a test frame
reconnect_count = 0
droidcam_ok = False
if cap.isOpened():
    ret, _test = cap.read()
    droidcam_ok = ret and _test is not None

if not droidcam_ok:
    print(f"DroidCam at {CAMERA_SOURCE} unavailable — verify IP and that DroidCam app is running")
    print("Falling back to webcam (index 0)...")
    cap.release()
    cap = open_camera(0)
else:
    print("DroidCam connected.")

cv2.namedWindow("RIANS - Risk Navigation", cv2.WINDOW_NORMAL)
cv2.resizeWindow("RIANS - Risk Navigation", 1280, 720)

# ── State ─────────────────────────────────────────────────────────────────────
fps_counter  = 0
fps_start    = time.time()
fps_display  = 0
frame_count  = 0
drop_count   = 0
last_overlay = None   # Last processed frame — shown on skipped frames

# ── Session stats ─────────────────────────────────────────────────────────────
session_start    = time.time()
total_objects    = 0
total_spoken     = 0
total_suppressed = 0
seen_track_ids: set[int] = set()
top_danger: list[dict]   = []   # max 3 entries, highest risk_score seen

# ── Ctrl+C handler — sets flag so cleanup still runs ─────────────────────────
_running = True

def _handle_sigint(sig, frame):
    global _running
    _running = False

signal.signal(signal.SIGINT, _handle_sigint)

print("RIANS Running — press ESC to quit")

# ── Main loop ────────────────────────────────────────────────────────────────
while _running:
    ret, frame = cap.read()

    # ── Handle frame drops ───────────────────────────────────────────────────
    if not ret or frame is None:
        drop_count += 1
        print(f"\rFrame drop #{drop_count}...", end="", flush=True)

        if drop_count > RECONNECT_AFTER:
            reconnect_count += 1
            if reconnect_count > MAX_RECONNECTS:
                print("\nMax reconnects reached — exiting.")
                break
            print(f"\nReconnecting (attempt {reconnect_count}/{MAX_RECONNECTS})...")
            cap.release()
            time.sleep(1)
            cap = open_camera(CAMERA_SOURCE)
            drop_count = 0

        time.sleep(0.05)
        continue

    drop_count = 0
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]   # width = frame.shape[1] — correct for zone calc
    frame_area  = width * height
    frame_count += 1

    draw_navigation_zones(frame, width, height)

    # ── Frame skip — show last overlay on skipped frames ─────────────────────
    if frame_count % INFERENCE_EVERY != 0:
        display = last_overlay if last_overlay is not None else frame
        cv2.imshow("RIANS - Risk Navigation", display)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── Detection ────────────────────────────────────────────────────────────
    try:
        custom_boxes, coco_boxes, custom_names, coco_names = detector.detect(frame)
    except Exception as e:
        print(f"\nDetection error: {e}")
        cv2.imshow("RIANS - Risk Navigation", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── Score all detections (custom + COCO) ─────────────────────────────────
    custom_scored = process_boxes(custom_boxes, custom_names,
                                  id_offset=0,
                                  frame_area=frame_area,
                                  frame_width=width)
    coco_scored   = process_boxes(coco_boxes, coco_names,
                                  id_offset=10000,           # prevents ID collision
                                  frame_area=frame_area,
                                  frame_width=width,
                                  color_override=(255, 150, 0))

    custom_count = len(custom_scored)
    coco_count   = len(coco_scored)
    all_scored   = custom_scored + coco_scored

    # Sort highest risk first
    all_scored.sort(key=lambda x: x["risk_score"], reverse=True)

    # ── Session stats accumulation ────────────────────────────────────────────
    total_objects += len(all_scored)
    for obj in all_scored:
        seen_track_ids.add(obj["track_id"])
        top_danger.append({
            "class_name": obj["class_name"],
            "risk_score": obj["risk_score"],
            "risk_level": obj["risk_level"],
        })
    top_danger.sort(key=lambda x: x["risk_score"], reverse=True)
    del top_danger[3:]

    # ── Draw overlays ─────────────────────────────────────────────────────────
    draw_detections(frame, all_scored)

    # ── Audio — top-2 HIGH/MEDIUM only ───────────────────────────────────────
    spoken = 0
    for obj in all_scored:
        if spoken >= 2:
            break
        if obj["risk_level"] in ("HIGH", "MEDIUM"):
            was_spoken, suppressed_reason = audio.speak_priority_alert(
                obj["track_id"],
                obj["class_name"],
                obj["motion"],
                obj["direction"],
                obj["risk_score"],
                obj["risk_level"],
                obj["dist_label"],
            )
            spoken += 1
            if was_spoken:
                total_spoken += 1
            else:
                if suppressed_reason in ("cooldown", "low_risk"):
                    total_suppressed += 1
            _csv.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                obj["track_id"],
                obj["class_name"],
                f"{obj['risk_score']:.4f}",
                obj["risk_level"],
                obj["direction"],
                obj["motion"],
                obj["dist_label"],
                was_spoken,
                suppressed_reason,
            ])
            _log_file.flush()

    # ── HUD ──────────────────────────────────────────────────────────────────
    fps_counter += 1
    if time.time() - fps_start >= 1.0:
        fps_display = fps_counter
        fps_counter = 0
        fps_start   = time.time()

    high_count   = sum(1 for o in all_scored if o["risk_level"] == "HIGH")
    medium_count = sum(1 for o in all_scored if o["risk_level"] == "MEDIUM")

    cv2.putText(frame, f"FPS: {fps_display}",
                (10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame,
                f"Detected: {len(all_scored)} | HIGH: {high_count}",
                (width - 320, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Terminal status line — "Custom: X | COCO: Y" verifies both models active
    top_obj = (f"{all_scored[0]['class_name']} {all_scored[0]['risk_score']:.2f}"
               if all_scored else "None")
    print(f"\rDetected:{len(all_scored):2d} | HIGH:{high_count:2d} | "
          f"MEDIUM:{medium_count:2d} | FPS:{fps_display:2d} | "
          f"Custom:{custom_count:2d} | COCO:{coco_count:2d} | "
          f"Top: {top_obj:25s}",
          end="", flush=True)

    last_overlay = frame.copy()   # Save for skipped frames
    cv2.imshow("RIANS - Risk Navigation", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
_log_file.close()
print("\nRIANS stopped.")

# ── Session summary ───────────────────────────────────────────────────────────
runtime = time.time() - session_start
print(f"""
{'═'*52}
{'RIANS SESSION SUMMARY':^52}
{'═'*52}
  Runtime            : {runtime:.1f}s
  Frames processed   : {frame_count}
  Objects detected   : {total_objects}
  Alerts spoken      : {total_spoken}
  Suppressed (cd)    : {total_suppressed}
  Unique track IDs   : {len(seen_track_ids)}
  Top 3 most dangerous:""")
for i, obj in enumerate(top_danger, 1):
    print(f"    {i}. {obj['class_name']:<16} {obj['risk_level']:<6}  score={obj['risk_score']:.3f}")
if not top_danger:
    print("    (none recorded)")
print('═'*52)
