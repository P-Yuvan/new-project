"""
Smart Traffic Management System
================================
Uses YOLOv8 for real-time vehicle detection, density classification,
adaptive traffic signal simulation, and congestion prediction.

Run: python main.py
"""

import cv2
import time
import sys
import os
import argparse
from collections import deque
import numpy as np

# ─────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────

# YOLO vehicle class IDs (COCO dataset)
VEHICLE_CLASSES = {
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
}

# Density thresholds
DENSITY_LOW_MAX    = 5
DENSITY_MEDIUM_MAX = 15

# Signal timings (seconds)
SIGNAL_TIMINGS = {
    "LOW":    {"GREEN": 10, "YELLOW": 3},
    "MEDIUM": {"GREEN": 20, "YELLOW": 3},
    "HIGH":   {"GREEN": 30, "YELLOW": 3},
}

# History window for moving-average prediction
HISTORY_LEN = 30

# Confidence threshold for detection
CONF_THRESHOLD = 0.35

# ─────────────────────────────────────────────────────────────
# 2. COLOUR PALETTE  (BGR for OpenCV)
# ─────────────────────────────────────────────────────────────

COLOR = {
    "LOW":     (50,  200,  50),    # green
    "MEDIUM":  (30,  140, 255),    # orange
    "HIGH":    (50,   50, 220),    # red
    "GREEN":   (50,  210,  50),
    "YELLOW":  (30,  220, 220),
    "RED":     (50,   50, 220),
    "WHITE":   (255, 255, 255),
    "BLACK":   (  0,   0,   0),
    "PANEL":   ( 20,  20,  20),    # dark panel background
    "ACCENT":  ( 90,  90, 220),    # accent for borders
}

ALPHA_PANEL = 0.72   # overlay transparency

# ─────────────────────────────────────────────────────────────
# 3. VEHICLE DETECTION
# ─────────────────────────────────────────────────────────────

def load_model(weights: str = "yolov8n.pt"):
    """Load YOLOv8 model. Downloads automatically on first run."""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("[ERROR] ultralytics not installed. Run:  pip install ultralytics")

    print(f"[INFO] Loading YOLOv8 model: {weights}")
    model = YOLO(weights)
    return model


def detect_vehicles(model, frame):
    """
    Run YOLOv8 inference on frame.
    Returns list of dicts: {x1, y1, x2, y2, label, conf}
    """
    results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    detections = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf  = float(box.conf[0])
        label = VEHICLE_CLASSES[cls_id]

        detections.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "label": label, "conf": conf,
        })

    return detections


# ─────────────────────────────────────────────────────────────
# 4. VEHICLE COUNTING
# ─────────────────────────────────────────────────────────────

def count_vehicles(detections: list) -> int:
    """Return total number of detected vehicles."""
    return len(detections)


# ─────────────────────────────────────────────────────────────
# 5. DENSITY CLASSIFICATION
# ─────────────────────────────────────────────────────────────

def classify_density(count: int) -> str:
    """
    LOW    :  0 – 5  vehicles
    MEDIUM :  6 – 15 vehicles
    HIGH   : > 15  vehicles
    """
    if count <= DENSITY_LOW_MAX:
        return "LOW"
    elif count <= DENSITY_MEDIUM_MAX:
        return "MEDIUM"
    else:
        return "HIGH"


# ─────────────────────────────────────────────────────────────
# 6. CONGESTION PREDICTION (moving average)
# ─────────────────────────────────────────────────────────────

def predict_next_density(history: deque) -> str:
    """
    Uses a simple moving average of the last HISTORY_LEN frame
    vehicle counts to predict the next density level.
    """
    if not history:
        return "LOW"
    avg = sum(history) / len(history)
    return classify_density(round(avg))


# ─────────────────────────────────────────────────────────────
# 7. ADAPTIVE TRAFFIC SIGNAL STATE MACHINE
# ─────────────────────────────────────────────────────────────

class TrafficSignal:
    """
    Simulates RED → GREEN → YELLOW → RED cycle.
    Timings are driven by current density.
    """

    def __init__(self):
        self.state      = "RED"
        self.elapsed    = 0.0        # seconds spent in current phase
        self.last_tick  = time.time()
        self.density    = "LOW"

        # Start in GREEN so the demo looks alive immediately
        self.state   = "GREEN"
        self.elapsed = 0.0

    def _get_phase_duration(self) -> float:
        timings = SIGNAL_TIMINGS[self.density]
        if self.state == "GREEN":
            return timings["GREEN"]
        elif self.state == "YELLOW":
            return timings["YELLOW"]
        else:  # RED
            # RED = total cycle − GREEN − YELLOW
            total  = sum(SIGNAL_TIMINGS[self.density].values())
            red_t  = max(5, 60 - total)   # minimum 5 s red
            return red_t

    def update(self, density: str):
        """Call once per frame with current density."""
        now          = time.time()
        dt           = now - self.last_tick
        self.last_tick = now
        self.density = density
        self.elapsed += dt

        duration = self._get_phase_duration()
        if self.elapsed >= duration:
            self.elapsed = 0.0
            # Advance state
            if self.state == "GREEN":
                self.state = "YELLOW"
            elif self.state == "YELLOW":
                self.state = "RED"
            else:
                self.state = "GREEN"

    @property
    def countdown(self) -> float:
        """Remaining seconds in current phase."""
        return max(0.0, self._get_phase_duration() - self.elapsed)


# ─────────────────────────────────────────────────────────────
# 8. DRAWING / OVERLAY HELPERS
# ─────────────────────────────────────────────────────────────

def draw_bounding_boxes(frame, detections: list, density: str):
    """Draw bounding boxes and labels for each detected vehicle."""
    box_color = COLOR[density]

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        label = f"{det['label']} {det['conf']:.2f}"

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 4, ly + 2),
                      box_color, -1)

        # Label text
        cv2.putText(frame, label, (x1 + 2, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR["WHITE"], 1,
                    cv2.LINE_AA)


def _draw_panel(frame, x: int, y: int, w: int, h: int, alpha: float = ALPHA_PANEL):
    """Draw a semi-transparent dark panel rectangle."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), COLOR["PANEL"], -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    # Thin accent border
    cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR["ACCENT"], 1)


def _put_text(frame, text: str, x: int, y: int, scale: float = 0.65,
              color=(255, 255, 255), thickness: int = 1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_signal_circle(frame, state: str, cx: int, cy: int, radius: int = 18):
    """Draw a filled circle representing the traffic light state."""
    col = COLOR[state]
    cv2.circle(frame, (cx, cy), radius, col, -1)
    cv2.circle(frame, (cx, cy), radius, COLOR["WHITE"], 1)   # ring


def draw_hud(frame, count: int, density: str, signal: TrafficSignal,
             prediction: str):
    """
    Composite HUD drawn over the frame:
    • Info panel (top-left)  – count, density, prediction
    • Signal panel (top-right) – state + countdown + circle
    """
    h, w = frame.shape[:2]
    pad  = 10

    # ── LEFT PANEL ────────────────────────────────────────────
    pW, pH = 260, 120
    _draw_panel(frame, pad, pad, pW, pH)

    density_col = COLOR[density]

    _put_text(frame, "SMART TRAFFIC SYSTEM",
              pad + 8, pad + 20, 0.55, COLOR["WHITE"], 1)
    cv2.line(frame, (pad + 8, pad + 26), (pad + pW - 8, pad + 26),
             COLOR["ACCENT"], 1)

    _put_text(frame, f"Vehicles : {count}",
              pad + 8, pad + 50, 0.60, COLOR["WHITE"])
    _put_text(frame, f"Density  : {density}",
              pad + 8, pad + 74, 0.60, density_col, 2)
    _put_text(frame, f"Predicted: {prediction}",
              pad + 8, pad + 98, 0.55, COLOR["WHITE"])

    # ── RIGHT PANEL ───────────────────────────────────────────
    rpW, rpH = 200, 120
    rx = w - rpW - pad
    _draw_panel(frame, rx, pad, rpW, rpH)

    sig_col = COLOR[signal.state]
    _put_text(frame, "SIGNAL",
              rx + 8, pad + 20, 0.55, COLOR["WHITE"])
    cv2.line(frame, (rx + 8, pad + 26), (rx + rpW - 8, pad + 26),
             COLOR["ACCENT"], 1)

    # Traffic light circle
    draw_signal_circle(frame, signal.state, rx + rpW - 34, pad + 60, 22)

    _put_text(frame, signal.state,
              rx + 8, pad + 60, 0.80, sig_col, 2)
    _put_text(frame, f"{signal.countdown:.1f}s",
              rx + 8, pad + 85, 0.65, COLOR["WHITE"])
    _put_text(frame, f"({density} mode)",
              rx + 8, pad + 108, 0.48, COLOR["WHITE"])


# ─────────────────────────────────────────────────────────────
# 9. MAIN LOOP
# ─────────────────────────────────────────────────────────────

def run(video_path: str, weights: str = "yolov8n.pt",
        output_path: str = None, show: bool = True,
        skip_frames: int = 0):
    """
    Main processing loop.
    video_path   – path to input traffic video (or '0' for webcam)
    weights      – YOLOv8 weights file
    output_path  – if set, saves the annotated video (.avi)
    show         – display window (disable for headless servers)
    skip_frames  – seek to this frame index before starting
    """

    # ── Load model ────────────────────────────────────────────
    model = load_model(weights)

    # ── Open video ────────────────────────────────────────────
    src = 0 if video_path == "0" else video_path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video source: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Source     : {video_path}")
    print(f"[INFO] Resolution : {width}x{height} @ {fps:.1f} fps  ({total} frames)")

    # ── Seek to start frame ───────────────────────────────────
    if skip_frames > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)
        print(f"[INFO] Skipped to frame: {skip_frames}")

    # ── Optional writer ───────────────────────────────────────
    writer = None
    if output_path:
        # XVID is more resilient to interrupted writes than mp4v
        fourcc   = cv2.VideoWriter_fourcc(*"XVID")
        out_file = (output_path
                    if output_path.lower().endswith(".avi")
                    else output_path.rsplit(".", 1)[0] + ".avi")
        writer = cv2.VideoWriter(out_file, fourcc, fps, (width, height))
        print(f"[INFO] Saving to  : {out_file}")

    # ── State ─────────────────────────────────────────────────
    history    = deque(maxlen=HISTORY_LEN)
    signal     = TrafficSignal()
    frame_idx  = skip_frames
    prev_count = 0
    t_start    = time.time()

    print("[INFO] Running — press Q or ESC in the window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # Loop back to beginning when video ends
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx = 0
                prev_count = 0

            frame_idx += 1

            # ── Detect ────────────────────────────────────────
            detections = detect_vehicles(model, frame)
            count      = count_vehicles(detections)

            # EMA smoothing to reduce per-frame count flicker
            count      = int(0.7 * prev_count + 0.3 * count)
            prev_count = count

            # ── Classify + predict ────────────────────────────
            density    = classify_density(count)
            history.append(count)
            prediction = predict_next_density(history)

            # ── Adaptive signal ───────────────────────────────
            signal.update(density)

            # ── Draw overlays ─────────────────────────────────
            draw_bounding_boxes(frame, detections, density)
            draw_hud(frame, count, density, signal, prediction)

            # Frame counter (bottom-right)
            elapsed = time.time() - t_start
            real_fps = frame_idx / elapsed if elapsed > 0 else 0
            _put_text(frame,
                      f"Frame {frame_idx}  |  {real_fps:.1f} fps",
                      width - 210, height - 10,
                      0.42, COLOR["WHITE"])

            # Console heartbeat every 100 frames
            if frame_idx % 100 == 0:
                print(f"  Frame {frame_idx:>5}  |  vehicles={count:>2}  "
                      f"density={density:<6}  signal={signal.state}  "
                      f"pred={prediction}")

            # ── Write output ──────────────────────────────────
            if writer:
                writer.write(frame)

            # ── Display ───────────────────────────────────────
            if show:
                cv2.imshow("Smart Traffic Management System", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):   # Q or ESC
                    print("[INFO] User quit.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    # ── Cleanup ───────────────────────────────────────────────
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"[INFO] Processed {frame_idx} frames. Done.")


# ─────────────────────────────────────────────────────────────
# 10. ENTRY POINT
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Traffic Management System — YOLOv8 + OpenCV"
    )
    parser.add_argument(
        "--video", "-v",
        default="video.mp4",
        help="Path to input video file (default: video.mp4). Use '0' for webcam.",
    )
    parser.add_argument(
        "--weights", "-w",
        default="yolov8n.pt",
        help="YOLOv8 weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Optional path to save annotated output video (e.g. out.avi).",
    )
    parser.add_argument(
        "--skip", "-s",
        type=int, default=0,
        help="Skip to this frame number before processing (useful for demos).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable live video window (useful on headless servers).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Friendly check for input video
    if args.video != "0" and not os.path.isfile(args.video):
        print(f"[WARNING] '{args.video}' not found.")
        # Try to find any video file in the current directory
        candidates = [f for f in os.listdir(".")
                      if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
        if candidates:
            args.video = candidates[0]
            print(f"[INFO]    Auto-detected video: {args.video}")
        else:
            print("[INFO]    No video found — switching to webcam (device 0).")
            args.video = "0"

    run(
        video_path=args.video,
        weights=args.weights,
        output_path=args.output,
        show=not args.no_display,
        skip_frames=args.skip,
    )
