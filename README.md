# Smart Traffic Management System 🚦

Real-time vehicle detection, density classification, adaptive signal control,
and congestion prediction — powered by YOLOv8 + OpenCV.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with a traffic video (auto-downloads yolov8n.pt on first run)
python main.py --video video.mp4

# 3. Save annotated output
python main.py --video video.mp4 --output out.mp4

# 4. Use your webcam instead
python main.py --video 0
```

## Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |

## HUD at a Glance

| Element | Location |
|---------|----------|
| Vehicle count + density + prediction | Top-left panel |
| Signal state (RED/YELLOW/GREEN) + countdown | Top-right panel |
| Bounding boxes (colour = density) | On each vehicle |

## Density Thresholds

| Level  | Vehicles | GREEN time |
|--------|----------|------------|
| LOW    | 0 – 5    | 10 s       |
| MEDIUM | 6 – 15   | 20 s       |
| HIGH   | > 15     | 30 s       |

YELLOW is always 3 s.
