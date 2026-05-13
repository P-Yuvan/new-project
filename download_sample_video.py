"""
download_sample_video.py
------------------------
Downloads a free traffic sample video for testing the Smart Traffic
Management System.  Run once before main.py.
"""

import urllib.request, os, sys

SAMPLE_URL = (
    "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
)

# A short publicly-available traffic clip from Wikimedia Commons
# (real traffic footage, ~30 s, ~3 MB)
TRAFFIC_URL = (
    "https://archive.org/download/traffic-footage-sample/traffic.mp4"
)

# Fallback: use YT-dlp friendly URL via a known test stream
FALLBACK_URLS = [
    # Pexels free traffic stock video (direct MP4)
    "https://videos.pexels.com/video-files/3843438/3843438-hd_1280_720_25fps.mp4",
    # Another pexels clip
    "https://videos.pexels.com/video-files/2328495/2328495-hd_1920_1080_30fps.mp4",
]

OUT = "video.mp4"


def download(url: str, dest: str) -> bool:
    print(f"[INFO] Trying: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            downloaded = 0
            chunk = 1024 * 64
            while True:
                data = r.read(chunk)
                if not data:
                    break
                f.write(data)
                downloaded += len(data)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:5.1f}%  ({downloaded//1024} KB)", end="", flush=True)
        print()
        return True
    except Exception as e:
        print(f"[WARN] Failed: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


if os.path.exists(OUT):
    size = os.path.getsize(OUT)
    print(f"[INFO] '{OUT}' already exists ({size//1024} KB). Delete it to re-download.")
    sys.exit(0)

print("[INFO] Downloading sample traffic video …")
for url in FALLBACK_URLS:
    if download(url, OUT):
        print(f"[OK] Saved as '{OUT}' — run:  python main.py")
        sys.exit(0)

print(
    "\n[ERROR] All downloads failed (network issue or URL changed).\n"
    "Please manually place any traffic video file as 'video.mp4' in this folder,\n"
    "then run:  python main.py\n"
    "Free sources: https://www.pexels.com/search/videos/traffic/"
)
sys.exit(1)
