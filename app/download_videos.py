"""Download the AIRS videos (public supplementary material) into data/videos.

Only needed to see real frames in the app; the model itself uses the poses in data/poses.
python download_videos.py            # all 295 videos, about 1 GB
python download_videos.py GKR_02     # one exercise
Each file is written to a .part file first and retried up to 3 times, so a broken
connection never leaves a half-downloaded video behind.
"""
import json, sys, time, urllib.request
from pathlib import Path

ids = json.load(open(Path(__file__).parent / "data" / "video_ids.json"))
out = Path(__file__).parent / "data" / "videos"; out.mkdir(parents=True, exist_ok=True)
want = [n for n in sorted(ids) if not sys.argv[1:] or any(n.startswith(p + "_") or n == p + ".mp4" for p in sys.argv[1:])]
failed = []
for i, name in enumerate(want, 1):
    dst = out / name
    if dst.exists() and dst.stat().st_size > 0:
        continue
    url = f"https://drive.usercontent.google.com/download?id={ids[name]}&export=download&confirm=t"
    print(f"[{i}/{len(want)}] {name}", flush=True)
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, part)
            part.replace(dst)
            break
        except Exception as e:
            print(f"  retry {attempt + 1}/3: {e}", flush=True)
            time.sleep(5)
    else:
        failed.append(name)
        part.unlink(missing_ok=True)
print("done:", len(want) - len(failed), "videos in", out)
if failed:
    print("failed (run the script again to retry):", ", ".join(failed))
