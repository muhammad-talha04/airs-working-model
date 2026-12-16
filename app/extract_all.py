"""Batch pose extraction for the AIRS videos: python extract_all.py <video_dir> <out_dir>"""
import sys, time
from pathlib import Path
import numpy as np
from airs_app.pose import extract

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(exist_ok=True)
done_flag = src.parent / "dl.done"
seen = set()
while True:
    todo = sorted(p for p in src.glob("*.mp4") if p.name not in seen and not (out / (p.stem + ".npz")).exists())
    if not todo:
        if done_flag.exists() and not any(p for p in src.glob("*.mp4") if not (out / (p.stem + ".npz")).exists()):
            break
        time.sleep(10); continue
    for p in todo:
        if time.time() - p.stat().st_mtime < 5:   # still downloading
            continue
        t = time.time()
        try:
            d = extract(p)
            np.savez_compressed(out / (p.stem + ".npz"), **d)
            print(p.name, d["kp"].shape[0], f"{time.time()-t:.1f}s", flush=True)
        except Exception as e:
            print("FAIL", p.name, e, flush=True)
        seen.add(p.name)
print("ALL DONE", flush=True)
