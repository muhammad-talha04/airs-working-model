"""Pose-extract outside videos with the app's own YOLO11n-pose settings (480 px), at a chosen fps."""
import sys, glob, os, time, numpy as np
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app import pose
src, dst, fps = sys.argv[1], sys.argv[2], int(sys.argv[3])
wait = len(sys.argv) > 4            # keep polling for new files (download still running)
os.makedirs(dst, exist_ok=True)
m = pose._model()
def run(path):
    kps, confs = [], []
    buf = []
    def go(b):
        for r in m(b, verbose=False, imgsz=pose.WIDTH):
            if r.keypoints is None or len(r.boxes) == 0:
                kps.append(np.full((17, 2), np.nan)); confs.append(np.zeros(17)); continue
            i = int((r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy().argmax())
            kps.append(r.keypoints.xy[i].cpu().numpy()); confs.append(r.keypoints.conf[i].cpu().numpy())
    size = None
    for f in pose.frames(path, fps=fps):
        size = (f.shape[1], f.shape[0]); buf.append(f)
        if len(buf) == 16: go(buf); buf = []
    if buf: go(buf)
    return dict(kp=np.array(kps, np.float32), conf=np.array(confs, np.float32), size=np.array(size), fps=fps)
done = set()
while True:
    files = sorted(glob.glob(src, recursive=True))
    todo = [f for f in files if f not in done]
    for f in todo:
        out = os.path.join(dst, os.path.basename(f).rsplit('.', 1)[0] + '.npz')
        done.add(f)
        if os.path.exists(out): continue
        if time.time() - os.path.getmtime(f) < 20: done.discard(f); continue   # still downloading
        t = time.time()
        try: d = run(f)
        except Exception as e: print('FAIL', f, e, flush=True); continue
        np.savez_compressed(out, **d)
        print(f'{os.path.basename(f)} {len(d["kp"])} frames {time.time()-t:.0f}s conf {np.nanmean(d["conf"]):.3f}', flush=True)
    if not wait or (os.path.exists(sys.argv[4]) and not [f for f in glob.glob(src, recursive=True) if f not in done]): break
    time.sleep(15)
print('ALLDONE', flush=True)
