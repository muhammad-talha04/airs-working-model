"""Video -> 2D skeleton (COCO 17 keypoints) with YOLO11-pose.

Frames are decoded by ffmpeg at a fixed rate and width, so a 1080p clip costs the same
as a 480p one. When several people are visible, the largest box is kept.
"""
import subprocess, json
from pathlib import Path
import numpy as np

FPS = 10          # analysis rate; the exercises are slow, 10 fps keeps every phase
WIDTH = 480
_MODEL = None


def _model(weights=None):
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        w = weights or Path(__file__).resolve().parent.parent / "models" / "yolo11n-pose.pt"
        _MODEL = YOLO(str(w))
    return _MODEL


def _probe(path):
    """Display size of the video. Phone clips are often stored landscape with a 90 degree
    rotation flag; ffmpeg turns them upright while decoding, so width and height swap."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
                          "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    rot = s.get("tags", {}).get("rotate")
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = sd["rotation"]
    w, h = s["width"], s["height"]
    if rot is not None and abs(int(float(rot))) % 180 == 90:
        w, h = h, w
    return w, h


def frames(path, fps=FPS, width=WIDTH):
    """Yield BGR uint8 frames at `fps`, resized to `width` (height keeps aspect, even)."""
    w, h = _probe(path)
    H = int(round(h * width / w / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={width}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, width, 3)
    p.wait()


def extract(path, batch=16, weights=None):
    """Returns dict(kp=(T,17,2) pixels, conf=(T,17), size=(W,H), fps). Missing person -> NaN."""
    m = _model(weights)
    kps, confs, buf, size = [], [], [], None

    def run(b):
        for r in m(b, verbose=False, imgsz=WIDTH):
            if r.keypoints is None or len(r.boxes) == 0:
                kps.append(np.full((17, 2), np.nan)); confs.append(np.zeros(17)); continue
            area = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()
            i = int(area.argmax())
            kps.append(r.keypoints.xy[i].cpu().numpy())
            confs.append(r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(17))

    for f in frames(path):
        size = (f.shape[1], f.shape[0])
        buf.append(f)
        if len(buf) == batch:
            run(buf); buf = []
    if buf:
        run(buf)
    return dict(kp=np.array(kps, np.float32), conf=np.array(confs, np.float32),
                size=np.array(size), fps=FPS)


if __name__ == "__main__":
    import sys, time
    t = time.time(); d = extract(sys.argv[1])
    print(d["kp"].shape, f"{time.time() - t:.1f}s", "mean conf", float(np.nanmean(d["conf"])))
