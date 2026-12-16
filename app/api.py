"""Small HTTP API behind the showcase page. Two checks on uploaded videos:
  POST /api/compare  reference + attempt -> is the attempt like the correct reference, and what differs
  POST /api/match    one clip           -> nearest AIRS exercises, and whether it looks like any of them
Pose runs through the ONNX copy of YOLO11n-pose, so the service fits in 512 MB."""
import json, os, tempfile
from pathlib import Path
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from airs_app import model as M, pose
from airs_app.features import clean, features

ROOT = Path(__file__).parent
OWN = json.loads((ROOT / "models" / "own_reference.json").read_text())
NOISE = np.array(OWN["noise"]); W_OWN = 1 / NOISE
MAX_BYTES, MAX_SECONDS = 80 * 1024 * 1024, 60

app = FastAPI(title="AIRS exercise checker API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_lib = None
def airs_library():
    global _lib
    if _lib is None:
        _lib = M.load(ROOT / "data" / "poses")
    return _lib


def _pose(upload: UploadFile):
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{upload.filename}: the file is larger than 80 MB. Trim it to the exercise and try again.")
    with tempfile.NamedTemporaryFile(suffix=Path(upload.filename or "v.mp4").suffix or ".mp4", delete=False) as f:
        f.write(data); path = f.name
    try:
        d = pose.extract(path)
    except Exception:
        raise HTTPException(422, f"{upload.filename}: this file could not be read as a video.")
    finally:
        os.unlink(path)
    if len(d["kp"]) > MAX_SECONDS * pose.FPS:
        raise HTTPException(422, f"{upload.filename}: the video is longer than {MAX_SECONDS} seconds. Trim it to the exercise.")
    if (d["conf"].mean(1) > 0.3).mean() < 0.5:
        raise HTTPException(422, f"{upload.filename}: no person was found in most of the video. Film the whole body with good light.")
    return d


def _skeleton(d, step):
    kp = np.where(d["conf"][::step, :, None] > 0.3, d["kp"][::step].astype(float), np.nan)
    return dict(kp=[[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in fr] for fr in kp],
                size=[int(s) for s in d["size"]], fps=pose.FPS / step)


@app.get("/api/health")
@app.get("/_stcore/health")          # the hosting health check path
def health():
    return {"ok": True}


@app.post("/api/compare")
def compare(reference: UploadFile = File(...), attempt: UploadFile = File(...), exercise: str = Form("")):
    dr, da = _pose(reference), _pose(attempt)
    R = features(clean(dr["kp"], dr["conf"]))[::2]          # 10 fps -> 5 fps, as calibrated
    A = features(clean(da["kp"], da["conf"]))[::2]
    thr = OWN["per_exercise_threshold"].get(exercise, OWN["generic_threshold"])
    e = M.explain(R, A, W_OWN, NOISE, k=3)
    pi, pj = e["path"]
    cost = np.sqrt((((A[pj] - R[pi]) * W_OWN) ** 2).sum(1))
    per, cnt = np.zeros(len(A)), np.zeros(len(A)); np.add.at(per, pj, cost); np.add.at(cnt, pj, 1)
    ref_for = np.zeros(len(A), int); ref_for[pj] = pi
    return dict(score=round(e["score"], 3), threshold=round(thr, 3), calibrated=exercise in OWN["per_exercise_threshold"],
                verdict="incorrect" if e["score"] >= thr else "correct",
                sentences=[M.describe(it) for it in e["top"]], parts=[it["region"] for it in e["top"]],
                features=[it["feature"] for it in e["top"]],
                diff=[round(float(v), 3) for v in per / np.maximum(cnt, 1)], ref_frame_for=ref_for.tolist(), worst=e["clip_frame"],
                attempt=_skeleton(da, 2), reference=_skeleton(dr, 2))


@app.post("/api/match")
def match(clip: UploadFile = File(...)):
    d = _pose(clip)
    Q = features(clean(d["kp"], d["conf"]))
    lib = airs_library()
    gal = [(ex, var, G[::2][: len(G[::2]) // 2]) for ex, vs in lib.items() for var, G in vs.items()]
    w = 1 / (np.concatenate([g for _, _, g in gal]).std(0) + 1e-6)
    Q5 = Q[::2][:50]
    best = {}
    for ex, var, g in gal:
        dist = M.distance(Q5, g, w)
        if ex not in best or dist < best[ex][0]:
            best[ex] = (dist, var)
    top = sorted((v[0], ex, v[1]) for ex, v in best.items())[:3]
    return dict(matches=[dict(airs=ex, variant=var, distance=round(dist, 3)) for dist, ex, var in top],
                accepted=bool(top[0][0] <= M.OOD_THR), threshold=M.OOD_THR, query=_skeleton(d, 2))
