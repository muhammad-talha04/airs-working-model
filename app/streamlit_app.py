"""AIRS exercise checker: compare a patient clip with the therapist's correct execution.

Run:  streamlit run streamlit_app.py
"""
import hashlib, json, shutil, subprocess, tempfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import altair as alt
import cv2
import streamlit as st
from airs_app import model as M
from airs_app.features import from_pose, NAMES, home_camera, slice_pose
from airs_app.report import load_model, analyse, prompt

ROOT = Path(__file__).resolve().parent
POSES = ROOT / "data" / "poses"
VIDEOS = ROOT / "data" / "videos"
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]

st.set_page_config(page_title="AIRS exercise checker", page_icon=":material/accessibility_new:", layout="wide")


@st.cache_resource
def model():
    return load_model()


@st.cache_data(max_entries=1)
def library():
    """{exercise: {variant: pose dict}} from the cached poses."""
    lib = {}
    for f in sorted(POSES.glob("*.npz")):
        ex, var = M.parse(f.stem)
        lib.setdefault(ex, {})[var] = dict(np.load(f))
    return lib


@st.cache_data(max_entries=1)
def library_features():
    return {ex: {v: from_pose(d) for v, d in vs.items()} for ex, vs in library().items()}


def half(d, which):
    h = len(d["kp"]) // 2
    return slice_pose(d, 0, h) if which == 0 else slice_pose(d, h, len(d["kp"]))


@st.cache_data(max_entries=20, show_spinner="Finding the skeleton in your video...")
def pose_of_upload(data: bytes):
    from airs_app.pose import extract
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(data); tmp.flush()
        return extract(tmp.name)


def stem(ex, var):
    if var == "correct":
        return ex
    return f"{ex}_{var[len('correct'):]}" if var.startswith("correct") else f"{ex}_{var}"


def frame_image(video, pose, i, offset=0):
    """Frame i of `pose` (10 fps timeline, video time = i + offset) with the skeleton drawn;
    blank canvas if the video is missing."""
    W, H = (int(v) for v in pose["size"])
    img = None
    if video is not None and Path(video).exists() and shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{(i + offset) / pose['fps']:.2f}", "-i", str(video),
                              "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        if len(out) == W * H * 3:
            img = np.frombuffer(out, np.uint8).reshape(H, W, 3).copy()
    if img is None:
        img = np.full((H, W, 3), 245, np.uint8)
    kp, cf = pose["kp"][min(i, len(pose["kp"]) - 1)], pose["conf"][min(i, len(pose["kp"]) - 1)]
    for a, b in EDGES:
        if cf[a] > 0.3 and cf[b] > 0.3:
            cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), (40, 110, 220), 3, cv2.LINE_AA)
    for j in range(5, 17):
        if cf[j] > 0.3:
            cv2.circle(img, tuple(int(v) for v in kp[j]), 4, (230, 120, 30), -1, cv2.LINE_AA)
    return img


VIDEO_IDS = json.loads((Path(__file__).parent / "data" / "video_ids.json").read_text())


def video_path(ex, var):
    """Local copy of an AIRS video; fetches just this one file from the public release if it is missing."""
    p = VIDEOS / f"{stem(ex, var)}.mp4"
    if not p.exists() and p.name in VIDEO_IDS:
        try:
            VIDEOS.mkdir(parents=True, exist_ok=True)
            url = f"https://drive.usercontent.google.com/download?id={VIDEO_IDS[p.name]}&export=download&confirm=t"
            part = p.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=30) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            part.replace(p)
        except Exception:
            return None
    return p if p.exists() else None


# ------------------------------------------------------------------ sidebar
lib = library()
mdl = model()
with st.sidebar:
    st.header("Exercise check")
    ex = st.selectbox("Exercise", sorted(lib), format_func=lambda e: f"{e} ({len(lib[e])} videos)")
    source = st.segmented_control("Patient video", ["From the dataset", "Upload my own"], default="From the dataset")
    upload = None
    if source == "Upload my own":
        upload = st.file_uploader("Video of the patient doing this exercise", type=["mp4", "mov", "avi"])
        query_var = None
    else:
        options = [v for v in lib[ex]]
        query_var = st.selectbox("Clip to check", options,
                                 index=min(1, len(options) - 1),
                                 format_func=lambda v: f"{stem(ex, v)}  ({'correct' if M.label(v) == 'correct' else 'error ' + M.label(v)})")
        home = st.toggle("Simulate a phone at home", help="Films the patient clip from another distance, "
                         "with a slight tilt, and sometimes from the other side.")
        seed = st.number_input("Camera seed", 0, 999, 7, disabled=not home)
        st.caption("The second half of the chosen video plays the patient. The library holds the first half "
                   "of the therapist's correct video and of every acted error video of this exercise.")

st.title("AIRS exercise checker")
st.caption("Pose from the video, joint angles instead of pixels, time alignment, then a verdict and an explanation.")

# ------------------------------------------------------------------ analysis
if source == "Upload my own":
    if upload is None:
        st.info("Upload a video in the sidebar to start.", icon=":material/upload:")
        st.stop()
    try:
        qpose = pose_of_upload(upload.getvalue())
    except ImportError:
        st.error("Checking your own videos needs `onnxruntime` (pip install onnxruntime).")
        st.stop()
    qF, qvideo, qname, offset = from_pose(qpose), None, upload.name, 0
    gallery_poses = lib[ex]
    if np.isnan(qpose["kp"]).all():
        st.error("No person was found in this video.")
        st.stop()
    dist = M.nearest_known(qF, library_features())
    if dist > M.OOD_THR:
        st.warning(f"This clip does not look like any of the known AIRS exercises (distance {dist:.2f}; "
                   f"95% of real AIRS clips are below {M.OOD_THR:.2f}). The verdict below may not mean much.",
                   icon=":material/help:")
    tmp = Path(tempfile.gettempdir()) / f"airs_{hashlib.md5(upload.getvalue()).hexdigest()}.mp4"
    tmp.write_bytes(upload.getvalue()); qvideo = tmp
else:
    qpose = half(lib[ex][query_var], 1)
    offset = len(lib[ex][query_var]["kp"]) // 2
    qvideo, qname = video_path(ex, query_var), stem(ex, query_var) + " (2nd half)"
    if home:
        qpose, cam = home_camera(qpose, np.random.default_rng(int(seed)))
        qvideo = None
        st.toast(f"Phone at {cam['scale']:.2f}x size, tilted {cam['tilt']:+.0f}°"
                 + (", other side" if cam["other_side"] else ""), icon=":material/smartphone:")
    qF = from_pose(qpose)
    gallery_poses = {v: half(d, 0) for v, d in lib[ex].items()}

gallery = {v: from_pose(d) for v, d in gallery_poses.items()}
with st.spinner("Comparing with the known videos..."):
    res = analyse(ex, qF, gallery, mdl)
ref_pose, ref_F = gallery_poses[res["ref"]], gallery[res["ref"]]
truth = M.label(query_var) if source != "Upload my own" else None

# verdict row
with st.container(horizontal=True):
    if res["verdict"] == "correct":
        st.metric("Verdict", "Looks correct", border=True)
    else:
        st.metric("Verdict", f"Error {res['verdict']}", border=True)
    st.metric("Closest known video", stem(ex, res["nearest"]), border=True)
    st.metric("Confidence margin", f"{res['margin']:.0%}", border=True,
              help="How much closer the best match is than the best match of a different label.")
    if truth is not None:
        st.metric("Ground truth (file name)", "correct" if truth == "correct" else f"error {truth}",
                  delta="match" if truth == res["verdict"] else "mismatch",
                  delta_color="normal" if truth == res["verdict"] else "inverse", border=True)

left, right = st.columns([3, 2])
with left:
    st.subheader("Most different moment")
    e = res["explanation"]
    c1, c2 = st.columns(2)
    c1.image(frame_image(video_path(ex, res["ref"]), ref_pose, e["ref_frame"]),
             caption=f"Therapist ({stem(ex, res['ref'])}), {e['ref_frame'] / 10:.1f} s")
    c2.image(frame_image(qvideo, qpose, e["clip_frame"], offset), caption=f"Patient ({qname}), {(e['clip_frame'] + offset) / 10:.1f} s")

with right:
    st.subheader("What differs")
    for s in res["sentences"]:
        st.markdown(f"- {s}")
    st.subheader("Distance to each known video")
    dd = pd.DataFrame({"video": [stem(ex, v) for v in res["distances"]],
                       "distance": list(res["distances"].values()),
                       "kind": ["correct" if M.label(v) == "correct" else "error" for v in res["distances"]]})
    st.altair_chart(alt.Chart(dd).mark_bar().encode(
        x=alt.X("distance:Q", title="distance (lower = more similar)"),
        y=alt.Y("video:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["correct", "error"], range=["#2f6db5", "#c0612b"]),
                        legend=None)), height=max(180, 34 * len(dd)))

st.subheader("Over the whole exercise")
feat = st.pills("Feature", [i["feature"] for i in e["top"]], default=e["top"][0]["feature"])
if feat:
    k = NAMES.index(feat)
    pi, pj = e["path"]
    t = np.linspace(0, 100, len(pi))
    df = pd.DataFrame({"% of exercise": np.r_[t, t], "value": np.r_[ref_F[pi, k], qF[pj, k]],
                       "who": ["therapist"] * len(t) + ["patient"] * len(t)})
    st.altair_chart(alt.Chart(df).mark_line().encode(
        x="% of exercise:Q", y=alt.Y("value:Q", title=feat, scale=alt.Scale(zero=False)),
        color=alt.Color("who:N", scale=alt.Scale(domain=["therapist", "patient"], range=["#2f6db5", "#c0612b"]))),
        height=260)

with st.expander("Prompt for a vision-language model (filled automatically)", icon=":material/description:"):
    errors = sorted({M.label(v) for v in lib[ex] if M.label(v) != "correct"})
    text = prompt(res, ref_F, qF, errors)
    st.code(text, language="markdown")
    st.download_button("Download prompt", text, file_name=f"prompt_{qname}.md", icon=":material/download:")
