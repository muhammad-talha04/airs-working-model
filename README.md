# AIRS working model

A working model that extends the AIRS home-rehabilitation study (Baranyi et al., arXiv 2507.08624). It finds exercise errors in video by comparing a patient's clip with the therapist's correct recording and the acted error recordings.

**Try it:** https://airs-working-model.vercel.app

- *Check your own video:* pick any of the 41 AIRS exercises, upload yourself doing it, and see in red the body parts that move differently from the therapist's correct repetition.
- *Online videos:* REHAB24-6 clips (other people, labelled correct or incorrect) compared with the matching AIRS exercise in the same way.

**Results and evaluation:** https://airs-working-model.vercel.app/results/

## What is in this repository

| Folder | What it is |
|---|---|
| `app/` | The working model: YOLO11n-pose, 21 body-relative features, DTW matching and a Streamlit app. Includes the pose files for all 295 public AIRS videos, so the evaluation runs without downloading video. |
| `geometry-study/` | The earlier study on the UI-PRMD dataset: an improved vision-language-model prompt and a joint-angle error checker compared with the RMSE baseline. |
| `site/`, `showcase-src/` | The showcase page and `build_airs.py`, which cuts one correct repetition per AIRS exercise and builds the online-video pairs. Pose runs in the browser; `app/api.py` (on Render) does the alignment. |
| `outside-tests/` | Tests of the same pipeline, unchanged, on outside data: REHAB24-6 (labelled correct and incorrect repetitions, two cameras), phone videos of physiotherapy exercises, home workout sessions (QEVD), and 1,070 yoga photos. Scripts and result files. |

## Quick start

Python 3.10 or newer, on a normal laptop CPU.

```
cd app
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
python test_app.py                # checks the pipeline
python evaluate.py                # reproduces the AIRS results
python download_videos.py         # optional: the public AIRS videos, about 1 GB
python -m streamlit run streamlit_app.py
```

## Main results

On the AIRS videos the body-geometry features keep their accuracy when the camera changes (78% vs 30% for raw keypoints). On outside data the same pipeline, with no re-tuning, separates correct from incorrect repetitions of new people and recognises exercises across cameras. The numbers, charts and limits are on the project page and in `outside-tests/results/`.

The outside datasets are not included here. The scripts download them from their original sources: REHAB24-6 (Zenodo 13305826, CC BY-NC 4.0), physiotherapy phone videos (Hugging Face EdgeVLM-Labs/physio-exercise-videos), QEVD-FIT-COACH benchmark (Qualcomm research licence), Yoga-107 (Hugging Face rotemvahava/yoga-poses-107).

## Author

Muhammad Talha, BS Data Science, Government College University Faisalabad.
