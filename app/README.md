# AIRS exercise checker

A working model built on the public AIRS material (Baranyi et al.). It watches an exercise video, finds the skeleton, turns it into joint angles and body-relative positions, aligns it in time with the therapist's correct video, and says whether the execution is correct or matches one of the acted errors for that exercise. It also shows the moment that differs most, explains the difference in plain sentences, and fills the improved VLM prompt with the measurements.

![app](docs/app_screenshot.png)

## Results in one line

When the patient is filmed by a different phone (other distance, slight tilt, sometimes the other side), the model still names the right execution 77.8% of the time across 41 exercises and 295 videos. A raw-keypoint matcher in the AIRS style gets 30.0%, and chance is 14.2%. Details and all the caveats are in `PROCESS_LOG.md`.

![results](results/fig_results.png)

## Run it on your laptop (Windows)

1. Install Python 3.10, 3.11 or 3.12 from python.org. During setup, tick "Add python.exe to PATH".
2. Unzip this folder, open it, click the address bar, type `cmd` and press Enter.
3. Create and activate a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install the packages (the first time takes a few minutes, PyTorch is about 1 GB):
   ```
   pip install -r requirements.txt
   ```
5. Start the app. It opens in your browser at http://localhost:8501:
   ```
   python -m streamlit run streamlit_app.py
   ```

Optional extras:
- **Real video frames instead of skeletons on a blank background.** Install ffmpeg (`winget install Gyan.FFmpeg`, then open a new terminal), and download the videos: `python download_videos.py` (all 295, about 1 GB) or `python download_videos.py GKR_01 TKR_14` (only those exercises).
- **Checking your own videos** (the "Upload my own" option) needs both ffmpeg and the `ultralytics` package. Film the exercise the way the reference video is filmed, and pick the matching exercise in the sidebar.

On macOS or Linux, use `source .venv/bin/activate` in step 3 and install ffmpeg with `brew install ffmpeg` or your package manager.

## How to use it

- **Exercise:** pick one of the 41 exercises (GKR_xx and TKR_xx, as in the AIRS folder).
- **Clip to check:** the second half of the chosen video plays the patient. The library holds the first half of the therapist's correct video and of every acted error video. The "Ground truth" box shows what the file name says, so you can see when the model is right.
- **Simulate a phone at home:** films the patient clip from another distance, with a slight tilt, and sometimes from the other side. This is the test the model was built for.
- **Prompt for a vision-language model:** the improved AIRS prompt, filled with this clip's measurements. Download it and give it to GPT-4V, Claude or another model together with the two frames.

## What is in the folder

| Path | What it is |
|---|---|
| `streamlit_app.py` | The web app |
| `airs_app/pose.py` | Video to skeleton with YOLO11-pose (10 frames per second) |
| `airs_app/features.py` | Joint angles and body-relative positions, cleaning, simulated home camera |
| `airs_app/model.py` | DTW alignment, nearest-execution matcher, evaluation, plain-language explanations |
| `airs_app/report.py` | One analysis for the app, and the filled prompt |
| `evaluate.py` | Reproduces every number in `PROCESS_LOG.md` from `data/poses` (about 5 seconds) |
| `extract_all.py` | Rebuilds `data/poses` from the videos (about 45 minutes on 2 CPU cores) |
| `test_app.py` | Self-checks: `python test_app.py` |
| `data/poses/` | Skeletons for all 295 videos, already extracted |
| `models/` | YOLO11n-pose weights and the matcher settings |
| `results/` | Metrics, per-exercise accuracy, figure |

## Credits and licences

The videos and prompts are the public supplementary material of AIRS (Baranyi, Csibi, Fenech, Fóthi, Gaál, Skaf, Lőrincz). YOLO11 and the `ultralytics` package are AGPL-3.0. This code was written by Muhammad Talha as an extension of their study.
