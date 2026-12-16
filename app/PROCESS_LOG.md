# Process log: a working AIRS exercise checker

Author: Muhammad Talha (BS Data Science, GCU Faisalabad)
Builds on: AIRS, Baranyi et al. (arXiv 2507.08624; J. Ambient Intell. Humaniz. Comput. 2026), its public videos and prompts, and my earlier `airs-geom` study.

## 1. Goal

AIRS finds where a patient differs from the therapist and asks a vision-language model what is wrong. My earlier work showed, on lab data (UI-PRMD), that joint angles hold up when the camera or body changes, while raw coordinates don't. This project tests that on the AIRS videos themselves and turns it into something you can run: pick or upload a video, get a verdict, the most different moment, an explanation, and the filled prompt.

## 2. Data

- **What's in the folder:** the AIRS folder has 321 video files. I left out 26 that are re-cut copies of other files ("_cut", "_cut_new"), which leaves **295 videos for 41 exercises** (25 GKR, 16 TKR).
- **What the file names mean:** their paper says each exercise has the therapist's correct performance plus 3 to 10 videos of specific acted errors. In the files, `GKR_01` is the correct execution and `GKR_01_a`, `_b`, ... are the errors.
- **Unknown labels:** the meaning of each error letter isn't published, so the model names errors by their letter.
- **Extra takes:** some names carry numbers. `GKR_13_a1` and `_a2`, `GKR_15_d1` to `_d3`, and `GKR_24_b1` and `_b2` are separate recordings of the same error. `GKR_09_1` and `_2` (also for GKR_10 and GKR_23) turned out, when I looked at the frames, to be **different camera views or parts of the exercise**, not repeated takes.

## 3. Pipeline

1. **Pose.** YOLO11n-pose (17 COCO keypoints) runs on each video at 10 frames per second and 480 px width. The largest person is kept. All 295 videos processed with no failures. Mean keypoint confidence was 0.845 (0.74 to 0.94 per exercise), and each video took 3 to 16 s on 2 CPU cores.
2. **Cleaning.** Points below 0.3 confidence are dropped and filled in over time, then lightly smoothed.
3. **Features (21 per frame).**
   - 8 joint angles: knees, hips, elbows and shoulders on both sides.
   - Trunk tilt.
   - Wrist, knee and ankle positions relative to the hips, in percent of torso length, along the body's forward and up directions.

   A person sitting closer to the camera, further left, or filmed from the other side gives the same numbers (`test_app.py` checks this).
4. **Matching.** The clip is time-aligned (DTW) with each known video of the exercise, then labelled with the closest one: "correct" or "error a, b, ...".
5. **Explanation.** Along the alignment with the correct video, the code finds the moment of largest difference and the features that differ most compared with normal variation. It writes them as sentences, for example "The left elbow is 37° straighter than in the correct execution (around 18% of the exercise)."
6. **Prompt.** The improved AIRS prompt from `airs-geom` is filled with the measurement table at that moment, the main differences, the closest known execution, and the list of known errors.

## 4. How it was tested, and what went wrong on the way

- **Same-recording test (and why it is not the headline).** Each video is cut in half. The first halves form the library and the second halves are the queries, then the other way round. On the first two exercises every method scored 100%, including the baseline. The two halves of one recording are too alike, so this mostly measures "same recording". I kept it as a sanity check.
- **Home-camera test (the main test).** Same as above, but each query half is re-filmed by a simulated phone: 0.7 to 1.3 times the size, tilted −8° to +8°, and from the other side half of the time (fixed random seed). This is the situation AIRS is designed for: a patient filming at home with a smartphone.
- **Separate-takes test.** A whole recording of an error is the query, and the library is every other video of that exercise. Its own twin take is a different recording. There are 7 such queries.
- **Repetitions didn't work.** I first tried to split videos into repetitions. Many exercises are holds (GKR_01 is a seated knee press where the joints barely move), so there is nothing to split. I switched to halves.
- **The `_1/_2` videos.** My first take-test counted them as twin correct takes and scored 0 of 6. The frames showed they are different views (front vs side), so they were taken out of that test. They still count as "correct" for classification.
- **Mirror bug.** Trunk tilt changed sign when the person was filmed from the other side. It is now measured toward the feet, and the test checks it.
- **App design flaw.** The first version left the chosen video out of the library, so its error letter could never be matched. The app now uses the same halves setup as the evaluation.
- **Learned feature weights.** I tried learning a weight per feature, from how well it separates videos compared with how noisy it is, with leave-one-exercise-out training. It did not help (76.8% vs 77.8% with equal weights on the home-camera test), so the app uses equal weights. I'm reporting this as a negative result.

## 5. Results

Accuracy means: the closest known execution has the right label (correct, or the right error letter). Chance is 1 divided by the number of labels in that exercise, averaged.

| Test | Queries | AIRS-style raw keypoints | Geometry features (this work) | Chance |
|---|---|---|---|---|
| Same recording | 590 | 76.1% | 78.5% | 14.2% |
| **Phone at home (simulated)** | 590 | **30.0%** | **77.8%** | 14.2% |
| Separate takes of the same error | 7 | 57.1% (4/7) | 85.7% (6/7) | 11.5% |

**Phone at home, in more detail:**
- **Accuracy:** +47.8 points, 2.6 times the baseline.
- **Detecting any error (sensitivity):** 94.2% vs 86.1%.
- **Recognising correct clips (specificity):** 80.7% vs 31.8%. The baseline calls most correct clips wrong once the camera changes. That is the false-alarm problem a home system can't afford.
- **By exercise group:** GKR 73.9% vs 27.6%; TKR 85.9% vs 34.9%.
- **Per exercise:** the geometry model is better on **41 of 41** exercises. It reaches 90% or more on **28 of 41**; the baseline reaches 90% on none.

**Where it is weak.** Accuracy is below 60% on GKR_14, 15, 16, 17, 18, 23, 24 and TKR_16, 20, 21. My guess, which I haven't checked yet: in these exercises the error happens mostly toward or away from the camera, or is very small, and a single 2D view can't see it.

**For context only.** In the AIRS paper, GPT-4 Vision's free-text corrections matched the therapist's meaning on 9 of 15 error videos (60%) in their best prompt setting. That is a different task (writing a correction, not naming the execution), so the numbers aren't directly comparable. The two parts fit together, though: this model can tell the VLM which known error is closest and what the measurements are before the VLM writes anything.

## 6. Limits

- **The camera changes are simulated.** A real second phone also changes lighting, background and pose-estimation noise. The home-camera test is a controlled stress test, not a field trial.
- **One performer.** The same therapist acts all the videos, so this does not test real patients with different bodies and movement styles.
- **Error meanings are unknown.** With the therapist's descriptions for each letter, the app could print "knee falls inward" instead of "error c".
- **Few separate takes.** The separate-takes test has 7 queries, which is too few for a firm number.
- **2D only.** Their pipeline uses 3D SMPL (MeTRAbs, HybrIK-X). The same features in 3D would also cover errors toward the camera.

## 7. Next steps

1. Get the error descriptions per letter and add them to the app and the prompt.
2. Run the filled prompt through a VLM on the 15 videos from their paper and compare with their 9/15.
3. Replace YOLO 2D with their 3D skeletons, then rerun the weak exercises.
4. Record a few real home videos (different phone, room, person) to replace the simulated camera test.

## 8. Outside-data tests (December 2026)

The same pipeline, with no re-tuning, was run on data it had never seen. Full numbers are in `../outside-tests/results/`.

- **REHAB24-6** (labelled correct and incorrect repetitions, two cameras): with the patient's own correct repetition as reference, correct vs incorrect AUC is 0.915 (raw keypoints 0.926). With other people as reference it drops to 0.638. With the camera turned 90°, error detection falls to chance for both methods. Exercise recognition from the side camera: 64.3% vs 36.7% for raw keypoints.
- **Phone physiotherapy videos** (114 clips, 13 exercises, 8 people): exercise recognised in 78.9% of clips across people (chance 7.7%), mean pose confidence 0.845.
- **A bug the outside tests found:** upright phone videos carry a rotation flag, and the first run read them sideways. Recognition was 21.9% and confidence 0.48. `pose.py` now reads the flag and `test_app.py` checks it.
- **Yoga-107 photos** (1,070): person found in 98.9%, mean confidence 0.732. Inversions are the weakest.
- **Out-of-domain check, now in the app:** 95% of real AIRS clips are within a distance of 3.15 of their nearest reference. Only 3% of home-workout and 6% of physio windows fall inside that, so uploaded clips beyond it get a warning instead of a silent verdict.
