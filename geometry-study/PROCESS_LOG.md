# Process log: adding a geometry layer to AIRS

Author: Muhammad Talha (BS Data Science, GCU Faisalabad)
Builds on: Baranyi et al., "AIRS", J. Ambient Intell. Humaniz. Comput. 17:141-152 (2026), and its public supplementary material.
Data used: the AIRS supplementary folder (prompts, blurred most-different-frame images, the example SMPL skeleton pair), and UI-PRMD (10 exercises, 10 subjects, 10 correct and 10 incorrect repetitions each, Vicon 39 markers).

## 1. Why this project

AIRS finds the moment where a patient differs most from the therapist (FastDTW, then the frame with the highest RMSE) and asks a vision-language model what is wrong. Reading their prompts and example data, I found four things that limit it:

1. The model gets raw camera coordinates in millimetres and is told to "calculate all relevant joint angles" itself.
2. RMSE on raw positions mixes real posture errors with harmless differences. In their own example the patient stands 93 mm closer to the camera, and the therapist and patient have different body sizes.
3. The prompts contain contradictions ("always at least one error" next to 'return "No Error"') and use free-text error strings that can't be scored.
4. Nothing in the pipeline decides which leg is stepping and which is supporting, though the prompt asks the model to use those words.

The plan was to extend AIRS, not replace it: keep their DTW + most-different-frame idea and their VLM step, and put a small, testable geometry layer between them.

## 2. What I built

| File | What it does |
|---|---|
| `airs_geom/features.py` | 14 body-relative features per frame (knee, hip, ankle angles for both legs, trunk tilt forward and sideways, knee-inward offset, arm elevation, centre-of-mass position relative to the feet). Works on UI-PRMD Vicon and on SMPL 24-joint skeletons. |
| `airs_geom/align.py` | Exact DTW in numba, the AIRS-style RMSE score, and a feature score that also reports which feature deviates most. |
| `experiments.py` | Six experiments, E1 to E6, below. Writes `results/results.json`. |
| `demo_smpl.py` | Turns the AIRS example skeleton pair into the measurement table used by the new prompt, and decides the stepping leg. |
| `IMPROVED_PROMPT.md`, `PROMPT_CHANGES.md` | The new prompt and the reasons for each change. |
| `test_geom.py` | Checks angle maths, invariance and DTW. All pass. |

Some details had to be worked out from the data:
- UI-PRMD Kinect positions are stored relative to the parent joint, so joint angles can't be read off them directly. I used the Vicon data, which is absolute.
- The Vicon files have no marker names. I identified the markers from their standing heights and from which pairs of markers keep a fixed distance (rigid links), for example knee markers at about 52 cm and ankle markers at about 9 cm.

## 3. Results

All numbers come from `results/results.json`. Runtime for the whole set of experiments is 75 s on 2 CPU cores. 1,980 repetitions were scored.

### E1. Same-subject reference (UI-PRMD's usual setup)
| | Mean AUC over 10 exercises |
|---|---|
| AIRS baseline (DTW + RMSE) | 0.906 |
| Geometry layer | 0.895 |

The baseline is 0.011 AUC better (1.2%). When the reference is the same person in the same spot, raw positions already work well. I report this because it sets the limits of the claim.

### E2. Therapist reference (a different person, as in AIRS)
| | Mean AUC |
|---|---|
| AIRS baseline | 0.600 |
| Geometry layer | 0.614 (+0.014, +2.2%) |

Both scores fall sharply once the reference is a different body. This is the setting AIRS actually runs in, and it suggests a single therapist recording is a weak reference on its own. Section 5 has the follow-up.

### E3. Same movement, person turned 15° and 10% smaller
| | AUC before | AUC after | Change |
|---|---|---|---|
| AIRS baseline | 0.906 | 0.818 | −0.088 (−9.7%) |
| Geometry layer | 0.895 | 0.895 | 0.000 (0%) |

After the change, the geometry layer is 0.077 AUC ahead (+9.4%). The features are exactly invariant: the test file checks that they stay the same after a 40° turn, a 20% size change and a shift. In AIRS, therapist and patient differ in all three.

### E4. Subtle synthetic errors (injected into correct repetitions)
Knee pushed inward (a valgus-like error, "knee tilts inwards"):

| Shift | RMSE AUC | Geometry AUC | Gain |
|---|---|---|---|
| 10 mm | 0.505 | 0.504 | ≈0 |
| 20 mm | 0.519 | 0.521 | +0.002 |
| 30 mm | 0.541 | 0.568 | +0.027 (+4.9%) |
| 40 mm | 0.570 | 0.646 | +0.075 (+13.2%) |

Trunk leaning forward: here the baseline is better (5°: 0.720 RMSE vs 0.687 geometry). A forward lean moves many upper-body markers at once, and whole-body RMSE adds all of that up. A sensible design keeps both scores. Neither approach separates errors of 1 to 2 degrees or 10 to 20 mm from normal variation.

### E5. Naming the error (what the VLM needs)
For each injected error I checked whether the feature that deviated most was the right one (trunk tilt for a lean, knee-inward for the knee shift). Chance is 1 in 14 (7%).

| Error | Small | → | → | Large |
|---|---|---|---|---|
| Knee inward 10/20/30/40 mm | 68% | 78% | 83% | 88% |
| Trunk lean 1/2/3/5° | 34% | 42% | 49% | 59% |

That is 5 to 12 times chance. RMSE can only say "something differs, here is the joint". The geometry layer says which clinical measure differs and by how much. That is the evidence the new prompt passes to the model.

### E6. FastDTW (used in AIRS) vs exact DTW
| | AUC | Time per pair |
|---|---|---|
| Exact DTW (numba) | 0.898 | 0.84 ms |
| FastDTW, Python package, radius 1 | 0.899 | 12.7 ms |

FastDTW's median path-cost error was 0% on these sequences. For repetitions of this length, exact DTW is cheap, so the approximation isn't needed. The 15× speed difference mostly reflects the two implementations (compiled numba vs pure Python), not the algorithms.

### On their own example
`demo_smpl.py` on the skeleton pair from `smpl_prompt.txt`:
- Stepping leg: left, found from the therapist pose (its ankle is far out from the pelvis).
- Stepping knee: therapist 157.4°, patient 137.1° (−20.3°). This matches E3 "knee not extended".
- Pelvis sideways position: −22.3 vs −9.0 (+13.3% of leg length). The patient keeps the weight more central, less over the supporting leg.
- The largest raw difference in the coordinates is the 93 mm depth offset, which is not a posture error.

### The prompt
- The model now reads 14 features × 2 people = 28 numbers per frame instead of 24 joints × 3 coordinates × 2 = 144 numbers. That is 81% less numeric input, and all the arithmetic is done in code.
- Free-text errors are replaced by 8 IDs taken from the therapist's list, so precision and recall per error can be computed straight from the JSON.
- 3 contradictions or mistakes were fixed: forced errors vs "No Error", "No Error" vs "No Errors", and "two images" in a skeleton-only prompt.

## 4. Earlier work (airs-lite, sent before)

My first contribution reproduced the AIRS idea on UI-PRMD: DTW beat a linear time alignment on 9 of 10 exercises (mean AUC 0.906 vs 0.862, Vicon) and on 10 of 10 with Kinect (0.917 vs 0.888). A threshold of 1.5 × the median score of correct repetitions gave 83.1% sensitivity and 97.6% specificity.

## 5. Limits and next steps

- I could not run GPT-4V or another VLM on the new prompt. That needs the AIRS videos with error labels and API access, and it is the most important next test: does the model's per-error F1 go up?
- The AIRS videos are on the shared drive, but no pose model could be installed here. So the geometry layer was tested on UI-PRMD and on the one example skeleton pair in the prompts.
- E2 shows that a single therapist reference is weak across bodies. Two ideas worth testing: build the reference from several correct repetitions or people, and calibrate the noise tolerance per feature from correct repetitions.
- UI-PRMD contains different exercises than the AIRS knee exercise. The E1 to E8 mapping is written for the AIRS exercise, and the experiments test the measurements underneath it.
