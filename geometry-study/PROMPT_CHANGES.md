# What changed in the prompt, and why

Each change answers a specific line in the original AIRS prompts (`smpl_prompt.txt` and its variants).

**1. Code computes the angles. The model reads them.**
The original asks the model to "calculate all relevant joint angles" from raw camera coordinates in millimetres. Language models are unreliable at this kind of multi-step 3D arithmetic, and one slip changes the verdict. A short Python function does it exactly (`airs_geom/features.py`). Expected effect: errors caused by arithmetic mistakes disappear, and every reported error can be traced back to a number.

**2. Measurements are body-relative, not camera-relative.**
In the example pair, the patient's pelvis is 93 mm closer to the camera than the therapist's. Raw coordinates treat that as a difference, even though it is not an error. Angles and leg-length ratios do not change when a person moves, turns or has a different body size. We checked this in code: they stay exactly the same after a 25° turn, a 12% size change and a 93 mm shift. On UI-PRMD, turning the subject by 15° and shrinking them by 10% dropped whole-body RMSE AUC from 0.906 to 0.818. The angle score stayed at 0.895.

**3. "There is always at least one error" is removed.**
The same prompt also says 'if nearly identical return "No Error"', so the two instructions contradict each other. The first one pushes the model to invent errors for correct repetitions, which raises false positives. Expected effect: honest "No Errors" answers on correct repetitions, and a usable specificity number.

**4. A fixed list of error IDs, with "OTHER" as an escape.**
Free-text strings like "Knee is not straight" can't be scored automatically, and the same error gets phrased many different ways. The therapist's own list of eight errors becomes E1 to E8. Expected effect: per-error precision and recall can be computed directly from the JSON, with no manual matching.

**5. Every error must cite its evidence and a confidence level.**
A therapist can check "stepping knee 137° vs 157°" in seconds. Expected effect: easier to audit, and low-confidence errors can be filtered or shown differently in the app.

**6. Code decides which leg is stepping and which is supporting.**
The original asks the model to use these names but never tells it which leg is which. In the therapist pose, the stepping leg's ankle is clearly farther from the pelvis, so one comparison settles it.

**7. A noise threshold is stated.**
Two correct performers never match exactly. Giving the model a tolerance (calibrated from correct repetitions) stops it from flagging normal variation.

**8. Several frames instead of one.**
The single most-different frame can be an outlier or a timing artefact. Passing the top k frames (k = 3 suggested) lets an error be confirmed across frames.

**9. Small fixes.**
- The skeleton-only prompt said "You will receive two images". That line is now generated only when images are actually sent.
- "No Error" and "No Errors" were both used; now only "No Errors".
- The unrelated line about copyright errors was removed.
- The output is one strict JSON schema shared by all prompt variants, so the variants can be compared fairly.

**What we have not measured.** We did not run GPT-4V or another VLM on the new prompt, because that needs the AIRS videos with ground-truth labels and API access. The geometry layer under the prompt is tested (see `PROCESS_LOG.md`). The effect on the model's answers still needs to be checked on the AIRS data.
