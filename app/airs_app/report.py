"""One analysis = one patient clip compared with the known videos of its exercise."""
import json
from pathlib import Path
import numpy as np
from . import model as M
from .features import NAMES, UNITS

ROOT = Path(__file__).resolve().parent.parent


def load_model(path=ROOT / "models" / "airs_model.json"):
    m = json.load(open(path))
    return dict(w=np.array(m["weights"]), noise=np.array(m["noise"]))


def analyse(ex, clip, gallery, mdl, exclude=None):
    """clip: (T,F) features. gallery: {variant: (T,F)} for exercise `ex`.
    exclude: variant name to leave out (when the clip itself comes from the gallery)."""
    g = {v: F for v, F in gallery.items() if v != exclude}
    dist = {v: M.distance(clip, F, mdl["w"]) for v, F in g.items()}
    ranked = sorted(dist, key=dist.get)
    best = ranked[0]
    second = next((v for v in ranked[1:] if M.label(v) != M.label(best)), None)
    margin = 1 - dist[best] / dist[second] if second else 0.0
    # some exercises have two correct videos (front and side view): explain against the closer one
    ref_key = min((v for v in g if M.label(v) == "correct"), key=dist.get)
    exp = M.explain(g[ref_key], clip, mdl["w"], mdl["noise"])
    return dict(ex=ex, verdict=M.label(best), nearest=best, margin=float(margin),
                distances={v: dist[v] for v in ranked}, ref=ref_key, explanation=exp,
                sentences=[M.describe(i) for i in exp["top"]])


def prompt(res, ref_F, clip_F, errors):
    """Fill the improved AIRS prompt (2D video version) with this analysis."""
    i, j = res["explanation"]["ref_frame"], res["explanation"]["clip_frame"]
    rows = "\n".join(f"| {n} | {ref_F[i, k]:.1f} | {clip_F[j, k]:.1f} | {clip_F[j, k] - ref_F[i, k]:+.1f} {u} |"
                     for k, (n, u) in enumerate(zip(NAMES, UNITS)))
    err_list = "\n".join(f"- {e}: acted error video '{e}' of this exercise" for e in errors) or "- (none recorded)"
    return f"""You are a physiotherapy assistant. You compare a patient's exercise with the therapist's correct execution and report posture errors.

[EXERCISE]
{res['ex']} (exercise description goes here)

[WHAT YOU RECEIVE]
Measurements computed by code from the two videos after time alignment, at the moment where the patient differs most (therapist frame {i}, patient frame {j}, 10 frames per second). Angles in degrees (180 = straight). Positions are relative to the hips, in percent of torso length. Do not compute anything from raw pixels.

[MEASUREMENTS]
| feature | therapist | patient | difference |
|---|---|---|---|
{rows}

[MAIN DIFFERENCES FOUND BY CODE]
{chr(10).join('- ' + s for s in res['sentences'])}

[CLOSEST KNOWN EXECUTION]
{res['nearest']} (verdict of the matching model: {res['verdict']}, margin {res['margin']:.2f})

[KNOWN ERRORS FOR THIS EXERCISE]
{err_list}

[TASK]
1. Decide whether the patient makes one of the known errors, another clear error, or none.
2. Base every decision on numbers from the table. Ignore differences smaller than normal variation.
3. It is fine to report no errors.
4. Write corrections in plain language for the patient.

[OUTPUT]
Return only JSON:
{{"answer": "Errors" | "No Errors", "errors": [{{"id": "<error letter or OTHER>", "evidence": "<feature, values>", "confidence": "high|medium|low", "correction": "<one sentence>"}}]}}
"""
