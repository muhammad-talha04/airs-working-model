"""Turn the AIRS example skeleton pair (smpl_prompt.txt) into the angle table used by IMPROVED_PROMPT.md."""
import json, sys
import numpy as np
from airs_geom.features import smpl_features, FEATURES

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "airs_materials/smpl_prompt_example.json"))
arr = lambda k: np.array([d[k][str(i)] for i in range(24)])[None]
t, p = arr("therapist"), arr("patient")

# Leg roles from geometry: the stepping leg's ankle is farther (sideways) from the pelvis.
reach = lambda j, a: np.linalg.norm((j[0, a] - j[0, 0])[[0, 2]])
step = "left" if reach(t, 7) > reach(t, 8) else "right"
role = {"A": "stepping" if step == "left" else "supporting", "B": "supporting" if step == "left" else "stepping"}

ft, fp = smpl_features(t)[0], smpl_features(p)[0]
print(f"Stepping leg (from therapist pose): {step}\n")
print(f"| feature | therapist | patient | difference |\n|---|---|---|---|")
for n, a, b in zip(FEATURES, ft, fp):
    for s, r in role.items():
        n = n.replace(f"_{s}", f" ({r} leg)").replace(f"arm ({r} leg)", f"arm ({'left' if s == 'A' else 'right'})")
    unit = "% leg" if n.startswith(("com", "knee_in")) else "deg"
    print(f"| {n} | {a:.1f} | {b:.1f} | {b - a:+.1f} {unit} |")
print(f"\nPelvis depth difference (raw camera space): {p[0,0,2]-t[0,0,2]:+.0f} mm  <- what raw RMSE also 'sees'")
