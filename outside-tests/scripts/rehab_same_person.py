"""REHAB24-6, second reference scenario: the person's OWN correct repetitions are the reference
(as if the therapist recorded the patient doing it right once). Leave-one-repetition-out."""
import sys, json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app.features import clean, features
from airs_app import model as M
seg = pd.read_csv('/home/claude/elte/ext/rehab24/Segmentation.csv', sep=';')
EXN = {1: 'arm abduction', 2: 'arm VW raise', 3: 'push-ups', 4: 'leg abduction', 5: 'forward lunge', 6: 'squat'}
def raw(x):
    x = x[:, 5:17]; hip = (x[:, 6] + x[:, 7]) / 2
    return (x - hip[:, None]).reshape(len(x), -1)
def load(cam):
    reps = []
    for vid, g in seg.groupby('video_id'):
        f = glob.glob(f'/home/claude/elte/ext/poses/rehab{cam}/{vid}-Camera{cam}*.npz')
        if not f: continue
        d = dict(np.load(f[0])); x = clean(d['kp'], d['conf']); G, B = features(x), raw(x)
        for _, r in g.iterrows():
            a, b = int(r.first_frame / 6), int(r.last_frame / 6) + 1
            if b - a < 4 or b > len(x): continue
            reps.append(dict(key=(vid, r.repetition_number), person=r.person_id, ex=r.exercise_id, sub=str(r.exercise_subtype), correct=int(r.correctness), G=G[a:b], B=B[a:b]))
    return reps
r17, r18 = load(17), load(18)
allG = np.concatenate([r['G'] for r in r17]); allB = np.concatenate([r['B'] for r in r17])
W = {'G': 1 / (allG.std(0) + 1e-6), 'B': np.ones(allB.shape[1]) / (allB.std(0).mean() + 1e-6)}
def run(Q, R, k):
    rows = []
    for q in Q:
        refs = [r for r in R if r['person'] == q['person'] and r['ex'] == q['ex'] and r['sub'] == q['sub'] and r['correct'] == 1 and r['key'] != q['key']]
        if len(refs) < 1: continue
        ds = sorted(M.distance(q[k], r[k], W[k]) for r in refs)
        rows.append(dict(ex=q['ex'], correct=q['correct'], d=float(np.mean(ds[:3]))))
    df = pd.DataFrame(rows); res = {}
    for ex, g in df.groupby('ex'):
        if g.correct.nunique() == 2: res[EXN[ex]] = round(roc_auc_score(1 - g.correct, g.d), 3)
    res['mean'] = round(float(np.mean(list(res.values()))), 3)
    return res
out = {}
for name, Q in [('same camera', r17), ('different camera (side-cam query, front-cam references)', r18)]:
    out[name] = {lab: run(Q, r17, k) for lab, k in [('baseline raw keypoints', 'B'), ('geometry features (app)', 'G')]}
    print(name, out[name], flush=True)
d = json.load(open('/home/claude/elte/ext/results/rehab24.json'))
d['correct_vs_incorrect_auc_own_reference'] = out
json.dump(d, open('/home/claude/elte/ext/results/rehab24.json', 'w'), indent=1)
