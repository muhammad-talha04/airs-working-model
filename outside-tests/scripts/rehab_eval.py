"""REHAB24-6: does the AIRS-app pipeline (YOLO11n-pose -> body features -> DTW) separate
correct from incorrect repetitions, and recognise the exercise, on people and cameras it has never seen?"""
import sys, json, glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app.features import clean, features
from airs_app import model as M
FPS_SRC, FPS = 30, 5
seg = pd.read_csv('/home/claude/elte/ext/rehab24/Segmentation.csv', sep=';')
EXN = {1: 'arm abduction', 2: 'arm VW raise', 3: 'push-ups', 4: 'leg abduction', 5: 'forward lunge', 6: 'squat'}

def raw(x):                      # AIRS-style baseline: hip-centred pixel keypoints
    x = x[:, 5:17]; hip = (x[:, 6] + x[:, 7]) / 2
    return (x - hip[:, None]).reshape(len(x), -1)

def load(cam):
    reps = []
    for vid, g in seg.groupby('video_id'):
        f = glob.glob(f'/home/claude/elte/ext/poses/rehab{cam}/{vid}-Camera{cam}*.npz')
        if not f: continue
        d = dict(np.load(f[0])); x = clean(d['kp'], d['conf'])
        G, B = features(x), raw(x)
        for _, r in g.iterrows():
            a, b = int(r.first_frame * FPS / FPS_SRC), int(r.last_frame * FPS / FPS_SRC) + 1
            if b - a < 4 or b > len(x): continue
            reps.append(dict(vid=vid, person=r.person_id, ex=r.exercise_id, sub=str(r.exercise_subtype),
                             correct=int(r.correctness), orient=r.cam17_orientation, lights=int(r.lights_on),
                             conf=float(d['conf'][a:b].mean()), seen=float((d['conf'][a:b].mean(1) > 0).mean()),
                             G=G[a:b], B=B[a:b]))
    return reps

r17, r18 = load(17), load(18)
print(len(r17), 'reps cam17', len(r18), 'reps cam18', flush=True)
allG = np.concatenate([r['G'] for r in r17]); allB = np.concatenate([r['B'] for r in r17])
W = {'G': 1 / (allG.std(0) + 1e-6), 'B': np.ones(allB.shape[1]) / (allB.std(0).mean() + 1e-6)}
cache = {}
def dist(q, r, k):
    key = (id(q), id(r), k)
    if key not in cache: cache[key] = M.distance(q[k], r[k], W[k])
    return cache[key]

out = {}
# ---- 1. correct vs incorrect, reference = correct reps of OTHER people (therapist-style reference)
def score(Q, R, k, n_near=3):
    rows = []
    for q in Q:
        refs = [r for r in R if r['ex'] == q['ex'] and r['sub'] == q['sub'] and r['correct'] == 1 and r['person'] != q['person']]
        if not refs: continue
        ds = sorted(dist(q, r, k) for r in refs)
        rows.append(dict(ex=q['ex'], correct=q['correct'], person=q['person'], d=float(np.mean(ds[:n_near])), refs=ds))
    return rows

def auc_table(rows):
    df = pd.DataFrame(rows); res = {}
    for ex, g in df.groupby('ex'):
        if g.correct.nunique() == 2: res[EXN[ex]] = round(roc_auc_score(1 - g.correct, g.d), 3)
    res['mean'] = round(float(np.mean(list(res.values()))), 3)
    return res

for name, Q, R in [('same camera (front cam → front cam)', r17, r17), ('different camera (side cam → front-cam references)', r18, r17)]:
    out.setdefault('correct_vs_incorrect_auc', {})[name] = {lab: auc_table(score(Q, R, k)) for lab, k in [('baseline raw keypoints', 'B'), ('geometry features (app)', 'G')]}
    print(name, out['correct_vs_incorrect_auc'][name], flush=True)

# ---- 2. app-style verdict: flag 'incorrect' if distance > t x the typical correct-vs-correct distance among references
rows = score(r17, r17, 'G')
df = pd.DataFrame(rows)
calib = {}
for ex in df.ex.unique():                     # threshold from CORRECT references only (no incorrect examples needed)
    c = df[(df.ex == ex) & (df.correct == 1)]
    calib[ex] = float(np.median(c.d))
best = None
for t in np.arange(1.0, 2.01, 0.05):
    pred = df.apply(lambda r: r.d > t * calib[r.ex], axis=1)
    sens = float(pred[df.correct == 0].mean()); spec = float(1 - pred[df.correct == 1].mean())
    if best is None or sens + spec > best[1] + best[2]: best = (round(t, 2), sens, spec)
out['verdict_same_camera'] = dict(threshold=f'{best[0]} x median correct distance', sensitivity=round(best[1], 3), specificity=round(best[2], 3),
    note='threshold chosen on the same data, so this is an optimistic upper bound')
t = 1.5
pred = df.apply(lambda r: r.d > t * calib[r.ex], axis=1)
out['verdict_fixed_1.5x'] = dict(sensitivity=round(float(pred[df.correct == 0].mean()), 3), specificity=round(float(1 - pred[df.correct == 1].mean()), 3))

# ---- 3. exercise recognition, leave-one-person-out, 1-NN over all reps of other people
def recog(Q, R, k):
    hit = []
    for q in Q:
        cands = [r for r in R if r['person'] != q['person']]
        best = min(cands, key=lambda r: dist(q, r, k))
        hit.append((q['ex'], best['ex']))
    h = np.array(hit); acc = float((h[:, 0] == h[:, 1]).mean())
    per = {EXN[e]: round(float((h[h[:, 0] == e, 1] == e).mean()), 3) for e in np.unique(h[:, 0])}
    return dict(accuracy=round(acc, 3), per_exercise=per, n=len(h), chance=round(1 / 6, 3))
rng = np.random.default_rng(0)
sub17 = [r17[i] for i in rng.choice(len(r17), min(300, len(r17)), replace=False)]
key = {(r['vid'], r['ex'], r['G'].shape[0], r['person']): r for r in r18}
out['exercise_recognition'] = {}
for lab, k in [('baseline raw keypoints', 'B'), ('geometry features (app)', 'G')]:
    out['exercise_recognition'][f'same camera, {lab}'] = recog(sub17, r17, k)
    q18 = [r for r in r18 if r['vid'] in {s['vid'] for s in sub17}][:300]
    out['exercise_recognition'][f'different camera, {lab}'] = recog(q18, r17, k)
    print(lab, out['exercise_recognition'][f'same camera, {lab}']['accuracy'], out['exercise_recognition'][f'different camera, {lab}']['accuracy'], flush=True)

# ---- 4. pose confidence
d17 = pd.DataFrame([{k: v for k, v in r.items() if k not in 'GB'} for r in r17])
d18 = pd.DataFrame([{k: v for k, v in r.items() if k not in 'GB'} for r in r18])
out['pose_confidence'] = dict(
    front_camera_per_exercise={EXN[e]: round(float(v), 3) for e, v in d17.groupby('ex').conf.mean().items()},
    side_camera_per_exercise={EXN[e]: round(float(v), 3) for e, v in d18.groupby('ex').conf.mean().items()},
    by_orientation_front_cam={k: round(float(v), 3) for k, v in d17.groupby('orient').conf.mean().items()},
    by_lights_front_cam={('lights on' if k else 'lights off'): round(float(v), 3) for k, v in d17.groupby('lights').conf.mean().items()},
    frames_with_person_detected=round(float(d17.seen.mean()), 3))
out['n'] = dict(reps_cam17=len(r17), reps_cam18=len(r18), people=int(d17.person.nunique()), incorrect_share=round(float(1 - d17.correct.mean()), 3))
json.dump(out, open('/home/claude/elte/ext/results/rehab24.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
