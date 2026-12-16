"""Builds the showcase gallery from REHAB24-6 (CC BY-NC 4.0): own-reference cases and against-AIRS cases.
Thresholds are fitted leave-one-person-out, so a case's verdict never uses its own person's labels."""
import sys, json, glob, os, subprocess, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app.features import clean, features, NAMES
from airs_app import model as M
OUT = '/home/claude/elte/showcase'
seg = pd.read_csv('/home/claude/elte/ext/rehab24/Segmentation.csv', sep=';')
EXN = {1: 'Arm abduction', 2: 'Arm V-W raise', 3: 'Push-up', 4: 'Leg abduction', 5: 'Forward lunge', 6: 'Squat'}
FPS = 5

vids = {}
for vid, g in seg.groupby('video_id'):
    f = glob.glob(f'/home/claude/elte/ext/poses/rehab17/{vid}-Camera17*.npz')
    if not f: continue
    d = dict(np.load(f[0])); x = clean(d['kp'], d['conf'])
    vids[vid] = dict(d=d, x=x, G=features(x), src=glob.glob(f'/home/claude/elte/ext/rehab24/raw/*/{vid}-Camera17*.mp4'))
reps = []
for vid, g in seg.groupby('video_id'):
    if vid not in vids: continue
    v = vids[vid]
    for _, r in g.iterrows():
        a, b = int(r.first_frame / 6), int(r.last_frame / 6) + 1
        if b - a < 4 or b > len(v['G']): continue
        reps.append(dict(vid=vid, rep=int(r.repetition_number), person=int(r.person_id), ex=int(r.exercise_id),
                         sub=str(r.exercise_subtype), correct=int(r.correctness), a=a, b=b, G=v['G'][a:b]))
allG = np.concatenate([r['G'] for r in reps]); noise = allG.std(0) + 1e-6; w = 1 / noise

def own_score(q):
    refs = [r for r in reps if r['person'] == q['person'] and r['ex'] == q['ex'] and r['sub'] == q['sub']
            and r['correct'] == 1 and (r['vid'], r['rep']) != (q['vid'], q['rep'])]
    if not refs: return None, None
    ds = sorted((M.distance(q['G'], r['G'], w), i) for i, r in enumerate(refs))
    return float(np.mean([x[0] for x in ds[:3]])), refs[ds[0][1]]
for q in reps:
    q['d'], q['ref'] = own_score(q)
S = [q for q in reps if q['d'] is not None]

def fit_thr(rows):
    ds = np.array([r['d'] for r in rows]); y = np.array([1 - r['correct'] for r in rows])
    if y.min() == y.max(): return float(np.median(ds))
    best = max(np.unique(ds), key=lambda t: ((ds >= t) & (y == 1)).sum() / max(1, y.sum()) + ((ds < t) & (y == 0)).sum() / max(1, (1 - y).sum()))
    return float(best)
thr_lopo = {}
for ex in EXN:
    for p in {q['person'] for q in S if q['ex'] == ex}:
        thr_lopo[(ex, p)] = fit_thr([q for q in S if q['ex'] == ex and q['person'] != p])
for q in S:
    q['thr'] = thr_lopo[(q['ex'], q['person'])]; q['flag'] = int(q['d'] >= q['thr'])
y = np.array([1 - q['correct'] for q in S]); f = np.array([q['flag'] for q in S])
own_stats = dict(reps=len(S), people=len({q['person'] for q in S}),
                 sensitivity=round(float(f[y == 1].mean()), 3), specificity=round(float(1 - f[y == 0].mean()), 3),
                 accuracy=round(float((f == y).mean()), 3),
                 per_exercise={EXN[ex]: round(float((np.array([q['flag'] for q in S if q['ex'] == ex]) == np.array([1 - q['correct'] for q in S if q['ex'] == ex])).mean()), 3) for ex in EXN})
print('own-reference LOPO', own_stats, flush=True)

def crop_box(vid, a, b):
    d = vids[vid]['d']; kp = d['kp'][a:b].astype(float); c = d['conf'][a:b]
    pts = kp[c > 0.3]; W, H = [int(s) for s in d['size']]
    x0, y0 = np.nanmin(pts, 0); x1, y1 = np.nanmax(pts, 0)
    h = min(H, (y1 - y0) * 1.35); w = h * 3 / 4
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if w < (x1 - x0) * 1.2:
        w = min(W, (x1 - x0) * 1.2); h = min(H, w * 4 / 3); w = h * 3 / 4
    X0 = float(np.clip(cx - w / 2, 0, W - w)); Y0 = float(np.clip(cy - h / 2, 0, H - h))
    return X0, Y0, float(w), float(h)

OUT_W, OUT_H = 360, 480

def skel(vid, a, b, box):
    d = vids[vid]['d']; kp = d['kp'][a:b].astype(float); c = d['conf'][a:b]
    X0, Y0, w, h = box; s = OUT_W / w
    kp = (kp - [X0, Y0]) * s
    kp = np.where(c[..., None] > 0.3, kp, np.nan)
    return dict(kp=[[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in fr] for fr in kp],
                size=[OUT_W, OUT_H])

def cut(vid, a, b, name, box):
    src = vids[vid]['src'][0]; dst = f'{OUT}/clips/{name}.mp4'
    sw = int(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width',
                             '-of', 'csv=p=0', src], capture_output=True, text=True).stdout.split()[0])
    k = sw / 480; X0, Y0, w, h = [v * k for v in box]
    vf = f'crop={int(w)}:{int(h)}:{int(X0)}:{int(Y0)},scale={OUT_W}:{OUT_H},eq=brightness=0.06:contrast=1.15:saturation=1.1'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{a / FPS:.2f}', '-i', src, '-t', f'{(b - a) / FPS:.2f}',
                    '-vf', vf, '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '27',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dst], check=True)
    return f'clips/{name}.mp4'

def media(vid, a, b, name):
    box = crop_box(vid, a, b)
    return dict(video=cut(vid, a, b, name, box), **skel(vid, a, b, box))

def describe_items(ref, clip):
    e = M.explain(ref, clip, w, noise, k=3)
    pi, pj = e['path']
    per = np.zeros(len(clip)); cnt = np.zeros(len(clip))
    cost = np.sqrt((((clip[pj] - ref[pi]) * w) ** 2).sum(1))
    np.add.at(per, pj, cost); np.add.at(cnt, pj, 1)
    ref_for = np.zeros(len(clip), int)
    for i, j in zip(pi, pj): ref_for[j] = i
    return dict(sentences=[M.describe(it) for it in e['top']],
                parts=[it['region'] for it in e['top']], features=[it['feature'] for it in e['top']],
                diff=[round(float(v), 3) for v in per / np.maximum(cnt, 1)], ref_frame_for=ref_for.tolist(),
                worst=int(e['clip_frame']))

own_cases = []
for ex in EXN:
    cands = []
    for vid in {q['vid'] for q in S if q['ex'] == ex}:
        qs = [q for q in S if q['vid'] == vid]
        nc, ni = sum(q['correct'] for q in qs), sum(1 - q['correct'] for q in qs)
        if nc >= 2 and ni >= 2:
            conf = float(vids[vid]['d']['conf'].mean())
            cands.append((conf, vid, qs))
    if not cands: continue
    conf, vid, qs = max(cands)
    pick = sorted([q for q in qs if q['correct']], key=lambda q: q['rep'])[:2] + sorted([q for q in qs if not q['correct']], key=lambda q: q['rep'])[:2]
    for q in pick:
        r = q['ref']; ex_items = describe_items(r['G'], q['G'])
        own_cases.append(dict(
            id=f"own-{q['vid']}-{q['rep']}", exercise=EXN[ex], person=q['person'], subtype=q['sub'],
            truth='correct' if q['correct'] else 'incorrect', verdict='incorrect' if q['flag'] else 'correct',
            score=round(q['d'], 3), threshold=round(q['thr'], 3),
            attempt=dict(rep=q['rep'], **media(q['vid'], q['a'], q['b'], f"{q['vid']}_r{q['rep']}")),
            reference=dict(rep=r['rep'], **media(r['vid'], r['a'], r['b'], f"{r['vid']}_r{r['rep']}")),
            **ex_items))
    print(EXN[ex], vid, [(c['truth'], c['verdict']) for c in own_cases if c['exercise'] == EXN[ex]], flush=True)

# against AIRS: one 10-second window per exercise, nearest AIRS videos
gal = {}
for fpath in sorted(glob.glob('/home/claude/elte/airs-app/data/poses/*.npz')):
    ex, var = M.parse(os.path.basename(fpath)[:-4]); d = dict(np.load(fpath))
    Gf = features(clean(d['kp'], d['conf']))
    gal.setdefault(ex, []).append((var, Gf[::2][:len(Gf[::2]) // 2], d, fpath))
wa = 1 / (np.concatenate([g for v in gal.values() for _, g, _, _ in v]).std(0) + 1e-6)
airs_cases = []
for ex in EXN:
    vs = sorted({q['vid'] for q in S if q['ex'] == ex}, key=lambda v: -float(vids[v]['d']['conf'].mean()))
    vid = vs[0]; g = seg[seg.video_id == vid]; a = int(g.first_frame.min() / 6); b = min(a + 50, len(vids[vid]['G']))
    Q = vids[vid]['G'][a:b]
    ranked = sorted(((M.distance(Q, R, wa), aex, var, d) for aex, v in gal.items() for var, R, d, _ in v), key=lambda t: t[0])
    seen, top = set(), []
    for dist, aex, var, d in ranked:
        if aex in seen: continue
        seen.add(aex); top.append((dist, aex, var, d))
        if len(top) == 3: break
    best = top[0]; dA = best[3]; h = len(dA['kp']) // 2
    kpA = np.where(dA['conf'][:h:2, :, None] > 0.3, dA['kp'][:h:2].astype(float), np.nan)
    airs_cases.append(dict(
        id=f'airs-{vid}', exercise=EXN[ex], person=int(g.person_id.iloc[0]),
        query=media(vid, a, b, f'{vid}_win'),
        matches=[dict(airs=t[1], variant=t[2], distance=round(t[0], 3)) for t in top],
        accepted=bool(best[0] <= M.OOD_THR), threshold=M.OOD_THR,
        airs_skeleton=dict(kp=[[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in fr] for fr in kpA[:60]],
                           size=[int(s) for s in dA['size']])))
    print('AIRS', EXN[ex], [(t[1], round(t[0], 2)) for t in top], flush=True)

json.dump(dict(own=own_cases, airs=airs_cases, own_stats=own_stats, fps=FPS,
               credit='REHAB24-6 (Černek et al., 2024), Zenodo 13305826, CC BY-NC 4.0. Clips are cut and resized.'),
          open(f'{OUT}/data/gallery.json', 'w'), separators=(',', ':'))
print('cases', len(own_cases), len(airs_cases))

# model file for the upload API: feature scale from REHAB24-6 and one threshold for exercises it has not seen
thr_all = {EXN[ex]: fit_thr([q for q in S if q['ex'] == ex]) for ex in EXN}
json.dump(dict(noise=noise.tolist(), generic_threshold=float(np.median(list(thr_all.values()))), per_exercise_threshold=thr_all,
               note='Own-reference check. Score = mean weighted DTW distance at 5 fps; flag when score >= threshold.'),
          open('/home/claude/elte/airs-app/models/own_reference.json', 'w'), indent=1)
print('thresholds', thr_all)
