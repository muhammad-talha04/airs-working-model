"""(a) Physio phone videos: exercise recognition across people + pose confidence.
(b) Out-of-domain check: do yoga/fitness clips get matched to an AIRS exercise as confidently as real AIRS clips?"""
import sys, json, glob, os, re, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app.features import clean, features
from airs_app import model as M
out = {}
def feats(f, step=1):
    d = dict(np.load(f)); x = clean(d['kp'], d['conf'])
    return features(x)[::step], d['conf'][::step]

# ---------------- (a) physio
P = []
for f in sorted(glob.glob('/home/claude/elte/ext/poses/physio/*.npz')):
    m = re.match(r'(\d+)_E(\d+)', os.path.basename(f))
    G, c = feats(f)
    if len(G) < 6: continue
    P.append(dict(person=int(m[1]), ex=int(m[2]), G=G, conf=float(c.mean()), seen=float((c.mean(1) > 0).mean())))
if P:
    allG = np.concatenate([p['G'] for p in P]); w = 1 / (allG.std(0) + 1e-6)
    hits = []
    for q in P:
        cands = [r for r in P if r['person'] != q['person']]
        b = min(cands, key=lambda r: M.distance(q['G'], r['G'], w))
        hits.append((q['ex'], b['ex']))
    h = np.array(hits)
    df = pd.DataFrame([{k: v for k, v in p.items() if k != 'G'} for p in P])
    out['physio_phone_videos'] = dict(
        clips=len(P), people=int(df.person.nunique()), exercises=int(df.ex.nunique()),
        recognition_accuracy_leave_one_person_out=round(float((h[:, 0] == h[:, 1]).mean()), 3),
        chance=round(1 / df.ex.nunique(), 3),
        per_exercise_accuracy={f'E{e}': round(float((h[h[:, 0] == e, 1] == e).mean()), 3) for e in sorted(np.unique(h[:, 0]))},
        pose_confidence_per_exercise={f'E{e}': round(float(v), 3) for e, v in df.groupby('ex').conf.mean().items()},
        mean_pose_confidence=round(float(df.conf.mean()), 3), frames_with_person=round(float(df.seen.mean()), 3))
    print(out['physio_phone_videos'], flush=True)

# ---------------- (b) out-of-domain vs AIRS
AIRS = '/home/claude/elte/airs-app/data/poses'
gal, qry = {}, []
for f in sorted(glob.glob(AIRS + '/*.npz')):
    ex, var = M.parse(os.path.basename(f)[:-4])
    G, _ = feats(f, step=2)                      # AIRS poses are 10 fps -> 5 fps like the outside clips
    h = len(G) // 2
    gal.setdefault(ex, []).append(G[:h]); qry.append((ex, G[h:]))
allG = np.concatenate([g for v in gal.values() for g in v]); w = 1 / (allG.std(0) + 1e-6)
def nearest(G):
    return min(M.distance(G, g, w) for v in gal.values() for g in v)
rng = np.random.default_rng(1)
ind = [nearest(G) for _, G in [qry[i] for i in rng.choice(len(qry), 80, replace=False)]]
thr = float(np.percentile(ind, 95))
def windows(files, n_per=3, L=50):            # 10-second windows at 5 fps
    res = []
    for f in files:
        G, c = feats(f)
        if len(G) < L: continue
        for s in rng.choice(len(G) - L + 1, min(n_per, len(G) - L + 1), replace=False):
            res.append(nearest(G[s:s + L]))
    return res
ood = {}
for name, pat in [('home workouts (QEVD)', '/home/claude/elte/ext/poses/qevd/*.npz'), ('physio phone videos', '/home/claude/elte/ext/poses/physio/*.npz'), ('rehab lab videos (REHAB24-6)', '/home/claude/elte/ext/poses/rehab17/*.npz')]:
    fs = sorted(glob.glob(pat))
    if not fs: continue
    fs = [fs[i] for i in rng.choice(len(fs), min(20, len(fs)), replace=False)]
    d = windows(fs)
    ood[name] = dict(windows=len(d), median_distance=round(float(np.median(d)), 3),
                     share_accepted_as_AIRS_exercise=round(float((np.array(d) <= thr).mean()), 3))
out['out_of_domain'] = dict(airs_median_distance=round(float(np.median(ind)), 3), reject_threshold_95pct=round(thr, 3), sets=ood,
    note='A clip whose nearest AIRS reference is farther than the threshold would be reported as "not one of the known exercises".')
print(out['out_of_domain'], flush=True)

# ---------------- yoga images
Y = json.load(open('/home/claude/elte/ext/yoga107/results.json'))
y = pd.DataFrame(Y); g = y.groupby('pose').agg(conf=('conf', 'mean'), found=('person', 'mean'), good=('good', 'mean'))
out['yoga_images'] = dict(images=len(y), poses=int(y.pose.nunique()), person_found=round(float(y.person.mean()), 3),
    mean_confidence=round(float(y.conf.mean()), 3), share_images_all_17_points_usable=round(float((y.good == 17).mean()), 3),
    hardest_poses={k: round(float(v), 3) for k, v in g.conf.sort_values().head(8).items()},
    easiest_poses={k: round(float(v), 3) for k, v in g.conf.sort_values().tail(5).items()})
kc = np.array([r['kconf'] for r in Y if r.get('kconf')])
KP = ['nose','left eye','right eye','left ear','right ear','left shoulder','right shoulder','left elbow','right elbow','left wrist','right wrist','left hip','right hip','left knee','right knee','left ankle','right ankle']
out['yoga_images']['per_keypoint_confidence'] = {KP[i]: round(float(v), 3) for i, v in enumerate(kc.mean(0))}
qc = [float(np.load(f)['conf'].mean()) for f in glob.glob('/home/claude/elte/ext/poses/qevd/*.npz')]
if qc:
    out['qevd_conf'] = round(float(np.mean(qc)), 3); out['qevd_sessions'] = len(qc)
json.dump(out, open('/home/claude/elte/ext/results/ood_physio_yoga.json', 'w'), indent=1)
print(json.dumps(out['yoga_images'], indent=1))
