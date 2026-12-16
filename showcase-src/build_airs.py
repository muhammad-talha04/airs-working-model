"""AIRS reference library for the showcase: one correct repetition per exercise (clip, skeleton at 5 fps),
and the online-video pairs (REHAB24-6 reps against the AIRS reference with a per-body-part deviation track)."""
import sys, json, glob, os, re, subprocess, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/elte/airs-app')
from airs_app import model as M, compare as K
from airs_app.features import from_pose, clean, features
OUT = '/home/claude/elte/showcase2'
NAMES = {
 'GKR_01':'Seated heel slide','GKR_02':'Lying knee press on a ball','GKR_03':'Straight leg raise, lying','GKR_04':'Lying heel slide with a ball',
 'GKR_05':'Bridge','GKR_06':'Bridge with one leg crossed','GKR_07':'Bridge, feet on the floor','GKR_08':'Bridge with leg lift',
 'GKR_09':'Standing knee squeeze with a ball','GKR_10':'Squat, arms crossed','GKR_11':'Wall squat with a ball','GKR_12':'Wide squat',
 'GKR_13':'Lunge','GKR_14':'Standing band exercise','GKR_15':'Mini squat with a knee band','GKR_16':'Walking lunge',
 'GKR_17':'Lunge to knee lift','GKR_18':'Split squat','GKR_19':'Step-up on a box','GKR_20':'Skater squat',
 'GKR_21':'Step-down from a box','GKR_22':'Side step-up','GKR_23':'Single-leg balance with leg reach','GKR_24':'Squat with a medicine ball',
 'GKR_25':'Split stance with a band','TKR_03':'Lying knee bend','TKR_06':'Seated knee extension','TKR_07':'Straight leg raise, lying',
 'TKR_08':'Side-lying leg raise','TKR_09':'Prone knee bend','TKR_10':'Bridge','TKR_12':'Standing at the wall bars',
 'TKR_13':'Standing knee bend at the wall bars','TKR_14':'Mini squat with a ball','TKR_15':'Sit to stand','TKR_16':'Single-leg bridge',
 'TKR_17':'Lying leg lift','TKR_18':'Mini squat, ball between knees','TKR_20':'Reverse lunge, hands on hips','TKR_21':'Standing hamstring curl',
 'TKR_23':'Step-up'}

def crop_box(kp, conf, W, H):
    pts = kp[conf > 0.3]; x0, y0 = np.nanmin(pts, 0); x1, y1 = np.nanmax(pts, 0)
    bw, bh = (x1 - x0) * 1.25, (y1 - y0) * 1.25
    land = bw > bh
    ow, oh = (480, 360) if land else (360, 480)
    ar = ow / oh
    w, h = (max(bw, bh * ar), max(bh, bw / ar))
    if w > W: w, h = W, W / ar
    if h > H: h, w = H, H * ar
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return float(np.clip(cx - w / 2, 0, W - w)), float(np.clip(cy - h / 2, 0, H - h)), float(w), float(h), ow, oh

def cut(src, t0, dur, box, kpw, dst, bright=False):
    sw = int(subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width','-of','csv=p=0',src],capture_output=True,text=True).stdout.split()[0])
    k = sw / kpw; X0, Y0, w, h, ow, oh = box
    vf = f'crop={int(w*k)}:{int(h*k)}:{int(X0*k)}:{int(Y0*k)},scale={ow}:{oh}' + (',eq=brightness=0.07:contrast=1.15:saturation=1.1' if bright else '')
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{t0:.2f}','-i',src,'-t',f'{dur:.2f}','-vf',vf,'-an','-c:v','libx264',
                    '-preset','veryfast','-crf','27','-pix_fmt','yuv420p','-movflags','+faststart',dst], check=True)

def skel_json(kp, conf, box):
    X0, Y0, w, h, ow, oh = box; s = ow / w
    k = np.where(conf[..., None] > 0.3, (kp - [X0, Y0]) * s, np.nan)
    return [[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in fr] for fr in k]

# ---------- AIRS references
refs = {}
for f in sorted(glob.glob('/home/claude/elte/airs-app/data/poses/*.npz')):
    ex, var = M.parse(os.path.basename(f)[:-4])
    if not var.startswith('correct') or ex in refs: continue
    if var not in ('correct', 'correct1'): continue
    stem = os.path.basename(f)[:-4]; src = f'/home/claude/elte/airsvid/{stem}.mp4'
    d = dict(np.load(f)); F = from_pose(d)[::2]; kp5, c5 = d['kp'][::2].astype(float), d['conf'][::2]
    rr = K.reps(F); lens = [b - a for a, b in rr]
    a, b = next(((a, b) for a, b in rr if b - a >= 0.8 * np.median(lens)), rr[0])
    W, H = [int(s) for s in d['size']]
    box = crop_box(kp5[a:b], c5[a:b], W, H)
    cut(src, a / 5, (b - a) / 5, box, W, f'{OUT}/clips/{ex}.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-i',f'{OUT}/clips/{ex}.mp4','-vf','select=eq(n\,8),scale=-2:150','-frames:v','1',f'{OUT}/thumbs/{ex}.jpg'])
    subprocess.run(['ffmpeg','-v','error','-y','-ss','0','-i',src,'-frames:v','1','-vf','scale=-2:150','/tmp/x.jpg'])
    refs[ex] = dict(id=ex, name=NAMES.get(ex, ex), video=f'clips/{ex}.mp4', thumb=f'thumbs/{ex}.jpg',
                    kp=skel_json(kp5[a:b], c5[a:b], box), size=[box[4], box[5]], fps=5, frames=[int(a), int(b)], source=stem)
    print(ex, stem, rr, (a, b), box[4:], flush=True)
json.dump(dict(refs=refs), open(f'{OUT}/data/airs_refs.json', 'w'), separators=(',', ':'))

# ---------- online pairs: REHAB24-6 (front camera) against the AIRS reference repetition
seg = pd.read_csv('/home/claude/elte/ext/rehab24/Segmentation.csv', sep=';')
PAIRS = [('GKR_10', 6, 'Squat', 'same'), ('GKR_13', 5, 'Forward lunge', 'same'), ('GKR_23', 4, 'Leg abduction', 'similar')]
noise = K.NOISE
pairs, thresholds = [], {}
for ex, rex, rname, rel in PAIRS:
    d = dict(np.load(glob.glob(f'/home/claude/elte/airs-app/data/poses/{refs[ex]["source"]}.npz')[0]))
    a, b = refs[ex]['frames']; R = from_pose(d)[::2][a:b]
    allz, cand = [], []
    for vid, g in seg[seg.exercise_id == rex].groupby('video_id'):
        fs = glob.glob(f'/home/claude/elte/ext/poses/rehab17/{vid}-Camera17*.npz')
        if not fs: continue
        dd = dict(np.load(fs[0])); G = features(clean(dd['kp'], dd['conf']))
        for _, r in g.iterrows():
            s, e = int(r.first_frame / 6), int(r.last_frame / 6) + 1
            if e - s < 4 or e > len(G): continue
            ref_for, z, mirrored = K.best_side(R, G[s:e])
            if r.correctness == 1: allz.append(z)
            cand.append(dict(vid=vid, rep=int(r.repetition_number), s=s, e=e, correct=int(r.correctness), sub=str(r.exercise_subtype),
                             person=int(r.person_id), z=z, ref_for=ref_for, conf=float(dd['conf'][s:e].mean()), Q=G[s:e], dd=dd, mirrored=mirrored))
    thr = float(np.percentile(np.concatenate(allz), 90)); thresholds[ex] = thr      # red = beyond 90% of correct reps by other people
    bestvid = max({c['vid'] for c in cand}, key=lambda v: np.mean([c['conf'] for c in cand if c['vid'] == v]) if
                  {c['correct'] for c in cand if c['vid'] == v} == {0, 1} else 0)
    pick = [c for c in cand if c['vid'] == bestvid and c['correct']][:2] + [c for c in cand if c['vid'] == bestvid and not c['correct']][:2]
    src = glob.glob(f'/home/claude/elte/ext/rehab24/raw/*/{bestvid}-Camera17*.mp4')[0]
    for c in pick:
        dd = c['dd']; kp, cf = dd['kp'][c['s']:c['e']].astype(float), dd['conf'][c['s']:c['e']]
        box = crop_box(kp, cf, *[int(x) for x in dd['size']])
        name = f'{bestvid}_r{c["rep"]}_{ex}'
        cut(src, c['s'] / 5, (c['e'] - c['s']) / 5, box, int(dd['size'][0]), f'{OUT}/clips/{name}.mp4', bright=True)
        e = M.explain(R, c['Q'][:, K._SWAP] if c['mirrored'] else c['Q'], K.W, noise, k=8)
        red = (c['z'] > thr)
        fl = {K.REGIONS[i] for i in range(len(K.REGIONS)) if red[:, i].mean() > 0.05}
        if c['mirrored']: fl = {r.replace('left', '#').replace('right', 'left').replace('#', 'right') for r in fl}
        items = [it for it in e['top'] if it['region'] in fl][:3]
        pairs.append(dict(id=name, airs=ex, relation=rel, airs_name=refs[ex]['name'], exercise=rname, person=c['person'], rep=c['rep'],
                          truth='correct' if c['correct'] else 'incorrect', subtype=c['sub'],
                          video=f'clips/{name}.mp4', kp=skel_json(kp, cf, box), size=[box[4], box[5]], fps=5,
                          region_z=[[round(float(v), 2) for v in row] for row in c['z']], threshold=round(thr, 2),
                          ref_for=c['ref_for'].tolist(), mirrored=c['mirrored'], sentences=[K.swap_words(M.describe(it)) if c['mirrored'] else M.describe(it) for it in items],
                          red_share={r: round(float(red[:, i].mean()), 2) for i, r in enumerate(K.REGIONS)}))
    print(ex, rname, bestvid, 'thr', round(thr, 2), [(p['truth'], {k: v for k, v in p['red_share'].items() if v > 0}) for p in pairs if p['airs'] == ex], flush=True)
generic = float(np.median(list(thresholds.values())))
json.dump(dict(pairs=pairs, thresholds=thresholds, generic_threshold=generic, regions=K.REGIONS,
               credit='Online clips: REHAB24-6 (Černek et al., 2024), Zenodo 13305826, CC BY-NC 4.0. Reference clips: AIRS public release (Baranyi et al.).'),
          open(f'{OUT}/data/pairs.json', 'w'), separators=(',', ':'))
json.dump(dict(thresholds=thresholds, generic_threshold=generic, refs={k: v['frames'] + [v['source']] for k, v in refs.items()}, names=NAMES),
          open('/home/claude/elte/airs-app/models/airs_reference.json', 'w'), indent=1)
print('refs', len(refs), 'pairs', len(pairs), 'generic thr', round(generic, 2))
