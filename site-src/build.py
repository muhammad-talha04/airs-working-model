"""Builds the static project site (index.html) from the result files."""
import json, shutil, html
from pathlib import Path

ROOT = Path('/home/claude/elte')
OUT = ROOT / 'site' / 'public'
OUT.mkdir(parents=True, exist_ok=True)
R = ROOT / 'ext' / 'results'
app = json.loads((ROOT / 'airs-app/results/metrics.json').read_text().replace('NaN', 'null'))
per = json.loads((R / 'airs_per_exercise.json').read_text())
reh = json.loads((R / 'rehab24.json').read_text())
ood = json.loads((R / 'ood_physio_yoga.json').read_text())
E = html.escape


def pct(x):
    return f'{100 * x:.0f}%'


def bars(rows, series, fmt=pct, vmax=1.0, chance=None, height=26):
    """Horizontal grouped bars as inline SVG. rows: [(label, [v1, v2..])]; series: [(name, css var)]."""
    W, L, R_ = 640, 210, 60
    bh = 9 if len(series) > 1 else 14
    gap = 2
    rowh = len(series) * (bh + gap) + 12
    H = len(rows) * rowh + 26
    sx = lambda v: L + (W - L - R_) * (v / vmax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart">']
    for t in [0, .25, .5, .75, 1.0]:
        x = sx(t * vmax)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{H-20}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{H-6}" class="tick" text-anchor="middle">{fmt(t * vmax)}</text>')
    if chance is not None:
        x = sx(chance)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{H-20}" class="chance"/>')
    for i, (lab, vals) in enumerate(rows):
        y0 = i * rowh + 4
        out.append(f'<text x="{L-10}" y="{y0 + rowh/2 - 2:.1f}" class="lab" text-anchor="end">{E(lab)}</text>')
        for j, ((sname, col), v) in enumerate(zip(series, vals)):
            if v is None:
                continue
            y = y0 + j * (bh + gap)
            w = max(sx(v) - L, 2)
            out.append(f'<g class="bar"><title>{E(lab)} · {E(sname)}: {fmt(v)}</title>'
                       f'<rect x="{L}" y="{y}" width="{w:.1f}" height="{bh}" rx="3" fill="var({col})"/>'
                       f'<rect x="{L}" y="{y-1}" width="{W-L}" height="{bh+2}" fill="transparent"/>'
                       f'<text x="{L + w + 5:.1f}" y="{y + bh - 1}" class="val">{fmt(v)}</text></g>')
    out.append('</svg>')
    leg = ''.join(f'<span><i style="background:var({c})"></i>{E(n)}</span>' for n, c in series)
    if chance is not None:
        leg += '<span><i class="dash"></i>chance</span>'
    return f'<div class="legend">{leg}</div>' + ''.join(out)


S2 = [('Baseline: raw keypoints (AIRS-style)', '--s2'), ('This project: body-geometry features', '--s1')]
geo, base = app['geometry features, equal weights'], app['baseline: raw keypoints (AIRS-style)']

# ---------- AIRS charts
airs_chart = bars([('Same recording', [base['same_recording']['top1'], geo['same_recording']['top1']]),
                   ('Different camera (simulated)', [base['home_camera']['top1'], geo['home_camera']['top1']]),
                   ('Separate takes', [base['takes']['top1'], geo['takes']['top1']])], S2, chance=geo['home_camera']['chance'])

per_rows = ''.join(
    f'<tr><td>{E(p["exercise"])}</td><td>{p["videos"]}</td><td class="num">{pct(p["baseline"])}</td>'
    f'<td class="num"><span class="cell" style="--w:{p["geometry"]*100:.0f}%">{pct(p["geometry"])}</span></td>'
    f'<td class="num">{p["pose_conf"]:.2f}</td></tr>' for p in per)
n_perfect = sum(p['geometry'] >= 0.999 for p in per)
n90 = sum(p['geometry'] >= 0.9 for p in per)
weak = [p['exercise'] for p in sorted(per, key=lambda p: p['geometry'])[:6]]

# ---------- REHAB24-6
ci = reh['correct_vs_incorrect_auc']
own = reh['correct_vs_incorrect_auc_own_reference']
same, diff = ci['same camera (front cam → front cam)'], ci['different camera (side cam → front-cam references)']
osame, odiff = own['same camera'], own['different camera (side-cam query, front-cam references)']
exs = [k for k in same['geometry features (app)'] if k != 'mean']
auc_chart = bars([(k, [same['geometry features (app)'][k], osame['geometry features (app)'][k]]) for k in exs] +
                 [('Mean', [same['geometry features (app)']['mean'], osame['geometry features (app)']['mean']])],
                 [("Reference: other people's correct reps", '--s2'), ("Reference: the person's own correct reps", '--s1')], fmt=lambda v: f'{v:.2f}', chance=0.5)
f2 = lambda v: f'{v:.2f}'
auc_rows = ''.join(f'<tr><td>{a}</td><td>{b}</td><td class="num">{f2(x["baseline raw keypoints"]["mean"])}</td><td class="num">{f2(x["geometry features (app)"]["mean"])}</td></tr>'
                   for a, b, x in [("Other people", "same camera", same), ("Other people", "camera turned 90°", diff), ("Own", "same camera", osame), ("Own", "camera turned 90°", odiff)])
rec = reh['exercise_recognition']
rec_chart = bars([('Same camera', [rec['same camera, baseline raw keypoints']['accuracy'], rec['same camera, geometry features (app)']['accuracy']]),
                  ('Different camera', [rec['different camera, baseline raw keypoints']['accuracy'], rec['different camera, geometry features (app)']['accuracy']])],
                 S2, chance=1 / 6)
pc = reh['pose_confidence']

# ---------- physio, OOD, yoga
ph = ood.get('physio_phone_videos', {})
od = ood['out_of_domain']
yo = ood['yoga_images']
conf_rows = [('AIRS clinic videos (41 exercises)', [sum(p['pose_conf'] for p in per) / len(per)]),
             ('REHAB24-6 front camera', [sum(pc['front_camera_per_exercise'].values()) / len(pc['front_camera_per_exercise'])]),
             ('REHAB24-6 side camera', [sum(pc['side_camera_per_exercise'].values()) / len(pc['side_camera_per_exercise'])])]
if ph:
    conf_rows.append(('Physio phone videos', [ph['mean_pose_confidence']]))
if 'qevd_conf' in ood:
    conf_rows.append(('Home workouts (QEVD)', [ood['qevd_conf']]))
conf_rows.append(('Yoga photos (107 poses)', [yo['mean_confidence']]))
conf_chart = bars(conf_rows, [('Mean keypoint confidence (0–1)', '--s1')], fmt=lambda v: f'{v:.2f}')
ex_conf_chart = bars([(k, [pc['front_camera_per_exercise'][k], pc['side_camera_per_exercise'].get(k)]) for k in pc['front_camera_per_exercise']],
                     [('Front camera', '--s1'), ('Side camera', '--s3')], fmt=lambda v: f'{v:.2f}')
yoga_hard = bars([(k, [v]) for k, v in yo['hardest_poses'].items()] + [('— easiest: ' + k, [v]) for k, v in list(yo['easiest_poses'].items())[-3:]],
                 [('Mean keypoint confidence', '--s1')], fmt=lambda v: f'{v:.2f}')
kp = yo['per_keypoint_confidence']
kp_chart = bars([(k, [v]) for k, v in sorted(kp.items(), key=lambda t: t[1])], [('Mean confidence on yoga photos', '--s1')], fmt=lambda v: f'{v:.2f}')
ood_rows = ''.join(f'<tr><td>{E(k)}</td><td class="num">{v["windows"]}</td><td class="num">{v["median_distance"]:.2f}</td>'
                   f'<td class="num">{pct(v["share_accepted_as_AIRS_exercise"])}</td></tr>' for k, v in od['sets'].items())
ph_rows = ''
if ph:
    ph_rows = ''.join(f'<tr><td>{k}</td><td class="num">{pct(v)}</td><td class="num">{ph["pose_confidence_per_exercise"][k]:.2f}</td></tr>'
                      for k, v in sorted(ph['per_exercise_accuracy'].items(), key=lambda t: int(t[0][1:])))

tpl = (ROOT / 'site' / 'template.html').read_text()
fill = dict(
    airs_chart=airs_chart, per_rows=per_rows, n_perfect=n_perfect, n90=n90, weak=', '.join(weak),
    home=pct(geo['home_camera']['top1']), home_base=pct(base['home_camera']['top1']),
    same=pct(geo['same_recording']['top1']), takes=f"{round(geo['takes']['top1']*7)}/7",
    sens=pct(geo['home_camera']['sensitivity']), spec=pct(geo['home_camera']['specificity']),
    spec_base=pct(base['home_camera']['specificity']),
    auc_chart=auc_chart, auc_rows=auc_rows, auc_own=f2(osame['geometry features (app)']['mean']), auc_own_b=f2(osame['baseline raw keypoints']['mean']), rec_chart=rec_chart,
    auc_same=f2(same['geometry features (app)']['mean']), auc_same_b=f2(same['baseline raw keypoints']['mean']),
    auc_diff=f2(diff['geometry features (app)']['mean']), auc_odiff=f2(odiff['geometry features (app)']['mean']),
    rec_same=pct(rec['same camera, geometry features (app)']['accuracy']), rec_diff=pct(rec['different camera, geometry features (app)']['accuracy']),
    rec_same_b=pct(rec['same camera, baseline raw keypoints']['accuracy']), rec_diff_b=pct(rec['different camera, baseline raw keypoints']['accuracy']),
    v_sens=pct(reh['verdict_fixed_1.5x']['sensitivity']), v_spec=pct(reh['verdict_fixed_1.5x']['specificity']),
    vb_sens=pct(reh['verdict_same_camera']['sensitivity']), vb_spec=pct(reh['verdict_same_camera']['specificity']), vb_thr=reh['verdict_same_camera']['threshold'],
    n_reps=reh['n']['reps_cam17'], n_reps18=reh['n']['reps_cam18'], n_people=reh['n']['people'],
    conf_chart=conf_chart, ex_conf_chart=ex_conf_chart,
    lights_on=f"{pc['by_lights_front_cam'].get('lights on', 0):.2f}", lights_off=f"{pc['by_lights_front_cam'].get('lights off', 0):.2f}",
    orient=', '.join(f'{k} {v:.2f}' for k, v in pc['by_orientation_front_cam'].items()),
    ph_clips=ph.get('clips', 0), ph_people=ph.get('people', 0), ph_ex=ph.get('exercises', 0),
    ph_acc=pct(ph.get('recognition_accuracy_leave_one_person_out', 0)), ph_found=f"{100*ph.get('frames_with_person', 0):.1f}%", ph_conf=f"{ph.get('mean_pose_confidence', 0):.3f}", ph_acc1=f"{100*ph.get('recognition_accuracy_leave_one_person_out', 0):.1f}%", ph_chance=pct(ph.get('chance', 0)), ph_rows=ph_rows,
    ood_rows=ood_rows, ood_thr=f"{od['reject_threshold_95pct']:.2f}", ood_med=f"{od['airs_median_distance']:.2f}",
    yoga_n=yo['images'], yoga_poses=yo['poses'], yoga_found=pct(yo['person_found']), yoga_conf=f"{yo['mean_confidence']:.2f}",
    yoga_all17=pct(yo['share_images_all_17_points_usable']), yoga_hard=yoga_hard, kp_chart=kp_chart,
)
for k, v in fill.items():
    tpl = tpl.replace('{{' + k + '}}', str(v))
assert '{{' not in tpl, tpl[tpl.index('{{'):tpl.index('{{') + 40]
(OUT / 'index.html').write_text(tpl)
for src, dst in []:
    shutil.copy(src, OUT / dst)
print('built', OUT / 'index.html')
