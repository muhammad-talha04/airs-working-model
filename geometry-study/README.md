# airs-geom

A geometry layer for AIRS (Baranyi et al., 2026). It turns 3D skeletons into body-relative joint angles, so the vision-language model gets measured evidence instead of raw camera coordinates.

Start with `PROCESS_LOG.md` for the results. The new prompt is in `IMPROVED_PROMPT.md`, and the reasons for each change are in `PROMPT_CHANGES.md`.

## Run

```
pip install numpy numba scikit-learn fastdtw matplotlib
python test_geom.py                       # self-checks
python demo_smpl.py                       # AIRS example skeleton -> measurement table
python experiments.py <path-to-UI-PRMD>   # E1-E6, about 75 s
```

`<path-to-UI-PRMD>` is the folder that holds `Segmented Movements/` and `Incorrect Segmented Movements/` (Vicon positions).

## Headline numbers (UI-PRMD Vicon, 1,980 repetitions)

- Person turned 15° and 10% smaller: baseline AUC drops 0.906 → 0.818. The geometry layer stays at 0.895.
- Knee pushed 40 mm inward: AUC 0.646 vs 0.570 for the baseline.
- The right error is named 68-88% of the time for the knee error and 34-59% for trunk lean (chance is 7%).
- Same person, same spot: the baseline is slightly better (0.906 vs 0.895). Details are in the log.

![summary](results/fig_summary.png)
