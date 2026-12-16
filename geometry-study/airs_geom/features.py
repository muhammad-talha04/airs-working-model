"""Pose-invariant biomechanical features for AIRS-style error checking.

Two skeleton layouts are supported:
  * UI-PRMD Vicon (39 markers, mm, z up). Marker roles were identified from
    standing heights and rigid inter-marker distances (see PROCESS_LOG.md).
  * SMPL 24 joints, as used in the AIRS prompts (camera space, y down).

Every feature is an angle in degrees or a length ratio, so it does not change
when the person stands somewhere else, faces another way or has a different
body size. That is the property raw-coordinate RMSE lacks.
"""
import numpy as np

# --- UI-PRMD Vicon marker roles (side A = +y, side B = -y) -------------------
VICON = dict(head=[0, 1, 2, 3], asis_a=23, asis_b=24, psis=[25, 26],
             knee_a=28, ankle_a=30, heel_a=31, toe_a=32,
             knee_b=34, ankle_b=36, heel_b=37, toe_b=38,
             shoulder_a=10, wrist_a=13, shoulder_b=17, wrist_b=20)

# --- SMPL joint indices (as listed in the AIRS prompts) ----------------------
SMPL = dict(pelvis=0, hip_l=1, hip_r=2, knee_l=4, knee_r=5, ankle_l=7, ankle_r=8,
            foot_l=10, foot_r=11, neck=12, head=15, shoulder_l=16, shoulder_r=17,
            wrist_l=20, wrist_r=21)

FEATURES = ["knee_A", "knee_B", "hip_A", "hip_B", "ankle_A", "ankle_B",
            "trunk_tilt", "trunk_side", "knee_in_A", "knee_in_B",
            "arm_A", "arm_B", "com_fwd", "com_side"]


def _angle(a, b, c):
    """Angle at b (degrees) for arrays of shape (..., 3)."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _features(p):
    """p: dict of (T,3) arrays for named points, z = up. Returns (T, len(FEATURES))."""
    pel, head = p["pelvis"], p["head"]
    up = np.array([0, 0, 1.0])
    lat = _unit(p["hip_a"] - p["hip_b"])                      # body's left-right axis
    fwd = _unit(np.cross(lat, up[None].repeat(len(lat), 0)))  # body's forward axis
    trunk = head - pel
    tilt = np.degrees(np.arctan2((trunk * fwd).sum(-1), trunk[:, 2]))
    side = np.degrees(np.arctan2((trunk * lat).sum(-1), trunk[:, 2]))

    leg = np.linalg.norm(p["hip_a"] - p["knee_a"], axis=-1) + np.linalg.norm(p["knee_a"] - p["ankle_a"], axis=-1)

    def knee_in(hip, knee, ankle, inward):
        # how far the knee sits inside the hip-ankle line, in % of leg length (knee valgus proxy)
        return ((knee - (hip + ankle) / 2) * inward).sum(-1) / leg * 100

    feet = (p["ankle_a"] + p["ankle_b"]) / 2
    com_fwd = ((pel - feet) * fwd).sum(-1) / leg    # in leg lengths, size-free
    com_side = ((pel - feet) * lat).sum(-1) / leg
    down = -up[None].repeat(len(pel), 0)
    return np.stack([
        _angle(p["hip_a"], p["knee_a"], p["ankle_a"]), _angle(p["hip_b"], p["knee_b"], p["ankle_b"]),
        _angle(head, p["hip_a"], p["knee_a"]), _angle(head, p["hip_b"], p["knee_b"]),
        _angle(p["knee_a"], p["ankle_a"], p["toe_a"]), _angle(p["knee_b"], p["ankle_b"], p["toe_b"]),
        tilt, side,
        knee_in(p["hip_a"], p["knee_a"], p["ankle_a"], -lat), knee_in(p["hip_b"], p["knee_b"], p["ankle_b"], lat),
        _angle(p["wrist_a"], p["shoulder_a"], p["shoulder_a"] + down),
        _angle(p["wrist_b"], p["shoulder_b"], p["shoulder_b"] + down),
        com_fwd * 100, com_side * 100,   # percent of leg length
    ], -1)


def vicon_features(x):
    """x: (T, 39, 3) UI-PRMD Vicon positions."""
    m = VICON
    p = dict(head=x[:, m["head"]].mean(1), hip_a=x[:, m["asis_a"]], hip_b=x[:, m["asis_b"]],
             knee_a=x[:, m["knee_a"]], ankle_a=x[:, m["ankle_a"]], toe_a=x[:, m["toe_a"]],
             knee_b=x[:, m["knee_b"]], ankle_b=x[:, m["ankle_b"]], toe_b=x[:, m["toe_b"]],
             shoulder_a=x[:, m["shoulder_a"]], wrist_a=x[:, m["wrist_a"]],
             shoulder_b=x[:, m["shoulder_b"]], wrist_b=x[:, m["wrist_b"]])
    p["pelvis"] = (x[:, m["asis_a"]] + x[:, m["asis_b"]] + x[:, m["psis"]].sum(1)) / 4
    return _features(p)


def smpl_features(j):
    """j: (T, 24, 3) SMPL joints in camera space (x right, y down, z depth)."""
    j = np.stack([j[..., 0], j[..., 2], -j[..., 1]], -1)  # -> z up
    s = SMPL
    p = dict(pelvis=j[:, s["pelvis"]], head=j[:, s["head"]],
             hip_a=j[:, s["hip_l"]], hip_b=j[:, s["hip_r"]],
             knee_a=j[:, s["knee_l"]], knee_b=j[:, s["knee_r"]],
             ankle_a=j[:, s["ankle_l"]], ankle_b=j[:, s["ankle_r"]],
             toe_a=j[:, s["foot_l"]], toe_b=j[:, s["foot_r"]],
             shoulder_a=j[:, s["shoulder_l"]], wrist_a=j[:, s["wrist_l"]],
             shoulder_b=j[:, s["shoulder_r"]], wrist_b=j[:, s["wrist_r"]])
    return _features(p)
