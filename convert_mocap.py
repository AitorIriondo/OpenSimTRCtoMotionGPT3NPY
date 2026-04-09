#!/usr/bin/env python3
"""
convert_mocap.py  —  Convert mocap files to MotionGPT3 NPY format.

Usage
-----
# From TRC marker file (primary, recommended):
  python convert_mocap.py --trc outputs/markers_output_script_1.trc

# From OpenSim IK MOT + OSIM model (FK-based, secondary):
  python convert_mocap.py --mot outputs/markers_output_script_1_ik.mot \\
                          --osim outputs/markers_output_script_1_model.osim

# Both at once, explicit output path:
  python convert_mocap.py --trc file.trc --out out.npy

Output: float32 numpy array of shape (T, 263) — unnormalized HumanML3D features.
        Load in MotionGPT3 web UI via File Upload → Motion to Text.

Must be run from C:\\MotionGPT3 with the motiongpt3 conda environment active.
"""

import sys, os, argparse
import numpy as np
import xml.etree.ElementTree as ET

# ── MotionGPT3 package imports ───────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch
from motGPT.data.humanml.scripts.motion_process import extract_features
from motGPT.data.humanml.utils.paramUtil import t2m_raw_offsets, t2m_kinematic_chain
from motGPT.data.humanml.common.quaternion import qbetween_np, qrot_np

N_RAW_OFFSETS  = torch.from_numpy(t2m_raw_offsets)
FACE_JOINT_IDX = [2, 1, 17, 16]   # r_hip, l_hip, r_shoulder, l_shoulder
FID_R          = [8, 11]           # r_ankle, r_foot
FID_L          = [7, 10]           # l_ankle, l_foot
FEET_THRE      = 0.002
TARGET_FPS     = 20.0


# ══════════════════════════════════════════════════════════════════════════════
#  TRC  PARSING
# ══════════════════════════════════════════════════════════════════════════════

# joint_idx → list of TRC marker names whose positions are averaged
TRC_JOINT_MAP = {
    0:  ['PelvisCenter'],
    1:  ['LHip'],
    2:  ['RHip'],
    3:  ['PelvisCenter', 'SpineMid'],     # spine1 ≈ mid pelvis–lumbar
    4:  ['LKnee'],
    5:  ['RKnee'],
    6:  ['SpineMid'],                      # spine2 ≈ lumbar
    7:  ['LAnkle'],
    8:  ['RAnkle'],
    9:  ['SpineMid', 'Thorax'],            # spine3 ≈ mid lumbar–thorax
    10: ['LHeel', 'LBigToe'],
    11: ['RHeel', 'RBigToe'],
    12: ['Neck'],
    13: ['Thorax', 'LShoulder'],           # l_collar
    14: ['Thorax', 'RShoulder'],           # r_collar
    15: ['Nose'],
    16: ['LShoulder'],
    17: ['RShoulder'],
    18: ['LElbow'],
    19: ['RElbow'],
    20: ['LWrist'],
    21: ['RWrist'],
}

# Alternative spellings seen in different lab/software exports
_ALIASES = {
    'PelvisCenter': ['PelvisCenter', 'Pelvis', 'PELV', 'Hip_Center', 'SACR', 'MidPelvis'],
    'SpineMid':     ['SpineMid', 'Spine', 'SpineBase', 'L1', 'T12', 'LumbarSpine'],
    'Thorax':       ['Thorax', 'Chest', 'Sternum', 'T10', 'T4', 'Clavicle'],
    'Neck':         ['Neck', 'C7', 'NeckBase', 'CLAV'],
    'Nose':         ['Nose', 'Head', 'RFHD', 'LFHD', 'HeadTop', 'Forehead'],
    'LShoulder':    ['LShoulder', 'LSHO', 'L_Shoulder', 'LAcromion'],
    'RShoulder':    ['RShoulder', 'RSHO', 'R_Shoulder', 'RAcromion'],
    'LElbow':       ['LElbow', 'LELB', 'LCubitalFossa', 'L_Elbow', 'LOlecranon'],
    'RElbow':       ['RElbow', 'RELB', 'RCubitalFossa', 'R_Elbow', 'ROlecranon'],
    'LWrist':       ['LWrist', 'LWRB', 'LWRA', 'L_Wrist'],
    'RWrist':       ['RWrist', 'RWRB', 'RWRA', 'R_Wrist'],
    'LHip':         ['LHip', 'LASI', 'L_Hip', 'LPSI'],
    'RHip':         ['RHip', 'RASI', 'R_Hip', 'RPSI'],
    'LKnee':        ['LKnee', 'LKNE', 'L_Knee'],
    'RKnee':        ['RKnee', 'RKNE', 'R_Knee'],
    'LAnkle':       ['LAnkle', 'LANK', 'L_Ankle', 'LMalleolus'],
    'RAnkle':       ['RAnkle', 'RANK', 'R_Ankle', 'RMalleolus'],
    'LBigToe':      ['LBigToe', 'LTOE', 'L_Toe', 'LToe1'],
    'RBigToe':      ['RBigToe', 'RTOE', 'R_Toe', 'RToe1'],
    'LHeel':        ['LHeel', 'LHEE', 'L_Heel'],
    'RHeel':        ['RHeel', 'RHEE', 'R_Heel'],
}
# Build reverse lookup: any alias → canonical name
_ALIAS_REV = {}
for _can, _lst in _ALIASES.items():
    for _a in _lst:
        _ALIAS_REV[_a] = _can


def parse_trc(path):
    """Parse TRC file. Returns (fps, {marker_name: (T,3) array in metres})."""
    with open(path, 'r') as f:
        lines = f.readlines()

    # Row 1 (idx 1): DataRate  CameraRate  NumFrames  NumMarkers  Units  ...
    meta = lines[2].strip().split('\t')
    fps      = float(meta[0])
    n_frames = int(meta[2])
    n_markers = int(meta[3])
    units    = meta[4].strip().lower()

    # Row 2 (idx 3): Frame#  Time  MarkerA  [empty] [empty]  MarkerB ...
    name_cols = lines[3].strip().split('\t')
    marker_names = []
    for i, col in enumerate(name_cols):
        if i < 2:
            continue
        col = col.strip()
        if col:                       # non-empty → this column is a marker name
            marker_names.append(col)  # appears every 3 columns (X, Y, Z)

    # Data starts at line index 6 (after blank line at idx 5)
    n_data_cols = 2 + n_markers * 3
    raw = np.full((n_frames, n_data_cols), np.nan)
    row = 0
    for line in lines[6:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split('\t')
        for j, p in enumerate(parts[:n_data_cols]):
            try:
                raw[row, j] = float(p)
            except ValueError:
                pass
        row += 1
        if row >= n_frames:
            break

    scale = {'mm': 1e-3, 'cm': 1e-2, 'm': 1.0}.get(units, 1.0)
    marker_data = {}
    for i, name in enumerate(marker_names):
        c = 2 + i * 3
        marker_data[name] = raw[:row, c:c + 3] * scale

    return fps, marker_data


def _resolve_marker(name, available):
    """Find a matching marker in the available set, trying aliases."""
    if name in available:
        return name
    canonical = _ALIAS_REV.get(name, name)
    for alias in _ALIASES.get(canonical, []):
        if alias in available:
            return alias
    return None


def trc_to_joints(marker_data):
    """Map TRC markers to (T, 22, 3) joint positions."""
    available = set(marker_data.keys())
    T = next(iter(marker_data.values())).shape[0]
    positions = np.full((T, 22, 3), np.nan)

    for jidx, wanted in TRC_JOINT_MAP.items():
        resolved = []
        for m in wanted:
            r = _resolve_marker(m, available)
            if r is not None:
                resolved.append(r)
        if not resolved:
            print(f"  WARNING: joint {jidx} — no marker found (wanted: {wanted})")
            continue
        stacked = np.stack([marker_data[r] for r in resolved])  # (N, T, 3)
        positions[:, jidx, :] = np.nanmean(stacked, axis=0)

    return positions


# ══════════════════════════════════════════════════════════════════════════════
#  MOT + OSIM  FORWARD KINEMATICS
# ══════════════════════════════════════════════════════════════════════════════

def _rot_aa(axis, angle_rad):
    """3×3 rotation matrix from unit axis vector and angle in radians."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    t = 1.0 - c
    x, y, z = axis
    return np.array([
        [t*x*x + c,    t*x*y - s*z,  t*x*z + s*y],
        [t*x*y + s*z,  t*y*y + c,    t*y*z - s*x],
        [t*x*z - s*y,  t*y*z + s*x,  t*z*z + c  ],
    ])


def parse_mot(path):
    """Parse OpenSim MOT file.
    Returns (fps, {col_name: np.ndarray of length T}, in_degrees_flag)."""
    with open(path) as f:
        lines = f.readlines()

    in_header = True
    in_degrees = True
    col_names = None
    rows = []

    for line in lines:
        s = line.strip()
        if in_header:
            if s.lower().startswith('indegrees'):
                in_degrees = 'yes' in s.lower()
            if s == 'endheader':
                in_header = False
            continue
        if col_names is None:
            col_names = s.split()
            continue
        parts = s.split()
        if parts:
            rows.append([float(v) for v in parts])

    arr = np.array(rows)           # (T, ncols)
    T = arr.shape[0]
    dt = arr[1, 0] - arr[0, 0] if T > 1 else 1.0 / 30.0
    fps = 1.0 / dt
    data = {col_names[j]: arr[:, j] for j in range(len(col_names))}
    return fps, data, in_degrees


def parse_osim_offsets(osim_path):
    """
    Extract PhysicalOffsetFrame translations from each joint in the JointSet.
    Returns {joint_name: (parent_offset_vec3, child_offset_vec3)}.
    parent_offset = joint centre expressed in parent body frame.
    child_offset  = joint centre expressed in child body frame (usually zero).
    """
    tree = ET.parse(osim_path)
    root_el = tree.getroot()
    joint_set = root_el.find('.//JointSet/objects')
    offsets = {}
    for joint in joint_set:
        jname = joint.get('name')
        frames = joint.find('frames')
        if frames is None:
            continue
        pf_list = list(frames)
        def _translation(pf):
            t = pf.find('translation')
            return np.array([float(x) for x in t.text.split()]) if t is not None else np.zeros(3)
        parent_off = _translation(pf_list[0]) if len(pf_list) >= 1 else np.zeros(3)
        child_off  = _translation(pf_list[1]) if len(pf_list) >= 2 else np.zeros(3)
        offsets[jname] = (parent_off, child_off)
    return offsets


def mot_osim_to_joints(mot_path, osim_path):
    """
    Forward kinematics from MOT joint angles + OSIM segment offsets.
    Returns (fps, positions) where positions is (T, 22, 3) in metres.
    """
    fps, dof, in_degrees = parse_mot(mot_path)
    joff = parse_osim_offsets(osim_path)

    def _dof(name, default_zero=True):
        """Fetch a DOF column; convert degrees→radians if needed."""
        arr = dof.get(name, np.zeros(T) if default_zero else None)
        if arr is None:
            raise KeyError(f"DOF '{name}' not found in MOT file")
        return np.deg2rad(arr) if in_degrees else arr

    T = len(next(iter(dof.values())))

    # ── Joint offsets (fall back to Rajagopal-model defaults) ───────────────
    def _off(name, default_parent, default_child=None):
        p, c = joff.get(name, (np.array(default_parent),
                                np.zeros(3) if default_child is None
                                else np.array(default_child)))
        return p, c

    hip_r_in_pelvis,  _ = _off('hip_r',           [-0.0707, -0.0661,  0.0835])
    hip_l_in_pelvis,  _ = _off('hip_l',           [-0.0707, -0.0661, -0.0835])
    back_in_pelvis,   _ = _off('back',             [-0.1007,  0.0815,  0.0   ])
    knee_r_in_femur,  _ = _off('walker_knee_r',   [-0.00809,-0.40796,-0.00275])
    knee_l_in_femur,  _ = _off('walker_knee_l',   [-0.00809,-0.40796, 0.00275])
    ankle_r_in_tibia, _ = _off('ankle_r',         [ 0.0,    -0.430,   0.0   ])
    ankle_l_in_tibia, _ = _off('ankle_l',         [ 0.0,    -0.430,   0.0   ])
    # talus → calcn offset + calcn → toes offset (combined for foot endpoint)
    sub_r,            _ = _off('subtalar_r',       [-0.04877,-0.04195, 0.00792])
    sub_l,            _ = _off('subtalar_l',       [-0.04877,-0.04195,-0.00792])
    toe_r,            _ = _off('mtp_r',            [ 0.1788, -0.002,   0.00108])
    toe_l,            _ = _off('mtp_l',            [ 0.1788, -0.002,  -0.00108])
    neck_in_torso,    _ = _off('head_torso',       [ 0.0,     0.5415,  0.0   ])
    sdr_r_in_torso,   _ = _off('acromial_r',       [ 0.00316, 0.3715,  0.17  ])
    sdr_l_in_torso,   _ = _off('acromial_l',       [ 0.00316, 0.3715, -0.17  ])
    elb_r_in_hum,     _ = _off('elbow_r',          [ 0.01314,-0.28627,-0.00959])
    elb_l_in_hum,     _ = _off('elbow_l',          [ 0.01314,-0.28627, 0.00959])
    rad_r_in_ulna,    _ = _off('radioulnar_r',     [-0.00673,-0.01301, 0.02608])
    rad_l_in_ulna,    _ = _off('radioulnar_l',     [-0.00673,-0.01301,-0.02608])
    wri_r_in_rad,     _ = _off('wrist_r',          [-0.00880,-0.23584, 0.01361])
    wri_l_in_rad,     _ = _off('wrist_l',          [-0.00880,-0.23584,-0.01361])

    # Foot endpoint = talus-to-calcn + calcn-to-toe (straight sum, single rotation)
    foot_offset_r = sub_r + toe_r
    foot_offset_l = sub_l + toe_l
    # Wrist endpoint = ulna-to-radius + radius-to-wrist (pro_sup ≈ 0 → same rotation)
    wri_offset_r = rad_r_in_ulna + wri_r_in_rad
    wri_offset_l = rad_l_in_ulna + wri_l_in_rad
    # Head: ~12 cm above atlas
    head_extra = np.array([0.0, 0.12, 0.0])

    # ── DOF arrays ───────────────────────────────────────────────────────────
    tilt = _dof('pelvis_tilt');   lst = _dof('pelvis_list');  prot = _dof('pelvis_rotation')
    tx   = dof['pelvis_tx'];      ty  = dof['pelvis_ty'];     tz   = dof['pelvis_tz']
    lf   = _dof('L5_S1_Flex_Ext'); ll = _dof('L5_S1_Lat_Bending'); la = _dof('L5_S1_axial_rotation')
    nf   = _dof('neck_flexion');  nb = _dof('neck_bending');  nr   = _dof('neck_rotation')
    hfr  = _dof('hip_flexion_r'); har = _dof('hip_adduction_r'); hrr = _dof('hip_rotation_r')
    knr  = _dof('knee_angle_r');  akr = _dof('ankle_angle_r')
    hfl  = _dof('hip_flexion_l'); hal = _dof('hip_adduction_l'); hrl = _dof('hip_rotation_l')
    knl  = _dof('knee_angle_l');  akl = _dof('ankle_angle_l')
    afr  = _dof('arm_flex_r');    aar = _dof('arm_add_r');    arr_ = _dof('arm_rot_r')
    efr  = _dof('elbow_flex_r')
    afl  = _dof('arm_flex_l');    aal = _dof('arm_add_l');    arl  = _dof('arm_rot_l')
    efl  = _dof('elbow_flex_l')

    positions = np.zeros((T, 22, 3), dtype=np.float64)

    for i in range(T):
        # ── Pelvis ──────────────────────────────────────────────────────────
        pelvis_pos = np.array([tx[i], ty[i], tz[i]])
        # OpenSim pelvis SpatialTransform: rot1=Z(tilt), rot2=X(list), rot3=Y(rotation)
        R_pelvis = (_rot_aa([0,0,1], tilt[i])
                    @ _rot_aa([1,0,0], lst[i])
                    @ _rot_aa([0,1,0], prot[i]))

        # ── Spine / torso ────────────────────────────────────────────────────
        back_pos = pelvis_pos + R_pelvis @ back_in_pelvis
        R_torso  = (R_pelvis
                    @ _rot_aa([0,0,1], lf[i])
                    @ _rot_aa([1,0,0], ll[i])
                    @ _rot_aa([0,1,0], la[i]))

        neck_pos = back_pos + R_torso @ neck_in_torso
        R_neck   = (R_torso
                    @ _rot_aa([0,0,1], nf[i])
                    @ _rot_aa([1,0,0], nb[i])
                    @ _rot_aa([0,1,0], nr[i]))
        head_pos = neck_pos + R_neck @ head_extra

        # ── Right leg ────────────────────────────────────────────────────────
        hip_r_pos  = pelvis_pos + R_pelvis @ hip_r_in_pelvis
        R_femur_r  = (R_pelvis
                      @ _rot_aa([0,0,1], hfr[i])
                      @ _rot_aa([1,0,0], har[i])
                      @ _rot_aa([0,1,0], hrr[i]))

        knee_r_pos  = hip_r_pos  + R_femur_r  @ knee_r_in_femur
        R_tibia_r   = R_femur_r  @ _rot_aa([0,0,1], knr[i])

        ankle_r_pos = knee_r_pos + R_tibia_r  @ ankle_r_in_tibia
        R_talus_r   = R_tibia_r  @ _rot_aa([0,0,1], akr[i])

        foot_r_pos  = ankle_r_pos + R_talus_r  @ foot_offset_r

        # ── Left leg ─────────────────────────────────────────────────────────
        hip_l_pos  = pelvis_pos + R_pelvis @ hip_l_in_pelvis
        R_femur_l  = (R_pelvis
                      @ _rot_aa([0,0,1], hfl[i])
                      @ _rot_aa([1,0,0], hal[i])
                      @ _rot_aa([0,1,0], hrl[i]))

        knee_l_pos  = hip_l_pos  + R_femur_l  @ knee_l_in_femur
        R_tibia_l   = R_femur_l  @ _rot_aa([0,0,1], knl[i])

        ankle_l_pos = knee_l_pos + R_tibia_l  @ ankle_l_in_tibia
        R_talus_l   = R_tibia_l  @ _rot_aa([0,0,1], akl[i])

        foot_l_pos  = ankle_l_pos + R_talus_l  @ foot_offset_l

        # ── Right arm ────────────────────────────────────────────────────────
        sdr_r_pos  = back_pos  + R_torso  @ sdr_r_in_torso
        R_hum_r    = (R_torso
                      @ _rot_aa([0,0,1], afr[i])
                      @ _rot_aa([1,0,0], aar[i])
                      @ _rot_aa([0,1,0], arr_[i]))

        elb_r_pos  = sdr_r_pos + R_hum_r  @ elb_r_in_hum
        R_ulna_r   = R_hum_r   @ _rot_aa([0,0,1], efr[i])

        wri_r_pos  = elb_r_pos + R_ulna_r  @ wri_offset_r

        # ── Left arm ─────────────────────────────────────────────────────────
        sdr_l_pos  = back_pos  + R_torso  @ sdr_l_in_torso
        R_hum_l    = (R_torso
                      @ _rot_aa([0,0,1], afl[i])
                      @ _rot_aa([1,0,0], aal[i])
                      @ _rot_aa([0,1,0], arl[i]))

        elb_l_pos  = sdr_l_pos + R_hum_l  @ elb_l_in_hum
        R_ulna_l   = R_hum_l   @ _rot_aa([0,0,1], efl[i])

        wri_l_pos  = elb_l_pos + R_ulna_l  @ wri_offset_l

        # ── Spine joints (interpolated along pelvis→back→neck) ───────────────
        spine1   = pelvis_pos * 0.6 + back_pos * 0.4
        spine2   = back_pos
        spine3   = back_pos  * 0.6 + neck_pos * 0.4
        l_collar = back_pos  + R_torso @ (sdr_l_in_torso * 0.5)
        r_collar = back_pos  + R_torso @ (sdr_r_in_torso * 0.5)

        positions[i] = [
            pelvis_pos,   # 0  pelvis
            hip_l_pos,    # 1  l_hip
            hip_r_pos,    # 2  r_hip
            spine1,       # 3  spine1
            knee_l_pos,   # 4  l_knee
            knee_r_pos,   # 5  r_knee
            spine2,       # 6  spine2 (L5/S1 joint)
            ankle_l_pos,  # 7  l_ankle
            ankle_r_pos,  # 8  r_ankle
            spine3,       # 9  spine3 (upper lumbar)
            foot_l_pos,   # 10 l_foot
            foot_r_pos,   # 11 r_foot
            neck_pos,     # 12 neck (atlas)
            l_collar,     # 13 l_collar
            r_collar,     # 14 r_collar
            head_pos,     # 15 head
            sdr_l_pos,    # 16 l_shoulder
            sdr_r_pos,    # 17 r_shoulder
            elb_l_pos,    # 18 l_elbow
            elb_r_pos,    # 19 r_elbow
            wri_l_pos,    # 20 l_wrist
            wri_r_pos,    # 21 r_wrist
        ]

    return fps, positions


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED  PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def interpolate_nans(positions):
    """Per-joint per-axis linear interpolation of NaN (occluded) samples."""
    out = positions.copy()
    T   = out.shape[0]
    xs  = np.arange(T)
    for j in range(out.shape[1]):
        for c in range(3):
            y    = out[:, j, c]
            nans = np.isnan(y)
            if not np.any(nans):
                continue
            if np.all(nans):
                print(f"  WARNING: joint {j} axis {c} is entirely NaN — filling with 0")
                out[:, j, c] = 0.0
            else:
                out[:, j, c] = np.interp(xs, xs[~nans], y[~nans])
    return out


def resample_to_fps(positions, src_fps, tgt_fps=TARGET_FPS):
    """Temporal resample (T, J, C) from src_fps to tgt_fps using linear interpolation.

    scipy.signal.resample (FFT-based) treats signals as periodic; for non-periodic
    walking/work motions this introduces a large time offset in the output (frame 0 of
    the resampled signal no longer corresponds to frame 0 of the source).  Linear
    interpolation avoids this artefact and is sufficient for mocap signals that are
    already smooth at the source frame rate.
    """
    T = positions.shape[0]
    T_new = max(2, int(round(T * tgt_fps / src_fps)))
    if T_new == T:
        return positions
    t_src = np.linspace(0.0, 1.0, T)
    t_dst = np.linspace(0.0, 1.0, T_new)
    J, C = positions.shape[1], positions.shape[2]
    out = np.empty((T_new, J, C), dtype=positions.dtype)
    for j in range(J):
        for c in range(C):
            out[:, j, c] = np.interp(t_dst, t_src, positions[:, j, c])
    return out


def preprocess(positions):
    """
    Floor-align, XZ-centre pelvis at t=0, and rotate so the subject's
    initial facing direction is +Z  (HumanML3D convention).
    """
    pos = positions.copy()

    # 1. Floor
    floor_y = pos.min(axis=0).min(axis=0)[1]
    pos[:, :, 1] -= floor_y

    # 2. XZ-centre on pelvis at first frame
    root_xz = pos[0, 0] * np.array([1.0, 0.0, 1.0])
    pos -= root_xz

    # 3. Rotate to face +Z
    r_hip = pos[0, FACE_JOINT_IDX[0]]
    l_hip = pos[0, FACE_JOINT_IDX[1]]
    r_sdr = pos[0, FACE_JOINT_IDX[2]]
    l_sdr = pos[0, FACE_JOINT_IDX[3]]
    across = (r_hip - l_hip) + (r_sdr - l_sdr)
    across /= np.linalg.norm(across) + 1e-8
    forward = np.cross(np.array([0.0, 1.0, 0.0]), across)
    forward /= np.linalg.norm(forward) + 1e-8

    q = qbetween_np(forward[None], np.array([[0.0, 0.0, 1.0]]))   # (1, 4)
    q_tiled = np.tile(q[:, None, :], (pos.shape[0], pos.shape[1], 1))
    pos = qrot_np(q_tiled, pos)

    return pos


def to_features_and_save(positions, out_path, label):
    """Run extract_features on (T, 22, 3) positions and save (T-1, 263) NPY."""
    pos_f32 = positions.astype(np.float32)
    print(f"  [{label}] Running extract_features on {pos_f32.shape[0]} frames …")
    feats = extract_features(
        pos_f32,
        FEET_THRE,
        N_RAW_OFFSETS,
        t2m_kinematic_chain,
        FACE_JOINT_IDX,
        FID_R,
        FID_L,
    ).astype(np.float32)
    np.save(out_path, feats)
    print(f"  Saved → {out_path}   shape={feats.shape}  dtype=float32")
    return feats


# ══════════════════════════════════════════════════════════════════════════════
#  TOP-LEVEL  CONVERTERS
# ══════════════════════════════════════════════════════════════════════════════

def convert_trc(trc_path, out_path):
    print(f"\n=== TRC → NPY ===")
    print(f"  Parsing: {trc_path}")
    fps, marker_data = parse_trc(trc_path)
    n_frames = next(iter(marker_data.values())).shape[0]
    print(f"  {len(marker_data)} markers  {fps:.1f} Hz  {n_frames} frames")

    positions = trc_to_joints(marker_data)
    positions = interpolate_nans(positions)

    if np.isnan(positions).any():
        print("  WARNING: residual NaN after interpolation — zeroing")
        np.nan_to_num(positions, copy=False)

    print(f"  Resampling {fps:.1f} → {TARGET_FPS:.1f} Hz …")
    positions = resample_to_fps(positions, fps)

    positions = preprocess(positions)
    return to_features_and_save(positions, out_path, 'TRC')


def convert_mot(mot_path, osim_path, out_path):
    print(f"\n=== MOT+OSIM → NPY ===")
    print(f"  MOT:  {mot_path}")
    print(f"  OSIM: {osim_path}")
    fps, positions = mot_osim_to_joints(mot_path, osim_path)
    print(f"  FK done: {positions.shape[0]} frames  {fps:.1f} Hz")

    print(f"  Resampling {fps:.1f} → {TARGET_FPS:.1f} Hz …")
    positions = resample_to_fps(positions, fps)

    positions = preprocess(positions)
    return to_features_and_save(positions, out_path, 'MOT')


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description='Convert TRC or MOT+OSIM mocap to MotionGPT3 NPY format.')
    p.add_argument('--trc',  metavar='FILE', help='TRC marker file (recommended input)')
    p.add_argument('--mot',  metavar='FILE', help='OpenSim MOT coordinates file')
    p.add_argument('--osim', metavar='FILE', help='OpenSim OSIM model file (required with --mot)')
    p.add_argument('--out',  metavar='FILE', default=None,
                   help='Output .npy path (default: <input_stem>_motiongpt3.npy)')
    args = p.parse_args()

    if not args.trc and not args.mot:
        p.error('Provide at least one of --trc or --mot (+ --osim).')

    if args.trc:
        stem = os.path.splitext(os.path.basename(args.trc))[0]
        out  = args.out or f"{stem}_motiongpt3.npy"
        convert_trc(args.trc, out)

    if args.mot:
        if not args.osim:
            p.error('--mot requires --osim.')
        stem = os.path.splitext(os.path.basename(args.mot))[0]
        out  = args.out or f"{stem}_motiongpt3.npy"
        convert_mot(args.mot, args.osim, out)


if __name__ == '__main__':
    main()
