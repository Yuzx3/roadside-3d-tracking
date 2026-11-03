# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import math
import cv2
import numpy as np

from utils.utils import orientation_similarity


# =========================================================
# Basic utilities
# =========================================================
def _wrap_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _yaw_diff(yaw1, yaw2, flip_tolerant=True):
    diff = abs(_wrap_pi(yaw1 - yaw2))

    if flip_tolerant:
        # Vehicle heading may flip by pi in roadside 3D detection.
        diff = min(diff, abs(np.pi - diff))

    return float(diff)


def _pose_to_bev_corners(pose):
    """
    pose: [x, y, z, l, w, h, yaw]
    return: 4x2 BEV corners
    """

    x, y, _, l, w, _, yaw = pose[:7]

    l = float(l)
    w = float(w)
    yaw = float(yaw)

    corners = np.array(
        [
            [l / 2.0, w / 2.0],
            [l / 2.0, -w / 2.0],
            [-l / 2.0, -w / 2.0],
            [-l / 2.0, w / 2.0],
        ],
        dtype=np.float32,
    )

    c = np.cos(yaw)
    s = np.sin(yaw)

    rot = np.array(
        [
            [c, -s],
            [s, c],
        ],
        dtype=np.float32,
    )

    corners = corners @ rot.T
    corners[:, 0] += float(x)
    corners[:, 1] += float(y)

    return corners


def _cached_bev_corners(box, pose, full_3d=False):
    """Cache box corners on the frame-local BBox object.

    A detection or predicted track box participates in several candidate
    pairs in the same frame. Its corners depend only on its pose, so computing
    them once is exactly equivalent to rebuilding them for every pair.
    """
    pose_key = tuple(float(value) for value in np.asarray(pose[:7]).reshape(-1))
    cache_name = "_full3d_bev_corner_cache" if full_3d else "_rsiou_bev_corner_cache"
    cache = getattr(box, cache_name, None)
    if cache is None or cache[0] != pose_key:
        if full_3d:
            corners = box.transform_3dbox2corners(pose)[[2, 3, 7, 6], 0:2]
        else:
            corners = _pose_to_bev_corners(pose)
        cache = (pose_key, corners)
        setattr(box, cache_name, cache)
    return cache[1]


def _project_interval(points, axis, origin=None):
    """
    Project points onto a given axis.
    """

    points = np.asarray(points, dtype=np.float32)
    axis = np.asarray(axis, dtype=np.float32)

    if origin is None:
        origin = np.zeros(2, dtype=np.float32)
    else:
        origin = np.asarray(origin, dtype=np.float32)

    vals = (points - origin.reshape(1, 2)) @ axis.reshape(2, 1)
    vals = vals.reshape(-1)

    return float(np.min(vals)), float(np.max(vals))


def _interval_iou(interval1, interval2, eps=1e-6):
    """
    1D IoU for two intervals.
    """

    a1, a2 = interval1
    b1, b2 = interval2

    inter = max(0.0, min(a2, b2) - max(a1, b1))
    union = max(a2, b2) - min(a1, b1)

    if union <= eps:
        return 0.0, union

    return float(inter / (union + eps)), float(union)


def _valid_rv_camera(box_trk, box_det, cfg=None):
    """
    Roadside data may not use CAM_FRONT.
    By default, camera type check is disabled.
    """

    if cfg is None:
        return True

    rv_cam_cfg = cfg.get("RV_CAMERA_CHECK", {})
    enable_check = bool(rv_cam_cfg.get("ENABLE", False))

    if not enable_check:
        return True

    allowed = rv_cam_cfg.get("ALLOWED_CAMERA_TYPES", ["CAM_FRONT"])

    trk_cam = getattr(box_trk.bboxes[-1], "camera_type", None)
    det_cam = getattr(box_det, "camera_type", None)

    if trk_cam is None or det_cam is None:
        return True

    return trk_cam in allowed and det_cam in allowed


# =========================================================
# Original BEV IoU / RO-GDIOU
# =========================================================
def cal_rotation_iou_inbev(pose1, pose2):
    # pose : xyz_lwh_yaw
    box1 = np.array([pose1[0], pose1[1], pose1[3], pose1[4], pose1[6] * 180 / np.pi])
    box2 = np.array([pose2[0], pose2[1], pose2[3], pose2[4], pose2[6] * 180 / np.pi])

    base_xy = np.array(box1[:2])

    box1[:2] -= base_xy
    box2[:2] -= base_xy

    area1 = pose1[3] * pose1[4]
    area2 = pose2[3] * pose2[4]

    box1_inp = ((box1[0], box1[1]), (box1[2], box1[3]), box1[4])
    box2_inp = ((box2[0], box2[1]), (box2[2], box2[3]), box2[4])

    int_pts = cv2.rotatedRectangleIntersection(tuple(box1_inp), tuple(box2_inp))[1]

    if int_pts is not None:
        order_pts = cv2.convexHull(int_pts, returnPoints=True)
        inter_area = cv2.contourArea(order_pts)
        iou = inter_area * 1.0 / (area1 + area2 - inter_area + 1e-6)
    else:
        iou = 0.0
        inter_area = 0.0

    return float(iou), float(inter_area)


def cal_rotation_gdiou_inbev(box_trk, box_det, cfg, cal_flag=None):
    """
    Original rotation-based Generalized IoU / RO-GDIOU in BEV.
    """

    if cal_flag == "Predict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_predict
        pose2 = box_det.global_xyz_lwh_yaw
    elif cal_flag == "BackPredict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_fusion
        pose2 = box_det.global_xyz_lwh_yaw_last
    else:
        raise ValueError(f"Unexpected cal_flag value: {cal_flag}")

    bev_corners1 = _cached_bev_corners(
        box_trk.bboxes[-1], pose1, full_3d=True
    )
    bev_corners2 = _cached_bev_corners(box_det, pose2, full_3d=True)

    pose1 = np.copy(pose1)
    pose2 = np.copy(pose2)

    iou, inter_area = cal_rotation_iou_inbev(pose1, pose2)

    union_points = np.concatenate([bev_corners1, bev_corners2], axis=0).astype(
        np.float64
    )
    union_points -= pose1[:2].reshape(1, 2)

    rect = cv2.minAreaRect(union_points.astype(np.float32))
    universe_area = rect[1][0] * rect[1][1]
    universe_area = max(float(universe_area), 1e-6)

    a_area = pose1[3] * pose1[4]
    b_area = pose2[3] * pose2[4]

    union_area = a_area + b_area - inter_area
    extra_area = universe_area - union_area

    box_center_distance = (pose1[0] - pose2[0]) ** 2 + (pose1[1] - pose2[1]) ** 2
    union_distance = np.linalg.norm(np.array(rect[1])) ** 2
    union_distance = max(float(union_distance), 1e-6)

    category_num = cfg["CATEGORY_MAP_TO_NUMBER"][box_trk.bboxes[-1].category]

    w1 = cfg["THRESHOLD"]["BEV"]["WEIGHT_RO_GDIOU"][category_num]["w1"]
    w2 = cfg["THRESHOLD"]["BEV"]["WEIGHT_RO_GDIOU"][category_num]["w2"]

    ro_gdiou = (
        iou
        - w1 * extra_area / universe_area
        - w2 * box_center_distance / union_distance
    )

    return float(ro_gdiou)


# =========================================================
# Roadside RSIoU / RTDIoU
# =========================================================
def cal_pose_rsiou_inbev(pose1, pose2, cfg=None, corners1=None, corners2=None):
    """
    Roadside Similarity IoU, RSIoU.

    pose1, pose2:
        [x, y, z, l, w, h, yaw]

    RSIoU =
        lambda_a * IoU_bev
      + lambda_r * IoU_radial
      + lambda_t * IoU_tangential
      - lambda_g * GIoU_penalty
      - lambda_d * radial_tangential_center_penalty
      - lambda_yaw * yaw_flip_robust_penalty

    This metric is designed for roadside view:
        - radial direction: sensor-to-target line-of-sight
        - tangential direction: perpendicular to line-of-sight
    """

    eps = 1e-6

    pose1 = np.asarray(pose1[:7], dtype=np.float32)
    pose2 = np.asarray(pose2[:7], dtype=np.float32)

    if cfg is None:
        rsiou_cfg = {}
    else:
        rsiou_cfg = cfg.get("RSIOU", {})

    sensor_x = float(rsiou_cfg.get("SENSOR_X", 0.0))
    sensor_y = float(rsiou_cfg.get("SENSOR_Y", 0.0))
    sensor_xy = np.array([sensor_x, sensor_y], dtype=np.float32)

    lambda_area = float(rsiou_cfg.get("LAMBDA_AREA", 0.50))
    lambda_radial = float(rsiou_cfg.get("LAMBDA_RADIAL", 0.20))
    lambda_tangent = float(rsiou_cfg.get("LAMBDA_TANGENTIAL", 0.30))
    lambda_giou = float(rsiou_cfg.get("LAMBDA_GIOU", 0.20))
    lambda_center = float(rsiou_cfg.get("LAMBDA_CENTER", 0.20))
    lambda_yaw = float(rsiou_cfg.get("LAMBDA_YAW", 0.10))
    tangent_k = float(rsiou_cfg.get("TANGENTIAL_CENTER_K", 1.5))
    yaw_flip_tolerant = bool(rsiou_cfg.get("YAW_FLIP_TOLERANT", True))

    # ---------------------------------------------------------
    # 1. Original rotated BEV IoU
    # ---------------------------------------------------------
    iou_bev, inter_area = cal_rotation_iou_inbev(pose1, pose2)

    area1 = max(float(pose1[3] * pose1[4]), eps)
    area2 = max(float(pose2[3] * pose2[4]), eps)
    union_area = max(area1 + area2 - inter_area, eps)

    # ---------------------------------------------------------
    # 2. BEV corners and enclosing rectangle penalty
    # ---------------------------------------------------------
    if corners1 is None:
        corners1 = _pose_to_bev_corners(pose1)
    if corners2 is None:
        corners2 = _pose_to_bev_corners(pose2)

    union_points = np.concatenate([corners1, corners2], axis=0).astype(np.float32)
    base = pose1[:2].reshape(1, 2)
    rect = cv2.minAreaRect((union_points - base).astype(np.float32))

    enclosing_area = float(rect[1][0] * rect[1][1])
    enclosing_area = max(enclosing_area, eps)

    giou_penalty = max(enclosing_area - union_area, 0.0) / (enclosing_area + eps)

    # ---------------------------------------------------------
    # 3. Radial and tangential unit vectors
    # ---------------------------------------------------------
    c1 = pose1[:2]
    c2 = pose2[:2]
    c_mean = 0.5 * (c1 + c2)

    radial_vec = c_mean - sensor_xy
    radial_norm = float(np.linalg.norm(radial_vec))

    if radial_norm < eps:
        e_r = np.array([1.0, 0.0], dtype=np.float32)
    else:
        e_r = radial_vec / radial_norm

    e_t = np.array([-e_r[1], e_r[0]], dtype=np.float32)

    # ---------------------------------------------------------
    # 4. 1D radial IoU and tangential IoU
    # ---------------------------------------------------------
    r_interval1 = _project_interval(corners1, e_r, sensor_xy)
    r_interval2 = _project_interval(corners2, e_r, sensor_xy)
    iou_radial, union_len_r = _interval_iou(r_interval1, r_interval2, eps)

    t_interval1 = _project_interval(corners1, e_t, sensor_xy)
    t_interval2 = _project_interval(corners2, e_t, sensor_xy)
    iou_tangent, union_len_t = _interval_iou(t_interval1, t_interval2, eps)

    union_len_r = max(union_len_r, eps)
    union_len_t = max(union_len_t, eps)

    # ---------------------------------------------------------
    # 5. Radial-tangential anisotropic center penalty
    # ---------------------------------------------------------
    delta_c = c1 - c2

    delta_r = abs(float(delta_c @ e_r))
    delta_t = abs(float(delta_c @ e_t))

    center_penalty = (
        (delta_r ** 2) / (union_len_r ** 2 + eps)
        + tangent_k * (delta_t ** 2) / (union_len_t ** 2 + eps)
    )

    # ---------------------------------------------------------
    # 6. Yaw flip-robust penalty
    # ---------------------------------------------------------
    yaw_diff = _yaw_diff(float(pose1[6]), float(pose2[6]), yaw_flip_tolerant)
    yaw_penalty = min(yaw_diff / (np.pi / 2.0 + eps), 1.0)

    # ---------------------------------------------------------
    # 7. Final RSIoU
    # ---------------------------------------------------------
    rsiou = (
        lambda_area * iou_bev
        + lambda_radial * iou_radial
        + lambda_tangent * iou_tangent
        - lambda_giou * giou_penalty
        - lambda_center * center_penalty
        - lambda_yaw * yaw_penalty
    )

    return float(rsiou)


def cal_rotation_rsiou_inbev(box_trk, box_det, cfg, cal_flag=None):
    """
    RSIoU for a trajectory box and a detection box.
    """

    if cal_flag == "Predict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_predict
        pose2 = box_det.global_xyz_lwh_yaw
    elif cal_flag == "BackPredict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_fusion
        pose2 = box_det.global_xyz_lwh_yaw_last
    else:
        raise ValueError(f"Unexpected cal_flag value: {cal_flag}")

    corners1 = _cached_bev_corners(box_trk.bboxes[-1], pose1)
    corners2 = _cached_bev_corners(box_det, pose2)
    return cal_pose_rsiou_inbev(
        pose1, pose2, cfg, corners1=corners1, corners2=corners2
    )


def cal_rotation_rogdiou_rsiou_inbev(box_trk, box_det, cfg, cal_flag=None):
    """
    Fusion similarity:
        S = alpha * RO-GDIOU + (1 - alpha) * RSIoU

    This is safer than directly replacing RO-GDIOU.
    """

    rsiou_cfg = cfg.get("RSIOU", {})
    alpha = float(rsiou_cfg.get("ALPHA_RO_GDIOU", 0.8))

    ro_gdiou = cal_rotation_gdiou_inbev(box_trk, box_det, cfg, cal_flag)
    rsiou = cal_rotation_rsiou_inbev(box_trk, box_det, cfg, cal_flag)

    score = alpha * ro_gdiou + (1.0 - alpha) * rsiou

    return float(score)


def cal_uncertainty_roadside_geometry_inbev(box_trk, box_det, cfg, cal_flag=None, overlap_raw=None):
    """
    URG-Match similarity: Uncertainty-aware Roadside Geometry.

    This first-stage association score treats BEV matching as a local
    geometric likelihood problem instead of a fixed IoU fusion. Roadside
    depth/range noise is anisotropic: radial errors along the sensor-target
    ray are usually larger than tangential errors. Therefore the motion term
    uses a range-dependent radial covariance and a stricter tangential
    covariance.

    Return value is a similarity in [0, 1]; matching.py converts it to
    cost by `1 - similarity`.
    """

    if cal_flag == "Predict":
        pose1 = np.asarray(box_trk.bboxes[-1].global_xyz_lwh_yaw_predict[:7], dtype=np.float32)
        pose2 = np.asarray(box_det.global_xyz_lwh_yaw[:7], dtype=np.float32)
    elif cal_flag == "BackPredict":
        pose1 = np.asarray(box_trk.bboxes[-1].global_xyz_lwh_yaw_fusion[:7], dtype=np.float32)
        pose2 = np.asarray(box_det.global_xyz_lwh_yaw_last[:7], dtype=np.float32)
    else:
        raise ValueError(f"Unexpected cal_flag value: {cal_flag}")

    urg_cfg = cfg.get("URG_MATCH", {})
    sensor_x = float(urg_cfg.get("SENSOR_X", 0.0))
    sensor_y = float(urg_cfg.get("SENSOR_Y", 0.0))
    sensor_xy = np.array([sensor_x, sensor_y], dtype=np.float32)

    center1 = pose1[:2]
    center2 = pose2[:2]
    mid = 0.5 * (center1 + center2)
    ray = mid - sensor_xy
    range_m = float(np.linalg.norm(ray))
    if range_m < 1e-3:
        e_r = np.array([1.0, 0.0], dtype=np.float32)
    else:
        e_r = ray / range_m
    e_t = np.array([-e_r[1], e_r[0]], dtype=np.float32)

    delta = center2 - center1
    radial_residual = float(delta @ e_r)
    tangent_residual = float(delta @ e_t)

    miss_age = float(getattr(box_trk, "unmatch_length", 0))
    det_score = float(np.clip(getattr(box_det, "det_score", 1.0), 0.01, 1.0))

    sigma_radial = (
        float(urg_cfg.get("SIGMA_RADIAL_BASE", 1.6))
        + float(urg_cfg.get("SIGMA_RADIAL_RANGE", 0.075)) * range_m
        + float(urg_cfg.get("SIGMA_RADIAL_MISS", 0.20)) * miss_age
    )
    sigma_tangent = (
        float(urg_cfg.get("SIGMA_TANGENT_BASE", 0.85))
        + float(urg_cfg.get("SIGMA_TANGENT_RANGE", 0.018)) * range_m
        + float(urg_cfg.get("SIGMA_TANGENT_MISS", 0.08)) * miss_age
    )
    sigma_radial = max(sigma_radial, 1e-3)
    sigma_tangent = max(sigma_tangent, 1e-3)

    mahal = (
        (radial_residual / sigma_radial) ** 2
        + (tangent_residual / sigma_tangent) ** 2
    )
    motion_score = math.exp(-0.5 * min(mahal, 60.0))

    # Shape likelihood based on relative scale instead of absolute size.
    size1 = np.maximum(np.asarray(pose1[3:6], dtype=np.float32), 1e-3)
    size2 = np.maximum(np.asarray(pose2[3:6], dtype=np.float32), 1e-3)
    log_ratio = np.log(size2 / size1)
    shape_sigma = float(urg_cfg.get("SHAPE_LOG_SIGMA", 0.35))
    shape_score = math.exp(
        -0.5 * min(float(np.sum((log_ratio / max(shape_sigma, 1e-3)) ** 2)), 60.0)
    )

    yaw_sigma = float(urg_cfg.get("YAW_SIGMA_RAD", 0.70))
    yaw_diff = _yaw_diff(float(pose1[6]), float(pose2[6]), bool(urg_cfg.get("YAW_FLIP_TOLERANT", True)))
    yaw_score = math.exp(-0.5 * min((yaw_diff / max(yaw_sigma, 1e-3)) ** 2, 60.0))

    # Keep the original RO-GDIOU/RSIOU score as the reference scale. This is
    # important because downstream topology and recovery gates were tuned on
    # the original similarity range.
    if overlap_raw is None:
        overlap_raw = cal_rotation_rogdiou_rsiou_inbev(box_trk, box_det, cfg, cal_flag)
    overlap_score = float(np.clip((overlap_raw + 0.5) / 1.5, 0.0, 1.0))

    score_score = det_score ** float(urg_cfg.get("SCORE_POWER", 0.5))

    # Reliability controls how much to trust overlap. Farther and lower-score
    # detections rely more on anisotropic motion likelihood.
    range_decay = max(float(urg_cfg.get("RELIABILITY_RANGE_DECAY", 70.0)), 1e-3)
    reliability = float(np.clip(score_score * math.exp(-range_m / range_decay), 0.0, 1.0))
    overlap_scale = float(urg_cfg.get("OVERLAP_MIN_SCALE", 0.35)) + (
        1.0 - float(urg_cfg.get("OVERLAP_MIN_SCALE", 0.35))
    ) * reliability
    motion_scale = float(urg_cfg.get("MOTION_MAX_SCALE", 1.20)) - (
        float(urg_cfg.get("MOTION_MAX_SCALE", 1.20)) - 1.0
    ) * reliability

    weights = {
        "motion": float(urg_cfg.get("W_MOTION", 0.42)) * motion_scale,
        "overlap": float(urg_cfg.get("W_OVERLAP", 0.24)) * overlap_scale,
        "shape": float(urg_cfg.get("W_SHAPE", 0.12)),
        "yaw": float(urg_cfg.get("W_YAW", 0.10)),
        "score": float(urg_cfg.get("W_SCORE", 0.12)),
    }
    weight_sum = max(sum(weights.values()), 1e-6)

    likelihood_01 = (
        weights["motion"] * motion_score
        + weights["overlap"] * overlap_score
        + weights["shape"] * shape_score
        + weights["yaw"] * yaw_score
        + weights["score"] * score_score
    ) / weight_sum

    # Map the robust likelihood back to the original similarity scale. The
    # robust score is used as a conservative boost rather than a replacement:
    # clean high-overlap matches should behave like RO_GDIOU_RSIOU_3D, while
    # low-overlap-but-motion-consistent candidates under radial depth noise can
    # still be considered.
    robust_min = float(urg_cfg.get("ROBUST_SIM_MIN", -0.25))
    robust_span = float(urg_cfg.get("ROBUST_SIM_SPAN", 1.10))
    robust_sim = robust_min + robust_span * float(likelihood_01)

    trust_gate = float(urg_cfg.get("OVERLAP_TRUST_GATE", 0.35))
    high_overlap_blend = float(urg_cfg.get("HIGH_OVERLAP_BLEND", 0.10))
    low_overlap_boost = float(urg_cfg.get("LOW_OVERLAP_BOOST", 0.85))

    radial_boost_min = float(urg_cfg.get("RADIAL_BOOST_MIN", 0.80))
    tangent_boost_max = float(urg_cfg.get("TANGENT_BOOST_MAX", 1.50))
    motion_boost_min = float(urg_cfg.get("MOTION_BOOST_MIN", 0.60))
    shape_boost_min = float(urg_cfg.get("SHAPE_BOOST_MIN", 0.55))
    yaw_boost_min = float(urg_cfg.get("YAW_BOOST_MIN", 0.35))

    should_boost = (
        overlap_raw < trust_gate
        and abs(radial_residual) >= radial_boost_min
        and abs(tangent_residual) <= tangent_boost_max
        and motion_score >= motion_boost_min
        and shape_score >= shape_boost_min
        and yaw_score >= yaw_boost_min
    )

    if should_boost:
        boost = min(robust_sim, overlap_raw + low_overlap_boost)
        similarity = max(overlap_raw, boost)
    elif overlap_raw >= trust_gate:
        similarity = (1.0 - high_overlap_blend) * overlap_raw + high_overlap_blend * robust_sim
    else:
        similarity = overlap_raw

    return float(np.clip(similarity, -1.0, 1.0))


def _bev_box_covariance(pose, scale=1.0, floor=1e-4):
    """Second moment of an oriented uniform BEV rectangle."""
    length = max(float(pose[3]), 1e-3)
    width = max(float(pose[4]), 1e-3)
    yaw = float(pose[6])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    local = np.diag([length * length / 12.0, width * width / 12.0])
    covariance = max(float(scale), 0.0) * (rotation @ local @ rotation.T)
    return covariance + np.eye(2, dtype=np.float64) * float(floor)


def _roadside_measurement_covariance(center, score, miss_age, cfg):
    """Heteroscedastic radial/tangential covariance of roadside detections."""
    sensor = np.asarray([
        float(cfg.get("SENSOR_X", 0.0)),
        float(cfg.get("SENSOR_Y", 0.0)),
    ], dtype=np.float64)
    ray = np.asarray(center, dtype=np.float64) - sensor
    distance = float(np.linalg.norm(ray))
    radial = ray / distance if distance > 1e-6 else np.asarray([1.0, 0.0])
    tangent = np.asarray([-radial[1], radial[0]])
    basis = np.column_stack([radial, tangent])
    confidence_scale = 1.0 / max(float(score), float(cfg.get("MIN_SCORE", 0.20)))
    sigma_r = (
        float(cfg.get("SIGMA_RADIAL_BASE", 0.70))
        + float(cfg.get("SIGMA_RADIAL_RANGE", 0.030)) * distance
        + float(cfg.get("SIGMA_RADIAL_MISS", 0.18)) * float(miss_age)
    ) * math.sqrt(confidence_scale)
    sigma_t = (
        float(cfg.get("SIGMA_TANGENT_BASE", 0.35))
        + float(cfg.get("SIGMA_TANGENT_RANGE", 0.008)) * distance
        + float(cfg.get("SIGMA_TANGENT_MISS", 0.06)) * float(miss_age)
    ) * math.sqrt(confidence_scale)
    return basis @ np.diag([sigma_r * sigma_r, sigma_t * sigma_t]) @ basis.T


def cal_roadside_bhattacharyya_box_inbev(box_trk, box_det, cfg, cal_flag=None):
    """Roadside Anisotropic Bhattacharyya Box Similarity (RABBS).

    A track prediction and a detection are represented by oriented Gaussian
    box distributions. Their covariances combine box extent, Kalman position
    uncertainty, and range-dependent roadside measurement noise. The closed
    form Bhattacharyya coefficient is one unified similarity for center,
    scale, orientation, prediction uncertainty, and detection reliability.
    """
    if cal_flag == "Predict":
        pose_t = np.asarray(box_trk.bboxes[-1].global_xyz_lwh_yaw_predict[:7], dtype=np.float64)
        pose_d = np.asarray(box_det.global_xyz_lwh_yaw[:7], dtype=np.float64)
    elif cal_flag == "BackPredict":
        pose_t = np.asarray(box_trk.bboxes[-1].global_xyz_lwh_yaw_fusion[:7], dtype=np.float64)
        pose_d = np.asarray(box_det.global_xyz_lwh_yaw_last[:7], dtype=np.float64)
    else:
        raise ValueError(f"Unexpected cal_flag value: {cal_flag}")

    rabbs = cfg.get("RABBS", {})
    extent_scale = float(rabbs.get("BOX_COV_SCALE", 0.20))
    covariance_t = _bev_box_covariance(pose_t, extent_scale)
    covariance_d = _bev_box_covariance(pose_d, extent_scale)

    predict_covariance = getattr(box_trk, "pose_covariance_predict", None)
    if predict_covariance is None:
        predict_covariance = getattr(box_trk.bboxes[-1], "pose_covariance_predict", None)
    if predict_covariance is not None:
        predict_covariance = np.asarray(predict_covariance, dtype=np.float64)
        if predict_covariance.shape[0] >= 2 and predict_covariance.shape[1] >= 2:
            covariance_t += float(rabbs.get("KF_COV_SCALE", 0.15)) * predict_covariance[:2, :2]

    det_score = float(np.clip(getattr(box_det, "det_score", 1.0), 0.01, 1.0))
    miss_age = float(getattr(box_trk, "unmatch_length", 0))
    covariance_d += _roadside_measurement_covariance(pose_d[:2], det_score, miss_age, rabbs)

    regularizer = max(float(rabbs.get("COV_REG", 1e-3)), 1e-6)
    covariance_t += np.eye(2) * regularizer
    covariance_d += np.eye(2) * regularizer
    mean_covariance = 0.5 * (covariance_t + covariance_d)
    delta = pose_d[:2] - pose_t[:2]
    try:
        inverse = np.linalg.inv(mean_covariance)
        sign_m, logdet_m = np.linalg.slogdet(mean_covariance)
        sign_t, logdet_t = np.linalg.slogdet(covariance_t)
        sign_d, logdet_d = np.linalg.slogdet(covariance_d)
        if min(sign_m, sign_t, sign_d) <= 0:
            return 0.0
        translation = 0.125 * float(delta.T @ inverse @ delta)
        distribution = 0.5 * (logdet_m - 0.5 * (logdet_t + logdet_d))
    except np.linalg.LinAlgError:
        return 0.0

    distance = max(translation + distribution, 0.0)
    temperature = max(float(rabbs.get("TEMPERATURE", 1.0)), 1e-3)
    return float(np.clip(math.exp(-distance / temperature), 0.0, 1.0))


def cal_risk_adaptive_gaussian_geometry_inbev(
    box_trk, box_det, cfg, cal_flag=None, overlap_raw=None
):
    """Risk-Adaptive Gaussian Geometry similarity (RAGG).

    The score is a reliability-conditioned logarithmic opinion pool between
    the conventional rotated-box geometric likelihood and RABBS. Unlike an
    additive hand-tuned cost, the exponents form a normalized product of
    likelihoods. Reliable near-field observations retain geometric ordering;
    uncertain far-field observations receive more probability-model support.
    """
    if overlap_raw is None:
        overlap_raw = cal_rotation_rogdiou_rsiou_inbev(
            box_trk, box_det, cfg, cal_flag
        )
    if cal_flag == "Predict":
        pose = np.asarray(box_det.global_xyz_lwh_yaw[:7], dtype=np.float64)
    else:
        pose = np.asarray(box_det.global_xyz_lwh_yaw_last[:7], dtype=np.float64)

    ragg = cfg.get("RAGG", {})
    sensor = np.asarray(
        [float(ragg.get("SENSOR_X", 0.0)), float(ragg.get("SENSOR_Y", 0.0))],
        dtype=np.float64,
    )
    radial_range = float(np.linalg.norm(pose[:2] - sensor))
    score = float(np.clip(getattr(box_det, "det_score", 1.0), 0.01, 1.0))
    range_decay = max(float(ragg.get("RANGE_DECAY", 70.0)), 1e-3)
    reliability = float(np.clip(score * np.exp(-radial_range / range_decay), 0.0, 1.0))
    alpha_min = float(ragg.get("GEOMETRY_EXP_MIN", 0.30))
    alpha_max = float(ragg.get("GEOMETRY_EXP_MAX", 0.92))
    alpha = float(np.clip(alpha_min + (alpha_max - alpha_min) * reliability, 0.0, 1.0))

    geometry = float(
        np.clip(
            (overlap_raw - float(ragg.get("GEOMETRY_MIN", -0.50)))
            / max(float(ragg.get("GEOMETRY_SPAN", 1.50)), 1e-6),
            1e-6,
            1.0,
        )
    )
    probability = max(
        cal_roadside_bhattacharyya_box_inbev(box_trk, box_det, cfg, cal_flag),
        1e-6,
    )
    pooled = float(
        np.exp(alpha * np.log(geometry) + (1.0 - alpha) * np.log(probability))
    )
    probabilistic_similarity = (
        float(ragg.get("OUTPUT_MIN", -0.30))
        + float(ragg.get("OUTPUT_SPAN", 1.25)) * pooled
    )

    # A smooth uncertainty gate preserves well-localized geometric matches and
    # only permits a probabilistic correction when roadside reliability falls.
    correction = (1.0 - reliability) ** float(ragg.get("CORRECTION_POWER", 1.5))
    correction *= float(ragg.get("MAX_CORRECTION", 0.85))
    similarity = overlap_raw + correction * max(
        probabilistic_similarity - overlap_raw, 0.0
    )
    return float(np.clip(similarity, -1.0, 1.0))


# =========================================================
# RV / IR cost functions
# =========================================================
def cal_iou_inrv(box_trk, box_det, cfg=None, cal_flag=None):
    if not _valid_rv_camera(box_trk, box_det, cfg):
        return float("-inf")

    boxA = box_trk.bboxes[-1].x1y1x2y2
    boxB = box_det.x1y1x2y2

    boxA = [int(x) for x in boxA]
    boxB = [int(x) for x in boxB]

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    boxAArea = max(0, boxA[2] - boxA[0] + 1) * max(0, boxA[3] - boxA[1] + 1)
    boxBArea = max(0, boxB[2] - boxB[0] + 1) * max(0, boxB[3] - boxB[1] + 1)

    denom = float(boxAArea + boxBArea - interArea)

    if denom <= 1e-6:
        return 0.0

    iou = interArea / denom

    return float(iou)


def cal_giou_inrv(box_trk, box_det, cfg, cal_flag=None):
    if not _valid_rv_camera(box_trk, box_det, cfg):
        return float("-inf")

    boxA = np.array(box_trk.bboxes[-1].x1y1x2y2, dtype=np.float32)
    boxB = np.array(box_det.x1y1x2y2, dtype=np.float32)

    iou = cal_iou_inrv(box_trk, box_det, cfg)

    xA1, yA1, xA2, yA2 = boxA
    xB1, yB1, xB2, yB2 = boxB

    area_a = max(0.0, xA2 - xA1) * max(0.0, yA2 - yA1)
    area_b = max(0.0, xB2 - xB1) * max(0.0, yB2 - yB1)

    xC1 = min(xA1, xB1)
    yC1 = min(yA1, yB1)
    xC2 = max(xA2, xB2)
    yC2 = max(yA2, yB2)

    area_c = max(0.0, xC2 - xC1) * max(0.0, yC2 - yC1)

    xI1 = max(xA1, xB1)
    yI1 = max(yA1, yB1)
    xI2 = min(xA2, xB2)
    yI2 = min(yA2, yB2)

    inter = max(0.0, xI2 - xI1) * max(0.0, yI2 - yI1)
    union = area_a + area_b - inter

    if area_c <= 1e-6:
        return float(iou)

    giou = iou - (area_c - union) / (area_c + 1e-6)

    return float(giou)


def cal_diou_inrv(box_trk, box_det, cfg, cal_flag=None):
    if not _valid_rv_camera(box_trk, box_det, cfg):
        return float("-inf")

    boxA = np.array(box_trk.bboxes[-1].x1y1x2y2, dtype=np.float32)
    boxB = np.array(box_det.x1y1x2y2, dtype=np.float32)

    boxes1Area = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxes2Area = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

    left_up = np.maximum(boxA[:2], boxB[:2])
    right_down = np.minimum(boxA[2:], boxB[2:])

    inter_section = np.maximum(right_down - left_up, 0.0)
    inter_area = inter_section[0] * inter_section[1]
    union_area = boxes1Area + boxes2Area - inter_area

    if union_area <= 1e-6:
        return 0.0

    ious = max(1.0 * inter_area / union_area, np.finfo(np.float32).eps)

    outer_left_up = np.minimum(boxA[:2], boxB[:2])
    outer_right_down = np.maximum(boxA[2:], boxB[2:])
    outer = np.maximum(outer_right_down - outer_left_up, 0.0)
    outer_diagonal_line = np.square(outer[0]) + np.square(outer[1])
    outer_diagonal_line = max(float(outer_diagonal_line), 1e-6)

    boxes1_center = (boxA[:2] + boxA[2:]) * 0.5
    boxes2_center = (boxB[:2] + boxB[2:]) * 0.5

    center_dis = np.square(boxes1_center[0] - boxes2_center[0]) + np.square(
        boxes1_center[1] - boxes2_center[1]
    )

    dious = ious - center_dis / outer_diagonal_line

    return float(dious)


def cal_sdiou_inrv(box_trk, box_det, cfg, cal_flag=None):
    if not _valid_rv_camera(box_trk, box_det, cfg):
        return float("-inf")

    boxA = np.array(box_trk.bboxes[-1].x1y1x2y2, dtype=np.float32)
    boxB = np.array(box_det.x1y1x2y2, dtype=np.float32)

    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])

    inter_area = max(0.0, xB - xA + 1) * max(0.0, yB - yA + 1)

    outXmin, outYmin = min(boxA[0], boxB[0]), min(boxA[1], boxB[1])
    outXmax, outYmax = max(boxA[2], boxB[2]), max(boxA[3], boxB[3])

    inCenterxAx = (boxA[0] + boxA[2]) / 2.0
    inCenterxAy = (boxA[1] + boxA[3]) / 2.0
    inCenterxBx = (boxB[0] + boxB[2]) / 2.0
    inCenterxBy = (boxB[1] + boxB[3]) / 2.0

    trk_area = max(0.0, boxA[2] - boxA[0] + 1) * max(0.0, boxA[3] - boxA[1] + 1)
    det_area = max(0.0, boxB[2] - boxB[0] + 1) * max(0.0, boxB[3] - boxB[1] + 1)

    union_area = trk_area + det_area - inter_area

    if trk_area <= 1e-6 or det_area <= 1e-6 or union_area <= 1e-6:
        return 0.0

    area_ratio = trk_area / det_area if det_area > trk_area else det_area / trk_area

    outer_diag = math.sqrt((outXmax - outXmin) ** 2 + (outYmax - outYmin) ** 2)

    if outer_diag <= 1e-6 or area_ratio <= 1e-6:
        return 0.0

    distanceRatio = math.sqrt(
        (inCenterxBx - inCenterxAx) ** 2 + (inCenterxBy - inCenterxAy) ** 2
    ) / outer_diag

    distanceRatio = 1.0 - distanceRatio

    hA = max(boxA[3] - boxA[1], 1e-6)
    hB = max(boxB[3] - boxB[1], 1e-6)

    aspect_ratioA = (boxA[2] - boxA[0]) / hA
    aspect_ratioB = (boxB[2] - boxB[0]) / hB

    if abs(aspect_ratioA) <= 1e-6 or abs(aspect_ratioB) <= 1e-6:
        aspect_ratio = 0.0
    else:
        aspect_ratio = (
            aspect_ratioA / aspect_ratioB
            if aspect_ratioB > aspect_ratioA
            else aspect_ratioB / aspect_ratioA
        )

    sdiou_inrv = (
        inter_area / union_area
    ) + area_ratio * distanceRatio * aspect_ratio

    return float(sdiou_inrv)
