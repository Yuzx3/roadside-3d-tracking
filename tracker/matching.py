# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# Modified for Roadside 3D MOT:
#   uncertainty-aware BEV / 3D matching for Stage 1
#   topology-conditioned Partial-UOT recovery for Stage 2
# ------------------------------------------------------------------------

import numpy as np
try:
    import lap
except ImportError:
    lap = None
    from scipy.optimize import linear_sum_assignment

from tracker.cost_function import *
from utils.utils import mask_tras_dets


def assignment_backend():
    """Return the active solver name for reproducibility checks."""
    return "lap.lapjv" if lap is not None else "scipy_augmented_hungarian"


def require_lapjv():
    """Both backends solve the same gated one-to-one assignment objective."""
    return True


# =========================================================
# Matching solvers
# =========================================================
def Greedy(cost_matrix, thresholds):
    """
    Greedy matching.

    cost_matrix:
        2D: [N_det, N_tra]
        3D: [N_cls, N_det, N_tra]
    """

    assert cost_matrix.ndim == 2 or cost_matrix.ndim == 3, "cost matrix must be valid."

    if cost_matrix.ndim == 2:
        cost_matrix = cost_matrix[None, :, :]

    assert (
        len(thresholds) == cost_matrix.shape[0]
    ), "the number of thresholds should be equal to cost matrix number."

    cost_matrix = np.where(np.isfinite(cost_matrix), cost_matrix, 1e18)

    m_det, m_tra = [], []
    costs = []

    num_det, num_tra = cost_matrix.shape[1:]

    for cls_idx, cls_cost in enumerate(cost_matrix):
        for det_idx in range(num_det):
            tra_idx = int(cls_cost[det_idx].argmin())

            if cls_cost[det_idx, tra_idx] <= thresholds[cls_idx]:
                if det_idx in m_det or tra_idx in m_tra:
                    continue

                costs.append(float(cls_cost[det_idx, tra_idx]))
                cost_matrix[:, :, tra_idx] = 1e18

                m_det.append(det_idx)
                m_tra.append(tra_idx)

    if len(m_det) == 0:
        um_det, um_tra = np.arange(num_det), np.arange(num_tra)
    else:
        um_det = np.setdiff1d(np.arange(num_det), np.array(m_det))
        um_tra = np.setdiff1d(np.arange(num_tra), np.array(m_tra))

    return m_det, m_tra, um_det, um_tra, np.array(costs, dtype=np.float32)


def Hungarian(cost_matrix, thresholds):
    """
    Hungarian matching with lapjv.

    cost_matrix:
        2D: [N_det, N_tra]
        3D: [N_cls, N_det, N_tra]
    """

    assert cost_matrix.ndim == 2 or cost_matrix.ndim == 3, "cost matrix must be valid."

    if cost_matrix.ndim == 2:
        cost_matrix = cost_matrix[None, :, :]

    assert (
        len(thresholds) == cost_matrix.shape[0]
    ), "the number of thresholds should be equal to cost matrix number."

    m_det, m_tra = [], []
    costs = []

    for cls_idx, cls_cost in enumerate(cost_matrix):
        safe_cost = np.where(np.isfinite(cls_cost), cls_cost, 1e18)

        cost_limit = float(thresholds[cls_idx])
        if lap is not None:
            _, x, _ = lap.lapjv(
                safe_cost,
                extend_cost=True,
                cost_limit=cost_limit,
            )
        else:
            num_rows, num_cols = safe_cost.shape
            size = num_rows + num_cols
            finite = safe_cost[np.isfinite(safe_cost) & (safe_cost < 1e17)]
            finite_max = float(np.max(finite)) if finite.size else cost_limit
            high = max(finite_max, cost_limit) + 1e6
            augmented = np.full((size, size), high, dtype=np.float64)
            augmented[:num_rows, :num_cols] = safe_cost
            dummy_cost = 0.5 * cost_limit
            augmented[np.arange(num_rows), num_cols + np.arange(num_rows)] = dummy_cost
            augmented[num_rows + np.arange(num_cols), np.arange(num_cols)] = dummy_cost
            augmented[num_rows:, num_cols:] = 0.0
            rows, cols = linear_sum_assignment(augmented)
            x = np.full(num_rows, -1, dtype=int)
            for row, col in zip(rows, cols):
                if row < num_rows and col < num_cols and safe_cost[row, col] <= cost_limit:
                    x[row] = col

        for det_idx, tra_idx in enumerate(x):
            if tra_idx < 0:
                continue

            if det_idx in m_det or tra_idx in m_tra:
                continue

            m_det.append(int(det_idx))
            m_tra.append(int(tra_idx))
            costs.append(float(safe_cost[det_idx, tra_idx]))

    num_det, num_tra = cost_matrix.shape[1:]

    if len(m_det) == 0:
        um_det, um_tra = np.arange(num_det), np.arange(num_tra)
    else:
        um_det = np.setdiff1d(np.arange(num_det), np.array(m_det))
        um_tra = np.setdiff1d(np.arange(num_tra), np.array(m_tra))

    return m_det, m_tra, um_det, um_tra, np.array(costs, dtype=np.float32)


# =========================================================
# Utility functions
# =========================================================
def _get_by_cls(value, cls_id, default=None):
    if isinstance(value, dict):
        if cls_id in value:
            return value[cls_id]
        if str(cls_id) in value:
            return value[str(cls_id)]
        return default

    if isinstance(value, (list, tuple)):
        if 0 <= cls_id < len(value):
            return value[cls_id]
        return default

    if value is None:
        return default

    return value


def _get_det_score(det):
    for name in ["det_score", "score", "confidence"]:
        if hasattr(det, name):
            try:
                return float(getattr(det, name))
            except Exception:
                pass

    return 1.0


def _get_bbox_2d_from_bbox(bbox, prefer_predict=False):
    """
    Return 2D box [x1, y1, x2, y2].

    For trajectory prediction, different projects may store different names.
    This function checks common names in a safe order.
    """

    if bbox is None:
        return None

    if prefer_predict:
        attr_order = [
            "x1y1x2y2_predict",
            "x1y1x2y2_fusion",
            "x1y1x2y2",
            "bbox_2d_predict",
            "bbox_2d",
        ]
    else:
        attr_order = [
            "x1y1x2y2",
            "x1y1x2y2_fusion",
            "x1y1x2y2_predict",
            "bbox_2d",
            "bbox_2d_predict",
        ]

    for attr in attr_order:
        if hasattr(bbox, attr):
            box = getattr(bbox, attr)
            if box is not None and len(box) >= 4:
                return np.array(box[:4], dtype=np.float32)

    return None


def _get_traj_box_2d(traj, cal_flag="Predict"):
    if traj is None or len(traj.bboxes) == 0:
        return None

    prefer_predict = (cal_flag == "Predict")
    return _get_bbox_2d_from_bbox(traj.bboxes[-1], prefer_predict=prefer_predict)


def _get_det_box_2d(det):
    return _get_bbox_2d_from_bbox(det, prefer_predict=False)


def _valid_box(box):
    if box is None or len(box) < 4:
        return False

    x1, y1, x2, y2 = box[:4]

    return bool(x2 > x1 and y2 > y1)


def _box_area(box):
    x1, y1, x2, y2 = box[:4]
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def _box_iou_2d(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]

    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, float(ix2 - ix1))
    inter_h = max(0.0, float(iy2 - iy1))
    inter_area = inter_w * inter_h

    area_a = _box_area(box_a)
    area_b = _box_area(box_b)

    union = area_a + area_b - inter_area

    if union <= 1e-6:
        return 0.0

    return float(inter_area / union)


def _history_identity_prediction(traj, current_frame, cfg):
    """Predict BEV position from past real observations only.

    This deliberately stays independent of the Kalman state used by the base
    geometry cost.  It therefore acts as a weak identity-preserving tie breaker
    when two geometrically plausible candidates have nearly equal costs.
    """
    if traj is None or len(getattr(traj, "bboxes", [])) == 0:
        return None

    observations = [
        bbox for bbox in traj.bboxes
        if not bool(getattr(bbox, "is_fake", False))
    ]
    min_track_age = max(int(cfg.get("MIN_TRACK_AGE", 4)), 2)
    if len(observations) < min_track_age:
        return None

    samples = max(int(cfg.get("SAMPLES", 5)), 2)
    observations = observations[-samples:]
    frames = np.asarray([bbox.frame_id for bbox in observations], dtype=float)
    if current_frame - frames[-1] > float(cfg.get("MAX_GAP", 2)):
        return None

    positions = np.asarray([
        bbox.global_xyz_lwh_yaw_fusion[:2] for bbox in observations
    ], dtype=float)
    if not np.isfinite(positions).all() or np.unique(frames).size < 2:
        return None

    centered = frames - frames.mean()
    denominator = float(centered @ centered)
    if denominator <= 1e-9:
        return None
    ols_velocity = centered @ (positions - positions.mean(axis=0)) / denominator
    ols_prediction = positions.mean(axis=0) + (
        float(current_frame) - frames.mean()
    ) * ols_velocity

    last_dt = max(float(frames[-1] - frames[-2]), 1.0)
    recent_velocity = (positions[-1] - positions[-2]) / last_dt
    recent_prediction = positions[-1] + (
        float(current_frame) - frames[-1]
    ) * recent_velocity
    recent_weight = float(np.clip(cfg.get("RECENT_WEIGHT", 0.65), 0.0, 1.0))
    return (
        recent_weight * recent_prediction
        + (1.0 - recent_weight) * ols_prediction
    )


def _apply_identity_inertia(cost_matrix, trajs, dets, cfg):
    """Regularize only low-margin Stage-1 association ambiguities.

    Confident rows are left bit-identical.  In an ambiguous row, the minimum
    history-motion penalty is subtracted before weighting, so the regularizer
    only changes relative candidate ranking and cannot make the best
    history-consistent edge fail the original matching threshold.
    """
    inertia_cfg = cfg.get("IDENTITY_INERTIA", {})
    if not bool(inertia_cfg.get("ENABLE", False)):
        return cost_matrix
    if len(trajs) == 0 or len(dets) == 0:
        return cost_matrix

    adjusted = np.asarray(cost_matrix, dtype=np.float32).copy()
    finite = np.isfinite(adjusted)
    ambiguity_margin = max(float(inertia_cfg.get("AMBIGUITY_MARGIN", 0.18)), 0.0)
    max_penalty = max(float(inertia_cfg.get("MAX_PENALTY", 0.12)), 0.0)
    distance_norm = max(float(inertia_cfg.get("DIST_NORM", 3.0)), 1e-6)
    if max_penalty <= 0.0:
        return adjusted

    row_ambiguous = np.zeros(len(trajs), dtype=bool)
    for ti in range(len(trajs)):
        values = np.sort(adjusted[ti, finite[ti]])
        row_ambiguous[ti] = (
            values.size >= 2
            and float(values[1] - values[0]) <= ambiguity_margin
        )

    col_ambiguous = np.zeros(len(dets), dtype=bool)
    for di in range(len(dets)):
        values = np.sort(adjusted[finite[:, di], di])
        col_ambiguous[di] = (
            values.size >= 2
            and float(values[1] - values[0]) <= ambiguity_margin
        )

    current_frame = int(getattr(dets[0], "frame_id", 0))
    det_xy = np.asarray([
        det.global_xyz_lwh_yaw[:2] for det in dets
    ], dtype=float)
    for ti, traj in enumerate(trajs):
        candidate_ids = np.flatnonzero(finite[ti])
        if candidate_ids.size < 2:
            continue
        if not row_ambiguous[ti] and not np.any(col_ambiguous[candidate_ids]):
            continue

        prediction = _history_identity_prediction(
            traj, current_frame, inertia_cfg
        )
        if prediction is None:
            continue
        distances = np.linalg.norm(det_xy[candidate_ids] - prediction, axis=1)
        penalties = np.clip(distances / distance_norm, 0.0, 1.0)
        penalties -= float(np.min(penalties))
        adjusted[ti, candidate_ids] += (
            max_penalty * penalties
        ).astype(np.float32)

    return adjusted


# =========================================================
# BEV cost wrapper
# =========================================================
def cal_rotation_iou_inbev_for_matching(box_trk, box_det, cfg, cal_flag=None):
    """
    Wrapper for pure rotated BEV IoU.
    """

    if cal_flag == "Predict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_predict
        pose2 = box_det.global_xyz_lwh_yaw

    elif cal_flag == "BackPredict":
        pose1 = box_trk.bboxes[-1].global_xyz_lwh_yaw_fusion

        if hasattr(box_det, "global_xyz_lwh_yaw_last"):
            pose2 = box_det.global_xyz_lwh_yaw_last
        else:
            pose2 = box_det.global_xyz_lwh_yaw

    else:
        raise ValueError(f"Unexpected cal_flag value: {cal_flag}")

    iou, _ = cal_rotation_iou_inbev(pose1, pose2)

    return float(iou)


# =========================================================
# New RV / 2D cost for roadside recovery
# =========================================================
def cal_roadside_ir_similarity_inrv(box_trk, box_det, cfg, cal_flag=None):
    """
    Roadside image-region similarity for Stage-2 RV candidate generation.

    This function is not a pure 2D IoU. It combines:
        1. 2D IoU;
        2. bottom-center consistency;
        3. box-center consistency;
        4. scale consistency;
        5. aspect-ratio consistency;
        6. detection score.

    Output:
        similarity in [0, 1], larger is better.

    The general matching framework will convert it to:
        cost = 1 - similarity.
    """

    cfg_rv = cfg.get("RV_COST", cfg.get("IR_RECOVERY", {}))

    trk_box = _get_traj_box_2d(box_trk, cal_flag=cal_flag)
    det_box = _get_det_box_2d(box_det)

    if not _valid_box(trk_box) or not _valid_box(det_box):
        return float(cfg_rv.get("INVALID_SIMILARITY", 0.0))

    ax1, ay1, ax2, ay2 = trk_box[:4]
    bx1, by1, bx2, by2 = det_box[:4]

    # 1. IoU cost.
    iou = _box_iou_2d(trk_box, det_box)
    iou_cost = 1.0 - iou

    # 2. Bottom-center cost.
    bottom_a = np.array([(ax1 + ax2) * 0.5, ay2], dtype=np.float32)
    bottom_b = np.array([(bx1 + bx2) * 0.5, by2], dtype=np.float32)

    bottom_dist = float(np.linalg.norm(bottom_a - bottom_b))

    diag_a = np.linalg.norm([ax2 - ax1, ay2 - ay1])
    diag_b = np.linalg.norm([bx2 - bx1, by2 - by1])
    diag_norm = max((diag_a + diag_b) * 0.5, 1e-6)

    bottom_cost = min(bottom_dist / diag_norm, 1.0)

    # 3. Box-center cost.
    center_a = np.array([(ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5], dtype=np.float32)
    center_b = np.array([(bx1 + bx2) * 0.5, (by1 + by2) * 0.5], dtype=np.float32)

    center_dist = float(np.linalg.norm(center_a - center_b))
    center_cost = min(center_dist / diag_norm, 1.0)

    # 4. Scale consistency cost.
    area_a = _box_area(trk_box)
    area_b = _box_area(det_box)

    if area_a <= 1e-6 or area_b <= 1e-6:
        scale_cost = 1.0
    else:
        area_ratio = min(area_a / area_b, area_b / area_a)
        scale_cost = 1.0 - area_ratio

    # 5. Aspect consistency cost.
    aspect_a = float(ax2 - ax1) / max(float(ay2 - ay1), 1e-6)
    aspect_b = float(bx2 - bx1) / max(float(by2 - by1), 1e-6)

    if aspect_a <= 1e-6 or aspect_b <= 1e-6:
        aspect_cost = 1.0
    else:
        aspect_ratio = min(aspect_a / aspect_b, aspect_b / aspect_a)
        aspect_cost = 1.0 - aspect_ratio

    # 6. Detection-score cost.
    det_score = _get_det_score(box_det)
    score_cost = 1.0 - min(max(det_score, 0.0), 1.0)

    w_iou = float(cfg_rv.get("W_IOU", 0.30))
    w_bottom = float(cfg_rv.get("W_BOTTOM", 0.35))
    w_center = float(cfg_rv.get("W_CENTER", 0.10))
    w_scale = float(cfg_rv.get("W_SCALE", 0.10))
    w_aspect = float(cfg_rv.get("W_ASPECT", 0.05))
    w_score = float(cfg_rv.get("W_SCORE", 0.10))

    total_weight = max(
        w_iou + w_bottom + w_center + w_scale + w_aspect + w_score,
        1e-6
    )

    rv_cost = (
        w_iou * iou_cost
        + w_bottom * bottom_cost
        + w_center * center_cost
        + w_scale * scale_cost
        + w_aspect * aspect_cost
        + w_score * score_cost
    ) / total_weight

    rv_cost = float(min(max(rv_cost, 0.0), 1.0))
    rv_similarity = 1.0 - rv_cost

    return float(min(max(rv_similarity, 0.0), 1.0))


# =========================================================
# Public matching interface
# =========================================================
def match_trajs_and_dets(trajs, dets, cfg, transform_matrix=None, is_rv=False,
                         return_full_cost=False):
    """
    Match trajectories with detections using BEV or RV cost.

    Returns:
        matched_indices:
            np.array with shape [num_matches, 2]
            each row is [traj_idx, det_idx]

        costs:
            np.array with shape [num_matches]
    """

    if len(trajs) == 0 or len(dets) == 0:
        empty_matches = np.empty((0, 2), dtype=int)
        empty_costs = np.array([], dtype=np.float32)
        empty_matrix = np.full((len(trajs), len(dets)), np.inf, dtype=np.float32)
        return (empty_matches, empty_costs, empty_matrix) if return_full_cost else (empty_matches, empty_costs)

    cost_matrix, trajs_category, dets_category = cost_calculate_general(
        trajs,
        dets,
        cfg,
        transform_matrix,
        is_rv
    )

    match_type = "RV" if is_rv else "BEV"

    category_map = cfg["CATEGORY_MAP_TO_NUMBER"]
    vectorized_map = np.vectorize(category_map.get)

    dets_label = vectorized_map(dets_category)
    trajs_label = vectorized_map(trajs_category)

    cls_num = len(cfg["CATEGORY_LIST"])

    valid_mask = mask_tras_dets(
        cls_num,
        trajs_label,
        dets_label
    )

    trans_valid_mask = valid_mask.transpose(0, 2, 1)
    trans_cost_matrix = cost_matrix.T
    trans_cost_matrix = trans_cost_matrix[None, :, :].repeat(cls_num, axis=0)
    trans_cost_matrix[np.where(~trans_valid_mask)] = np.inf

    matching_mode = cfg["MATCHING"][match_type]["MATCHING_MODE"]

    thresholds = []
    cost_thre = cfg["THRESHOLD"][match_type]["COST_THRE"]

    for category_name in cfg["CATEGORY_LIST"]:
        cls_id = int(cfg["CATEGORY_MAP_TO_NUMBER"][category_name])
        thresholds.append(float(_get_by_cls(cost_thre, cls_id, cost_thre)))

    if min(cost_matrix.shape) > 0:
        if matching_mode == "Hungarian":
            m_det, m_tra, _, _, costs = Hungarian(
                trans_cost_matrix,
                thresholds,
            )

            assert len(m_det) == len(m_tra)
            matched_indices = np.column_stack((m_tra, m_det)).astype(int)

        elif matching_mode == "Greedy":
            m_det, m_tra, _, _, costs = Greedy(
                trans_cost_matrix,
                thresholds,
            )

            assert len(m_det) == len(m_tra)
            matched_indices = np.column_stack((m_tra, m_det)).astype(int)

        else:
            raise ValueError(
                f"Unexpected MATCHING_MODE: {matching_mode}. "
                f"Expected Hungarian or Greedy."
            )

    else:
        matched_indices = np.empty(shape=(0, 2), dtype=int)
        costs = np.array([], dtype=np.float32)

    if return_full_cost:
        return matched_indices, costs, cost_matrix
    return matched_indices, costs


def cost_calculate_general(trajs, dets, cfg, transform_matrix, is_rv=False):
    """
    Calculate similarity matrix and convert it to cost matrix.

    Similarity:
        larger is better.

    Cost:
        cost = 1 - similarity
        smaller is better.
    """

    cost_matrix = np.full((len(trajs), len(dets)), np.inf, dtype=np.float32)
    base_cost_matrix = np.full_like(cost_matrix, np.inf)
    uses_urg = False
    candidate_mask = np.ones((len(trajs), len(dets)), dtype=bool)
    if not is_rv and len(trajs) > 0 and len(dets) > 0:
        bev_cfg = cfg.get("MATCHING", {}).get("BEV", {})
        distance_gate = float(bev_cfg.get("CENTER_DIST_GATE", 12.0))
        topk = int(bev_cfg.get("TOPK_CANDIDATES", 8))
        track_xy = np.asarray(
            [trk.bboxes[-1].global_xyz_lwh_yaw_predict[:2] for trk in trajs], dtype=np.float32
        )
        det_xy = np.asarray([det.global_xyz_lwh_yaw[:2] for det in dets], dtype=np.float32)
        distance_matrix = np.linalg.norm(track_xy[:, None] - det_xy[None, :], axis=2)
        candidate_mask = distance_matrix <= distance_gate
        if topk > 0:
            sparse = np.zeros_like(candidate_mask)
            for row in range(len(trajs)):
                allowed = np.flatnonzero(candidate_mask[row])
                if allowed.size:
                    keep = allowed[np.argsort(distance_matrix[row, allowed])[:topk]]
                    sparse[row, keep] = True
            for column in range(len(dets)):
                allowed = np.flatnonzero(candidate_mask[:, column])
                if allowed.size:
                    keep = allowed[np.argsort(distance_matrix[allowed, column])[:topk]]
                    sparse[keep, column] = True
            candidate_mask &= sparse

    def choose_cost_func(is_rv, cost_mode):
        if is_rv:
            if cost_mode == "IOU_2D":
                return cal_iou_inrv

            elif cost_mode == "GIOU_2D":
                return cal_giou_inrv

            elif cost_mode == "DIOU_2D":
                return cal_diou_inrv

            elif cost_mode == "SDIOU_2D":
                return cal_sdiou_inrv

            elif cost_mode == "ROAD_IR_2D":
                return cal_roadside_ir_similarity_inrv

            else:
                raise ValueError(
                    f"Unsupported RV COST_MODE: {cost_mode}. "
                    f"Supported: IOU_2D, GIOU_2D, DIOU_2D, SDIOU_2D, ROAD_IR_2D."
                )

        else:
            if cost_mode == "RO_IOU_3D":
                return cal_rotation_iou_inbev_for_matching

            elif cost_mode == "RO_GDIOU_3D":
                return cal_rotation_gdiou_inbev

            elif cost_mode == "RSIOU_3D":
                return cal_rotation_rsiou_inbev

            elif cost_mode == "RO_GDIOU_RSIOU_3D":
                return cal_rotation_rogdiou_rsiou_inbev

            elif cost_mode == "URG_MATCH_3D":
                return cal_uncertainty_roadside_geometry_inbev

            elif cost_mode == "RABBS_3D":
                return cal_roadside_bhattacharyya_box_inbev

            elif cost_mode == "RAGG_3D":
                return cal_risk_adaptive_gaussian_geometry_inbev

            else:
                raise ValueError(
                    f"Unsupported BEV COST_MODE: {cost_mode}. "
                    "Supported: RO_IOU_3D, RO_GDIOU_3D, RSIOU_3D, "
                    "RO_GDIOU_RSIOU_3D, URG_MATCH_3D, RABBS_3D, RAGG_3D."
                )

    for t, trk in enumerate(trajs):
        if trk is None or len(trk.bboxes) == 0:
            continue

        for d, det in enumerate(dets):
            if det is None:
                continue
            if not candidate_mask[t, d]:
                continue

            match_type = "RV" if is_rv else "BEV"

            trk_category_name = trk.bboxes[-1].category
            det_category_name = det.category

            if trk_category_name != det_category_name:
                continue

            trk_category = int(cfg["CATEGORY_MAP_TO_NUMBER"][trk_category_name])

            cost_mode = _get_by_cls(
                cfg["MATCHING"][match_type]["COST_MODE"],
                trk_category
            )

            cost_state = _get_by_cls(
                cfg["MATCHING"][match_type]["COST_STATE"],
                trk_category,
                "Predict"
            )

            predict_ratio = float(
                _get_by_cls(
                    cfg["THRESHOLD"]["COST_STATE_PREDICT_RATION"],
                    trk_category,
                    0.5
                )
            )

            cal_cost_func = choose_cost_func(
                is_rv=is_rv,
                cost_mode=cost_mode
            )

            if not is_rv and cost_mode in ("URG_MATCH_3D", "RAGG_3D"):
                uses_urg = True
                base_mode = str(
                    cfg.get("URG_MATCH", {}).get(
                        "BASE_COST_MODE", "RO_GDIOU_RSIOU_3D"
                    )
                ).upper()
                if cost_mode == "URG_MATCH_3D" and base_mode == "RO_GDIOU_3D":
                    # Preserve the original MCTrack ordering unless the
                    # uncertainty-aware gate has sufficient evidence to
                    # replace an edge. This makes URG a conservative rescue
                    # term instead of an unconditional baseline replacement.
                    base_cost_func = cal_rotation_gdiou_inbev
                elif base_mode == "RO_GDIOU_RSIOU_3D":
                    base_cost_func = cal_rotation_rogdiou_rsiou_inbev
                else:
                    raise ValueError(
                        "URG_MATCH.BASE_COST_MODE must be RO_GDIOU_3D or "
                        "RO_GDIOU_RSIOU_3D."
                    )
            else:
                base_cost_func = None

            if base_cost_func is not None:
                base_pred_sim = pred_sim = None
                base_back_sim = back_sim = None
                if cost_state in ("Predict", "Fusion"):
                    base_pred_sim = base_cost_func(
                        trk, det, cfg, cal_flag="Predict"
                    )
                    pred_sim = cal_cost_func(
                        trk, det, cfg, cal_flag="Predict",
                        overlap_raw=base_pred_sim
                    )
                if cost_state in ("BackPredict", "Fusion"):
                    base_back_sim = base_cost_func(trk, det, cfg, cal_flag="BackPredict")
                    back_sim = cal_cost_func(
                        trk, det, cfg, cal_flag="BackPredict", overlap_raw=base_back_sim
                    )
            else:
                pred_sim = back_sim = None
                if cost_state in ("Predict", "Fusion"):
                    pred_sim = cal_cost_func(trk, det, cfg, cal_flag="Predict")
                if cost_state in ("BackPredict", "Fusion"):
                    back_sim = cal_cost_func(trk, det, cfg, cal_flag="BackPredict")

            if cost_state == "Predict":
                similarity = pred_sim

            elif cost_state == "BackPredict":
                similarity = back_sim

            elif cost_state == "Fusion":
                similarity = (
                    predict_ratio * pred_sim
                    + (1.0 - predict_ratio) * back_sim
                )

            else:
                raise ValueError(
                    f"Unexpected COST_STATE: {cost_state}. "
                    f"Expected Predict, BackPredict, or Fusion."
                )

            cost_matrix[t, d] = 1.0 - float(similarity)

            if base_cost_func is not None:
                if cost_state == "Predict":
                    base_similarity = base_pred_sim
                elif cost_state == "BackPredict":
                    base_similarity = base_back_sim
                else:
                    base_similarity = (
                        predict_ratio * base_pred_sim
                        + (1.0 - predict_ratio) * base_back_sim
                    )
                base_cost_matrix[t, d] = 1.0 - float(base_similarity)

    urg_gate_mode = str(cfg.get("URG_MATCH", {}).get("GATE_MODE", "edge")).lower()
    if uses_urg and urg_gate_mode == "frame_adaptive":
        urg_cfg = cfg.get("URG_MATCH", {})
        min_gain = float(urg_cfg.get("FRAME_MIN_GAIN", 0.08))
        min_rows = int(urg_cfg.get("FRAME_MIN_ACTIVE_ROWS", 4))
        min_ratio = float(urg_cfg.get("FRAME_MIN_ACTIVE_RATIO", 0.30))
        finite = np.isfinite(base_cost_matrix) & np.isfinite(cost_matrix)
        active_rows = 0
        eligible_rows = 0
        for row in range(len(trajs)):
            ids = np.flatnonzero(finite[row])
            if ids.size == 0:
                continue
            eligible_rows += 1
            base_best = float(np.min(base_cost_matrix[row, ids]))
            urg_best = float(np.min(cost_matrix[row, ids]))
            if base_best - urg_best >= min_gain:
                active_rows += 1
        active_ratio = active_rows / max(eligible_rows, 1)
        detected_active = active_rows >= min_rows and active_ratio >= min_ratio
        confirm_window = max(int(urg_cfg.get("FRAME_CONFIRM_WINDOW", 0)), 0)
        if confirm_window > 0:
            confirm_hits = max(int(urg_cfg.get("FRAME_CONFIRM_HITS", 1)), 1)
            detect_history = list(urg_cfg.get("_ACTIVE_DETECT_HISTORY", []))
            detect_history.append(1 if detected_active else 0)
            detect_history = detect_history[-confirm_window:]
            urg_cfg["_ACTIVE_DETECT_HISTORY"] = detect_history
            confirmed_active = sum(detect_history) >= confirm_hits
        else:
            confirm_frames = max(int(urg_cfg.get("FRAME_CONFIRM_FRAMES", 1)), 1)
            detect_streak = max(int(urg_cfg.get("_ACTIVE_DETECT_STREAK", 0)), 0)
            detect_streak = detect_streak + 1 if detected_active else 0
            urg_cfg["_ACTIVE_DETECT_STREAK"] = detect_streak
            confirmed_active = detect_streak >= confirm_frames
        hold_frames = max(int(urg_cfg.get("FRAME_HOLD_FRAMES", 0)), 0)
        hold_remaining = max(int(urg_cfg.get("_ACTIVE_HOLD_REMAINING", 0)), 0)
        frame_active = confirmed_active or hold_remaining > 0
        if confirmed_active:
            urg_cfg["_ACTIVE_HOLD_REMAINING"] = hold_frames
        elif hold_remaining > 0:
            urg_cfg["_ACTIVE_HOLD_REMAINING"] = hold_remaining - 1
        if not frame_active:
            cost_matrix = base_cost_matrix.copy()

    if (uses_urg and urg_gate_mode != "frame_adaptive"
            and bool(cfg.get("URG_MATCH", {}).get("RELATIVE_GATE", True))):
        urg_cfg = cfg.get("URG_MATCH", {})
        min_gain = float(urg_cfg.get("RELATIVE_MIN_GAIN", 0.04))
        rescue_cost_min = float(urg_cfg.get("BASE_RESCUE_COST_MIN", 0.65))
        mutual_margin = float(urg_cfg.get("MUTUAL_MARGIN", 0.05))

        gated = base_cost_matrix.copy()
        finite = np.isfinite(base_cost_matrix) & np.isfinite(cost_matrix)
        for t, d in zip(*np.where(finite)):
            row_base = base_cost_matrix[t, finite[t]]
            col_base = base_cost_matrix[finite[:, d], d]
            if row_base.size == 0 or col_base.size == 0:
                continue
            if float(np.min(row_base)) <= rescue_cost_min:
                continue
            if float(np.min(col_base)) <= rescue_cost_min:
                continue
            if base_cost_matrix[t, d] - cost_matrix[t, d] < min_gain:
                continue

            row_ids = np.flatnonzero(finite[t])
            col_ids = np.flatnonzero(finite[:, d])
            if row_ids.size == 0 or col_ids.size == 0:
                continue

            row_order = row_ids[np.argsort(cost_matrix[t, row_ids])]
            col_order = col_ids[np.argsort(cost_matrix[col_ids, d])]
            if int(row_order[0]) != int(d) or int(col_order[0]) != int(t):
                continue

            row_margin = (
                float(cost_matrix[t, row_order[1]] - cost_matrix[t, d])
                if row_order.size > 1 else float("inf")
            )
            col_margin = (
                float(cost_matrix[col_order[1], d] - cost_matrix[t, d])
                if col_order.size > 1 else float("inf")
            )
            if row_margin < mutual_margin or col_margin < mutual_margin:
                continue

            gated[t, d] = cost_matrix[t, d]
        cost_matrix = gated

    if not is_rv:
        cost_matrix = _apply_identity_inertia(
            cost_matrix, trajs, dets, cfg
        )
        priority_cfg = cfg.get("RECENCY_ANISOTROPIC_PRIORITY", {})
        if bool(priority_cfg.get("ENABLE", False)):
            recent_max_miss = int(priority_cfg.get("RECENT_MAX_MISS", 1))
            stale_min_miss = int(priority_cfg.get("STALE_MIN_MISS", 2))
            max_recent_radial = float(
                priority_cfg.get("MAX_RECENT_RADIAL_RESIDUAL", 20.0)
            )
            max_recent_tangent = float(
                priority_cfg.get("MAX_RECENT_TANGENT_RESIDUAL", 0.9)
            )
            stale_tangent_gate = float(
                priority_cfg.get("STALE_TANGENT_GATE", 1.1)
            )
            min_tangent_advantage = float(
                priority_cfg.get("MIN_TANGENT_ADVANTAGE", 0.4)
            )
            track_xy = np.asarray([
                trk.bboxes[-1].global_xyz_lwh_yaw_predict[:2]
                for trk in trajs
            ], dtype=float)
            det_xy = np.asarray([
                det.global_xyz_lwh_yaw[:2] for det in dets
            ], dtype=float)
            ranges = np.maximum(np.linalg.norm(track_xy, axis=1), 1e-6)
            radial_unit = track_xy / ranges[:, None]
            tangent_unit = np.column_stack(
                (-radial_unit[:, 1], radial_unit[:, 0])
            )
            residual = det_xy[None, :, :] - track_xy[:, None, :]
            radial_residual = np.abs(np.einsum(
                "tde,te->td", residual, radial_unit
            ))
            tangent_residual = np.abs(np.einsum(
                "tde,te->td", residual, tangent_unit
            ))
            miss_age = np.asarray([
                int(getattr(trk, "unmatch_length", 0)) for trk in trajs
            ], dtype=int)
            finite = np.isfinite(cost_matrix)
            recent_rows = miss_age <= recent_max_miss
            stale_rows = miss_age >= stale_min_miss
            for di in range(len(dets)):
                recent_ids = np.flatnonzero(
                    finite[:, di]
                    & recent_rows
                    & (radial_residual[:, di] <= max_recent_radial)
                    & (tangent_residual[:, di] <= max_recent_tangent)
                )
                if recent_ids.size == 0:
                    continue
                best_recent_tangent = float(
                    np.min(tangent_residual[recent_ids, di])
                )
                dominated_stale = (
                    finite[:, di]
                    & stale_rows
                    & (tangent_residual[:, di] > max(
                        stale_tangent_gate,
                        best_recent_tangent + min_tangent_advantage,
                    ))
                )
                cost_matrix[dominated_stale, di] = np.inf

    # Deterministic experimental stress hook. Disabled in all normal configs.
    # It perturbs only the Stage-1 association costs, leaving detections, states,
    # topology anchors, and ground truth untouched. This isolates robustness to
    # short-term candidate-ranking ambiguity from detector perturbations.
    stress_cfg = cfg.get("ASSOCIATION_STRESS", {})
    seed = float(stress_cfg.get("SEED", 2026))
    if (not is_rv and bool(stress_cfg.get("ENABLE", False))
            and float(stress_cfg.get("SIGMA", 0.0)) > 0.0):
        sigma = float(stress_cfg.get("SIGMA", 0.0))
        range_gain = float(stress_cfg.get("RANGE_GAIN", 1.0))
        range_norm = max(float(stress_cfg.get("RANGE_NORM", 50.0)), 1e-6)
        seed = float(stress_cfg.get("SEED", 2026))
        max_abs = max(float(stress_cfg.get("MAX_ABS_NOISE", 0.50)), 0.0)
        for t, trk in enumerate(trajs):
            track_id = int(getattr(trk, "track_id", t))
            for d, det in enumerate(dets):
                if not np.isfinite(cost_matrix[t, d]):
                    continue
                xyz = np.asarray(det.global_xyz_lwh_yaw[:3], dtype=float)
                radial_range = float(np.linalg.norm(xyz[:2]))
                frame_id = int(getattr(det, "frame_id", 0))
                key = ((frame_id + 1) * 12.9898 + (track_id + 1) * 78.233
                       + (d + 1) * 37.719 + seed * 0.017)
                u1 = np.sin(key) * 43758.5453123
                u1 = max(u1 - np.floor(u1), 1e-9)
                u2 = np.sin(key * 1.61803398875 + 19.19) * 24634.6345
                u2 = u2 - np.floor(u2)
                normal = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
                scale = 1.0 + range_gain * radial_range / range_norm
                noise = float(np.clip(sigma * scale * normal, -max_abs, max_abs))
                cost_matrix[t, d] += noise
    # Structured 2x2 ambiguity stress: invert a subset of locally plausible
    # candidate rankings without using ground truth. It evaluates whether an
    # independent relational module can undo short-term identity permutations.
    if (not is_rv and bool(stress_cfg.get("STRUCTURED_SWAP_ENABLE", False))
            and len(trajs) >= 2 and len(dets) >= 2):
        swap_strength = max(float(stress_cfg.get("SWAP_STRENGTH", 0.06)), 0.0)
        swap_probability = float(np.clip(stress_cfg.get("SWAP_PROBABILITY", 0.35), 0.0, 1.0))
        track_pair_gate = float(stress_cfg.get("TRACK_PAIR_GATE", 6.0))
        det_pair_gate = float(stress_cfg.get("DET_PAIR_GATE", 6.0))
        candidate_regret = float(stress_cfg.get("SWAP_CANDIDATE_REGRET", 0.20))
        used_tracks, used_dets = set(), set()
        track_xy_stress = np.asarray([
            trk.bboxes[-1].global_xyz_lwh_yaw_predict[:2] for trk in trajs
        ], dtype=float)
        det_xy_stress = np.asarray([det.global_xyz_lwh_yaw[:2] for det in dets], dtype=float)
        frame_id = int(getattr(dets[0], "frame_id", 0))
        for ti in range(len(trajs)):
            if ti in used_tracks or not np.isfinite(cost_matrix[ti]).any():
                continue
            di = int(np.nanargmin(np.where(np.isfinite(cost_matrix[ti]), cost_matrix[ti], np.nan)))
            for tj in range(ti + 1, len(trajs)):
                if tj in used_tracks or not np.isfinite(cost_matrix[tj]).any():
                    continue
                if np.linalg.norm(track_xy_stress[ti] - track_xy_stress[tj]) > track_pair_gate:
                    continue
                dj = int(np.nanargmin(np.where(np.isfinite(cost_matrix[tj]), cost_matrix[tj], np.nan)))
                if di == dj or di in used_dets or dj in used_dets:
                    continue
                if np.linalg.norm(det_xy_stress[di] - det_xy_stress[dj]) > det_pair_gate:
                    continue
                if not (np.isfinite(cost_matrix[ti, dj]) and np.isfinite(cost_matrix[tj, di])):
                    continue
                direct = float(cost_matrix[ti, di] + cost_matrix[tj, dj])
                crossed = float(cost_matrix[ti, dj] + cost_matrix[tj, di])
                if crossed - direct > candidate_regret:
                    continue
                key = ((frame_id + 1) * 0.754877666 + (ti + 1) * 0.569840296
                       + (tj + 1) * 0.438579021 + seed * 0.0001)
                draw = np.sin(key * 12345.6789) * 43758.5453
                draw = draw - np.floor(draw)
                if draw > swap_probability:
                    continue
                cost_matrix[ti, di] += swap_strength
                cost_matrix[tj, dj] += swap_strength
                cost_matrix[ti, dj] -= swap_strength
                cost_matrix[tj, di] -= swap_strength
                used_tracks.update((ti, tj))
                used_dets.update((di, dj))
                break
    trajs_category = np.array([traj.bboxes[-1].category for traj in trajs])
    dets_category = np.array([det.category for det in dets])

    return cost_matrix, trajs_category, dets_category
