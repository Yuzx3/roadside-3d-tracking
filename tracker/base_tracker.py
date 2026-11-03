# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# Modified: topology confirmation + conservative reappearance ID recovery
# ------------------------------------------------------------------------

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker.matching import *
from tracker.topology_ot import (
    bipartite_components,
    solve_componentwise_topology_uot,
    solve_topology_uot,
)
from tracker.trajectory import Trajectory
from utils.utils import norm_realative_radian


class Base3DTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.current_frame_id = None
        self.all_trajs = {}
        self.all_dead_trajs = {}

        # Lost pool閿涙艾褰ч悽銊ょ艾闁喗灏呴崥搴ㄥ櫢閺傛澘鍤悳鐗堜划婢跺秴甯?ID閿涘奔绗夐崣鍌欑瑢鏉堟挸鍤妴?
        # 閻╊喗鐖ｉ敍姘涧鐟欙絽鍠呴垾婊堜紕閹糕€虫倵闁插秵鏌婇崙铏瑰箛鐞?birth 閹存劖鏌?ID閳ユ繄娈戦梻顕€顣介敍灞芥晼闁插繋绗夎ぐ鍗炴惙濮濓絽鐖堕崗瀹犱粓閵?
        self.lost_trajs = {}
        self.lost_meta = {}
        self.id_seed = 0
        self.cache_size = 3
        self.track_id_counter = 0
        self.uot_audit = []
        self.reappear_audit = []
        self.topo_id_audit = []
        self.primary_match_audit = []
        self.primary_topo_refine_audit = []
        self.rv_match_audit = []
        self.pending_shadow_births = []

    # ================================================================
    # Basic functions
    # ================================================================
    def get_trajectory_bbox(self, all_trajs):
        track_ids = sorted(all_trajs.keys())
        return [all_trajs[i] for i in track_ids]

    def predict_before_associate(self):
        # active tracks 濮濓絽鐖舵０鍕ゴ
        for _, traj in self.all_trajs.items():
            traj.predict()

        # lost tracks 閸欘亜鍞撮柈銊╊暕濞村绱濇稉宥堢翻閸戠尨绱遍悽銊ょ艾闁喗灏呴崥搴ㄥ櫢閺傛澘鍤悳鐗堜划婢跺秴甯?ID
        for track_id, traj in list(self.lost_trajs.items()):
            traj.predict()
            if track_id in self.lost_meta:
                self.lost_meta[track_id]["lost_age"] += 1

    @staticmethod
    def _safe_match_res(match_res):
        if match_res is None:
            return np.empty((0, 2), dtype=int)
        match_res = np.asarray(match_res)
        if match_res.size == 0:
            return np.empty((0, 2), dtype=int)
        return match_res.reshape(-1, 2).astype(int)

    @staticmethod
    def _to_1d_array(x):
        if x is None:
            return None
        try:
            arr = np.asarray(x, dtype=float).reshape(-1)
        except Exception:
            return None
        return arr

    @staticmethod
    def partial_ot_assignment(candidates, left_count, right_count, gate, unmatched_ratio=0.5):
        """Globally solve online partial matching with explicit unmatched mass.

        ``candidates`` contains (cost, left_index, right_index).  Dummy rows and
        columns let either side remain unmatched, which is the discrete partial
        optimal-transport counterpart of destroying/creating uncertain mass.
        """
        if left_count == 0 or right_count == 0 or not candidates:
            return []
        size = left_count + right_count
        forbidden = 1e6
        augmented = np.full((size, size), forbidden, dtype=float)
        real_cost = np.full((left_count, right_count), forbidden, dtype=float)
        for cost, left_index, right_index in candidates:
            real_cost[int(left_index), int(right_index)] = min(
                real_cost[int(left_index), int(right_index)], float(cost)
            )
        augmented[:left_count, :right_count] = real_cost
        unmatched = float(gate) * float(unmatched_ratio)
        augmented[np.arange(left_count), right_count + np.arange(left_count)] = unmatched
        augmented[left_count + np.arange(right_count), np.arange(right_count)] = unmatched
        augmented[left_count:, right_count:] = 0.0

        matched_rows, matched_columns = linear_sum_assignment(augmented)
        matches = []
        for row, column in zip(matched_rows, matched_columns):
            if row < left_count and column < right_count:
                cost = float(real_cost[row, column])
                if np.isfinite(cost) and cost <= gate:
                    matches.append((int(row), int(column), cost))
        return matches

    # ================================================================
    # Online Stage 2: topology-aware unbalanced optimal transport
    # ================================================================
    def topology_uot_cfg(self):
        return self.cfg.get("TOPO_UOT_SECOND_STAGE", {})

    def topology_uot_second_stage(self, unmatched_trajs, unmatched_dets, anchors):
        cfg = dict(self.topology_uot_cfg())
        if not bool(cfg.get("ENABLE", False)):
            return []
        n_track, n_det = len(unmatched_trajs), len(unmatched_dets)
        if n_track == 0 or n_det == 0:
            return []
        unary = np.ones((n_track, n_det), dtype=float)
        anchor_cost = np.full((n_track, n_det), 0.5, dtype=float)
        valid = np.zeros((n_track, n_det), dtype=bool)
        track_xy, det_xy = np.zeros((n_track, 2)), np.zeros((n_det, 2))
        track_ok, det_ok = np.zeros(n_track, dtype=bool), np.zeros(n_det, dtype=bool)
        for i, traj in enumerate(unmatched_trajs):
            xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
            if xy is not None:
                track_xy[i], track_ok[i] = xy, True
        for j, det in enumerate(unmatched_dets):
            xy = self.get_bbox_xy(det, prefer_predict=False)
            if xy is not None:
                det_xy[j], det_ok[j] = xy, True
        min_age = int(cfg.get("MIN_TRACK_AGE", 2))
        min_score = float(cfg.get("MIN_DET_SCORE", 0.30))
        weights = np.asarray([
            cfg.get("W_MOTION", 0.45), cfg.get("W_RV", 0.25),
            cfg.get("W_YAW", 0.10), cfg.get("W_SIZE", 0.10), cfg.get("W_SCORE", 0.10)
        ], dtype=float)
        weights /= max(float(weights.sum()), 1e-9)
        for i, traj in enumerate(unmatched_trajs):
            if len(traj.bboxes) < min_age or not track_ok[i]:
                continue
            speed = self.get_speed_per_frame(traj)
            miss_age = int(getattr(traj, "unmatch_length", 0))
            distance_gate = min(
                float(cfg.get("BEV_GATE_BASE", 3.0))
                + miss_age * float(cfg.get("BEV_GATE_MISS_ADD", 0.55))
                + speed * float(cfg.get("BEV_GATE_SPEED_ADD", 0.12)),
                float(cfg.get("BEV_GATE_MAX", 8.0)),
            )
            for j, det in enumerate(unmatched_dets):
                score = self.get_det_score(det, 1.0)
                if not det_ok[j] or score < min_score or not self.same_category(traj, det):
                    continue
                distance = float(np.linalg.norm(track_xy[i] - det_xy[j]))
                yaw_c, yaw_diff = self.yaw_cost(traj, det)
                size_c, size_ratio = self.size_cost(traj, det)
                if (distance > distance_gate
                        or yaw_diff > float(cfg.get("YAW_GATE_DEG", 90.0))
                        or size_ratio > float(cfg.get("MAX_SIZE_RATIO", 1.90))):
                    continue
                motion_c = min(distance / max(distance_gate, 1e-6), 1.0)
                if bool(cfg.get("USE_RV_2D", True)):
                    similarity = cal_roadside_ir_similarity_inrv(
                        traj, det, self.cfg, cal_flag="Predict"
                    )
                    rv_c = 1.0 - float(np.clip(similarity, 0.0, 1.0))
                else:
                    rv_c = 0.5
                unary[i, j] = float(weights @ np.asarray([
                    motion_c, rv_c, yaw_c, size_c, 1.0 - np.clip(score, 0.0, 1.0)
                ]))
                topo_c, count = self.topology_cost(traj, det, anchors)
                anchor_cost[i, j] = topo_c if count > 0 else 0.5
                valid[i, j] = True
        age_norm = max(float(cfg.get("TRACK_AGE_NORM", 10.0)), 1.0)
        miss_decay = max(float(cfg.get("TRACK_MISS_DECAY", 4.0)), 1e-3)
        track_mass = np.asarray([
            (0.35 + 0.65 * min(len(traj.bboxes) / age_norm, 1.0))
            * np.exp(-float(getattr(traj, "unmatch_length", 0)) / miss_decay)
            for traj in unmatched_trajs
        ])
        det_mass = np.asarray([
            max(self.get_det_score(det, 1.0), min_score) ** float(cfg.get("DET_SCORE_POWER", 1.0))
            for det in unmatched_dets
        ])
        cfg["EFFECTIVE_ANCHOR_COUNT"] = len(anchors)
        sensor_cfg = self.cfg.get("IR_RECOVERY", {})
        cfg["SENSOR_X"] = float(sensor_cfg.get("SENSOR_X", 0.0))
        cfg["SENSOR_Y"] = float(sensor_cfg.get("SENSOR_Y", 0.0))
        return solve_topology_uot(
            unary, anchor_cost, valid, track_xy, det_xy, track_mass, det_mass, cfg
        ).matches

    def apply_topology_uot(self, trajs, dets, unmatched_traj_indices,
                           unmatched_det_indices, anchors):
        local_trajs = [trajs[i] for i in unmatched_traj_indices]
        local_dets = [dets[i] for i in unmatched_det_indices]
        matches = self.topology_uot_second_stage(local_trajs, local_dets, anchors)
        used_t, used_d = set(), set()
        for item in matches:
            global_ti = int(unmatched_traj_indices[item["track_idx"]])
            global_di = int(unmatched_det_indices[item["det_idx"]])
            track_age = int(len(trajs[global_ti].bboxes))
            if track_age < int(self.topology_uot_cfg().get("MIN_ACCEPT_TRACK_AGE", 0)):
                continue
            if item["unary_cost"] > float(self.topology_uot_cfg().get("MAX_ACCEPT_UNARY", 1.0)):
                continue
            if item["anchor_cost"] > float(self.topology_uot_cfg().get("MAX_ACCEPT_ANCHOR", 1.0)):
                continue
            self.all_trajs[trajs[global_ti].track_id].update(dets[global_di], item["cost"])
            if bool(self.topology_uot_cfg().get("AUDIT", False)):
                evidence = dict(item)
                evidence.update({
                    "frame": int(self.current_frame_id),
                    "track_id": int(trajs[global_ti].track_id),
                    "track_age": track_age,
                    "track_miss_age": int(getattr(trajs[global_ti], "unmatch_length", 0)),
                    "anchor_count": int(len(anchors)),
                })
                self.uot_audit.append(evidence)
            used_t.add(global_ti)
            used_d.add(global_di)
        return (
            np.asarray([i for i in unmatched_traj_indices if i not in used_t], dtype=int),
            np.asarray([i for i in unmatched_det_indices if i not in used_d], dtype=int),
        )

    def get_bbox_xy(self, bbox, prefer_predict=False):
        """
        Get BEV center xy.

        prefer_predict=True:
            娴兼ê鍘涚拠璇插絿妫板嫭绁撮悩鑸碘偓渚婄礉娓氬顩?global_xyz_lwh_yaw_predict閵?
            鐠囥儲膩瀵繒鏁ゆ禍搴ゅ缓鏉╅€涙櫠閿涘苯娲滄稉?BEV/RV/閹锋挻澧ら幁銏狀槻闁棄绨叉担璺ㄦ暏 Kalman 妫板嫭绁存担宥囩枂閵?

        prefer_predict=False:
            娴兼ê鍘涚拠璇插絿鐟欏倹绁?閾诲秴鎮庨悩鑸碘偓渚婄礉娓氬顩?global_xyz 閹?global_xyz_lwh_yaw_fusion閵?
            鐠囥儲膩瀵繒鏁ゆ禍搴㈩梾濞村顢嬫笟褋鈧?
        """
        if bbox is None:
            return None

        # 鏉炪劏鎶楁笟褝绱版导妯哄帥娴ｈ法鏁ゆ０鍕ゴ閻樿埖鈧?
        if prefer_predict:
            for name in [
                "global_xyz_lwh_yaw_predict",
                "global_xyz_predict",
                "xyz_lwh_yaw_predict",
            ]:
                if hasattr(bbox, name):
                    arr = self._to_1d_array(getattr(bbox, name))
                    if arr is not None and arr.shape[0] >= 2:
                        return arr[:2]

        # 濡偓濞村鏅堕幋鏍у幑鎼存洩绱版担璺ㄦ暏鐟欏倹绁?閾诲秴鎮庨悩鑸碘偓?
        if hasattr(bbox, "global_xyz"):
            arr = self._to_1d_array(getattr(bbox, "global_xyz"))
            if arr is not None and arr.shape[0] >= 2:
                return arr[:2]

        for name in [
            "global_xyz_lwh_yaw",
            "global_xyz_lwh_yaw_fusion",
            "global_xyz_lwh_yaw_predict",
        ]:
            if hasattr(bbox, name):
                arr = self._to_1d_array(getattr(bbox, name))
                if arr is not None and arr.shape[0] >= 2:
                    return arr[:2]

        return None

    def get_bbox_2d(self, bbox, prefer_predict=False):
        """Return an image box without using calibration or future frames."""
        if bbox is None:
            return None
        names = (
            ["x1y1x2y2_predict", "x1y1x2y2_fusion", "x1y1x2y2", "bbox_2d_predict", "bbox_2d"]
            if prefer_predict else
            ["x1y1x2y2", "x1y1x2y2_fusion", "x1y1x2y2_predict", "bbox_2d", "bbox_2d_predict"]
        )
        for name in names:
            if not hasattr(bbox, name):
                continue
            value = self._to_1d_array(getattr(bbox, name))
            if value is not None and value.shape[0] >= 4:
                x1, y1, x2, y2 = value[:4]
                if np.isfinite(value[:4]).all() and x2 > x1 and y2 > y1:
                    return value[:4].astype(float)
        return None

    def get_bottom_center_2d(self, bbox, prefer_predict=False):
        box = self.get_bbox_2d(bbox, prefer_predict=prefer_predict)
        if box is None:
            return None
        return np.asarray([(box[0] + box[2]) * 0.5, box[3]], dtype=float)

    def predict_traj_bottom_center_2d(self, traj, samples=4):
        """Causal linear image-plane prediction from recent real observations."""
        if traj is None or len(traj.bboxes) == 0:
            return None
        observations = [
            bbox for bbox in traj.bboxes
            if not bool(getattr(bbox, "is_fake", False))
            and self.get_bottom_center_2d(bbox, prefer_predict=False) is not None
        ][-max(int(samples), 2):]
        if not observations:
            return None
        if len(observations) == 1:
            return self.get_bottom_center_2d(observations[-1], prefer_predict=False)
        frames = np.asarray([float(bbox.frame_id) for bbox in observations])
        points = np.asarray([
            self.get_bottom_center_2d(bbox, prefer_predict=False) for bbox in observations
        ])
        centered = frames - frames.mean()
        denominator = float(centered @ centered)
        if denominator <= 1e-9:
            return points[-1]
        velocity = centered @ (points - points.mean(axis=0)) / denominator
        return points.mean(axis=0) + (float(self.current_frame_id) - frames.mean()) * velocity

    def image_motion_pair_cost(self, traj, det):
        predicted = self.predict_traj_bottom_center_2d(traj)
        observed = self.get_bottom_center_2d(det, prefer_predict=False)
        track_box = self.get_bbox_2d(traj.bboxes[-1], prefer_predict=False) if traj else None
        det_box = self.get_bbox_2d(det, prefer_predict=False)
        if predicted is None or observed is None or track_box is None or det_box is None:
            return 1.0
        diagonal = max(
            0.5 * (
                np.linalg.norm(track_box[2:4] - track_box[0:2])
                + np.linalg.norm(det_box[2:4] - det_box[0:2])
            ), 1.0
        )
        position_cost = min(float(np.linalg.norm(predicted - observed)) / diagonal, 1.0)
        track_area = max(float((track_box[2] - track_box[0]) * (track_box[3] - track_box[1])), 1.0)
        det_area = max(float((det_box[2] - det_box[0]) * (det_box[3] - det_box[1])), 1.0)
        scale_cost = 1.0 - min(track_area / det_area, det_area / track_area)
        return float(0.80 * position_cost + 0.20 * scale_cost)

    def historical_linear_xy(self, traj):
        """Predict the current frame from past real observations only."""
        cfg = self.cfg.get("HISTORY_MOTION", {})
        if not bool(cfg.get("ENABLE", True)) or traj is None:
            return None
        if int(getattr(traj, "unmatch_length", 0)) < int(cfg.get("MIN_MISS_AGE", 2)):
            return None
        observations = [bbox for bbox in traj.bboxes if not bool(getattr(bbox, "is_fake", False))]
        samples = int(cfg.get("SAMPLES", 4))
        observations = observations[-max(samples, 2):]
        if len(observations) < 2:
            return None
        frames = np.asarray([bbox.frame_id for bbox in observations], dtype=float)
        if self.current_frame_id - frames[-1] > int(cfg.get("MAX_EXTRAP_GAP", 25)):
            return None
        positions = np.asarray([self.get_bbox_xy(bbox, prefer_predict=False) for bbox in observations])
        if not np.isfinite(positions).all():
            return None
        centered = frames - frames.mean()
        denominator = float(centered @ centered)
        if denominator <= 1e-9:
            return None
        velocity = centered @ (positions - positions.mean(axis=0)) / denominator
        return positions.mean(axis=0) + (float(self.current_frame_id) - frames.mean()) * velocity

    def candidate_track_xy(self, traj, det):
        kalman_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
        history_xy = self.historical_linear_xy(traj)
        det_xy = self.get_bbox_xy(det, prefer_predict=False)
        if history_xy is None or det_xy is None:
            return kalman_xy
        if kalman_xy is None:
            return history_xy
        return history_xy if np.linalg.norm(history_xy - det_xy) < np.linalg.norm(kalman_xy - det_xy) else kalman_xy

    def get_bbox_yaw(self, bbox, prefer_predict=False):
        """
        Get yaw.

        prefer_predict=True:
            鏉炪劏鎶楁笟褌绱崗鍫ｎ嚢閸欐牠顣╁ù?yaw閵?
        """
        if bbox is None:
            return None

        if prefer_predict:
            for name in [
                "global_xyz_lwh_yaw_predict",
                "xyz_lwh_yaw_predict",
            ]:
                if hasattr(bbox, name):
                    arr = self._to_1d_array(getattr(bbox, name))
                    if arr is not None and arr.shape[0] >= 7:
                        return float(arr[6])

        if hasattr(bbox, "global_yaw"):
            try:
                return float(getattr(bbox, "global_yaw"))
            except Exception:
                pass

        for name in [
            "global_xyz_lwh_yaw",
            "global_xyz_lwh_yaw_fusion",
            "global_xyz_lwh_yaw_predict",
        ]:
            if hasattr(bbox, name):
                arr = self._to_1d_array(getattr(bbox, name))
                if arr is not None and arr.shape[0] >= 7:
                    return float(arr[6])

        return None

    def get_bbox_lwh(self, bbox, prefer_predict=False):
        """
        Get lwh size.

        prefer_predict=True:
            鏉炪劏鎶楁笟褌绱崗鍫ｎ嚢閸欐牠顣╁ù瀣槀鐎垫悶鈧?
        """
        if bbox is None:
            return None

        if prefer_predict:
            for name in [
                "global_xyz_lwh_yaw_predict",
                "xyz_lwh_yaw_predict",
            ]:
                if hasattr(bbox, name):
                    arr = self._to_1d_array(getattr(bbox, name))
                    if arr is not None and arr.shape[0] >= 6:
                        return np.abs(arr[3:6])

        for name in ["lwh", "global_lwh"]:
            if hasattr(bbox, name):
                arr = self._to_1d_array(getattr(bbox, name))
                if arr is not None and arr.shape[0] >= 3:
                    return np.abs(arr[:3])

        for name in [
            "global_xyz_lwh_yaw",
            "global_xyz_lwh_yaw_fusion",
            "global_xyz_lwh_yaw_predict",
        ]:
            if hasattr(bbox, name):
                arr = self._to_1d_array(getattr(bbox, name))
                if arr is not None and arr.shape[0] >= 6:
                    return np.abs(arr[3:6])

        return None

    def get_det_score(self, bbox, default=1.0):
        if bbox is None:
            return default
        for name in ["det_score", "score"]:
            if hasattr(bbox, name):
                try:
                    return float(getattr(bbox, name))
                except Exception:
                    pass
        return default

    def same_category(self, traj, det):
        if traj is None or det is None or len(traj.bboxes) == 0:
            return True
        trk_bbox = traj.bboxes[-1]
        for name in ["category", "bbox_type", "cls_type", "class_name"]:
            if hasattr(trk_bbox, name) and hasattr(det, name):
                return getattr(trk_bbox, name) == getattr(det, name)
        return True

    # ================================================================
    # Topology-guided ID recovery after Stage-1 BEV matching
    # ================================================================
    def topo_cfg(self):
        return self.cfg.get("TOPO_ID_RECOVERY", {})

    def is_topo_recovery_enabled(self):
        return bool(self.topo_cfg().get("ENABLE", True))

    def refine_primary_ambiguous_matches(self, trajs, dets, match_res, cost_matrix):
        """Refine low-margin Stage-1 components before trajectory updates.

        The original Hungarian result fixes the matched track/detection support.
        Topology-UOT may only permute identities inside an ambiguous component;
        it cannot add or remove a primary match.
        """
        cfg = self.cfg.get("PRIMARY_TOPO_REFINEMENT", {})
        matches = self._safe_match_res(match_res)
        cost_matrix = np.asarray(cost_matrix, dtype=float)
        if (not bool(cfg.get("ENABLE", False)) or len(matches) < 2
                or cost_matrix.shape != (len(trajs), len(dets))):
            return matches

        threshold_cfg = self.cfg.get("THRESHOLD", {}).get("BEV", {}).get("COST_THRE", 1.4)
        if isinstance(threshold_cfg, dict):
            values = [float(value) for value in threshold_cfg.values()]
            cost_gate = max(values) if values else 1.4
        elif isinstance(threshold_cfg, (list, tuple)):
            cost_gate = max(float(value) for value in threshold_cfg)
        else:
            cost_gate = float(threshold_cfg)
        ambiguity_margin = float(cfg.get("AMBIGUITY_MARGIN", 0.12))
        anchor_margin = float(cfg.get("ANCHOR_MARGIN", 0.18))
        anchor_cost_max = float(cfg.get("ANCHOR_COST_MAX", 0.70))
        max_component = max(int(cfg.get("MAX_COMPONENT_SIZE", 8)), 2)
        min_refinement_component = max(
            int(cfg.get("MIN_REFINEMENT_COMPONENT_SIZE", 2)), 2
        )

        matched_tracks = [int(ti) for ti, _ in matches]
        matched_dets = [int(di) for _, di in matches]
        baseline_by_track = {int(ti): int(di) for ti, di in matches}
        baseline_by_det = {int(di): int(ti) for ti, di in matches}
        audit_frames = {
            int(frame) for frame in cfg.get("AUDIT_FRAMES", [])
        }
        if (bool(cfg.get("AUDIT", False))
                and int(self.current_frame_id) in audit_frames):
            self.primary_topo_refine_audit.append({
                "kind": "stage1_snapshot",
                "frame": int(self.current_frame_id),
                "track_ids": [int(traj.track_id) for traj in trajs],
                "track_miss_ages": [
                    int(getattr(traj, "unmatch_length", 0)) for traj in trajs
                ],
                "track_xy": [
                    self.get_bbox_xy(
                        traj.bboxes[-1], prefer_predict=True
                    ).tolist()
                    for traj in trajs
                ],
                "track_uv": [
                    (
                        self.predict_traj_bottom_center_2d(traj).tolist()
                        if self.predict_traj_bottom_center_2d(traj) is not None
                        else None
                    )
                    for traj in trajs
                ],
                "det_xy": [
                    self.get_bbox_xy(
                        det, prefer_predict=False
                    ).tolist()
                    for det in dets
                ],
                "det_uv": [
                    (
                        self.get_bottom_center_2d(det, prefer_predict=False).tolist()
                        if self.get_bottom_center_2d(det, prefer_predict=False) is not None
                        else None
                    )
                    for det in dets
                ],
                "matches": matches.tolist(),
                "cost_matrix": cost_matrix.tolist(),
            })

        def alternative_margin(ti, di, along_row=True):
            assigned = float(cost_matrix[ti, di])
            alternatives = []
            if along_row:
                for other_di in range(len(dets)):
                    if other_di == di or not self.same_category(trajs[ti], dets[other_di]):
                        continue
                    value = float(cost_matrix[ti, other_di])
                    if np.isfinite(value) and value <= cost_gate:
                        alternatives.append(value)
            else:
                for other_ti in range(len(trajs)):
                    if other_ti == ti or not self.same_category(trajs[other_ti], dets[di]):
                        continue
                    value = float(cost_matrix[other_ti, di])
                    if np.isfinite(value) and value <= cost_gate:
                        alternatives.append(value)
            return (min(alternatives) - assigned) if alternatives else np.inf

        row_margin, col_margin = {}, {}
        reliable_matches = []
        for ti, di in matches:
            ti, di = int(ti), int(di)
            row_margin[(ti, di)] = alternative_margin(ti, di, True)
            col_margin[(ti, di)] = alternative_margin(ti, di, False)
            track_real_age = len([
                bbox for bbox in trajs[ti].bboxes
                if not bool(getattr(bbox, "is_fake", False))
            ])
            anchor_trk_xy = self.get_bbox_xy(trajs[ti].bboxes[-1], prefer_predict=True)
            anchor_det_xy = self.get_bbox_xy(dets[di], prefer_predict=False)
            anchor_motion_distance = (
                float(np.linalg.norm(anchor_trk_xy - anchor_det_xy))
                if anchor_trk_xy is not None and anchor_det_xy is not None else float("inf")
            )
            if (row_margin[(ti, di)] >= anchor_margin
                    and col_margin[(ti, di)] >= anchor_margin
                    and float(cost_matrix[ti, di]) <= anchor_cost_max
                    and track_real_age >= int(cfg.get("MIN_ANCHOR_TRACK_AGE", 1))
                    and anchor_motion_distance <= float(
                        cfg.get("MAX_ANCHOR_MOTION_DISTANCE", float("inf"))
                    )):
                reliable_matches.append((ti, di))

        candidate = np.zeros((len(trajs), len(dets)), dtype=bool)
        for ti, di in matches:
            ti, di = int(ti), int(di)
            baseline_cost = float(cost_matrix[ti, di])
            candidate[ti, di] = True
            limit = min(cost_gate, baseline_cost + ambiguity_margin)
            for other_di in range(len(dets)):
                value = float(cost_matrix[ti, other_di])
                if (np.isfinite(value) and value <= limit
                        and self.same_category(trajs[ti], dets[other_di])):
                    candidate[ti, other_di] = True
            for other_ti in range(len(trajs)):
                value = float(cost_matrix[other_ti, di])
                if (np.isfinite(value) and value <= limit
                        and self.same_category(trajs[other_ti], dets[di])):
                    candidate[other_ti, di] = True

        output = {int(ti): int(di) for ti, di in matches}
        for component_id, (track_indices, det_indices) in enumerate(bipartite_components(candidate)):
            if (len(track_indices) < min_refinement_component
                    or len(det_indices) < min_refinement_component
                    or max(len(track_indices), len(det_indices)) > max_component):
                continue
            # A component with baseline edges only is not ambiguous.
            edge_count = int(candidate[np.ix_(track_indices, det_indices)].sum())
            component_tracks = set(track_indices)
            component_dets = set(det_indices)
            baseline_component = [
                (int(ti), int(di)) for ti, di in matches
                if int(ti) in component_tracks and int(di) in component_dets
            ]
            baseline_count = len(baseline_component)
            if baseline_count == 0 or edge_count <= baseline_count:
                continue
            anchors = self.build_topology_anchors(
                trajs, dets,
                np.asarray([
                    (ti, di) for ti, di in reliable_matches if ti not in component_tracks
                ], dtype=int).reshape(-1, 2),
            )
            local_cost = cost_matrix[np.ix_(track_indices, det_indices)]
            local_valid = candidate[np.ix_(track_indices, det_indices)]
            finite = local_cost[local_valid]
            low = float(finite.min()) if finite.size else 0.0
            scale = max(cost_gate - low, 1e-3)
            unary = np.clip((local_cost - low) / scale, 0.0, 1.0)
            unary[~local_valid] = 1.0
            anchor_cost = np.ones_like(unary)
            image_pair_cost = np.ones_like(unary)
            track_xy = np.zeros((len(track_indices), 2), dtype=float)
            det_xy = np.zeros((len(det_indices), 2), dtype=float)
            topo_eval_cfg = dict(self.topo_cfg())
            topo_eval_cfg["MIN_ANCHORS"] = int(cfg.get("MIN_ANCHORS", 3))
            for local_ti, global_ti in enumerate(track_indices):
                track_xy[local_ti] = self.get_bbox_xy(
                    trajs[global_ti].bboxes[-1], prefer_predict=True
                )
                for local_di, global_di in enumerate(det_indices):
                    topo_cost, _ = self.cross_view_topology_cost_with_cfg(
                        trajs[global_ti], dets[global_di], anchors, topo_eval_cfg
                    )
                    anchor_cost[local_ti, local_di] = topo_cost
                    image_pair_cost[local_ti, local_di] = self.image_motion_pair_cost(
                        trajs[global_ti], dets[global_di]
                    )
            for local_di, global_di in enumerate(det_indices):
                det_xy[local_di] = self.get_bbox_xy(dets[global_di], prefer_predict=False)

            age_norm = max(float(cfg.get("TRACK_AGE_NORM", 10.0)), 1.0)
            track_mass = np.asarray([
                0.35 + 0.65 * min(len(trajs[ti].bboxes) / age_norm, 1.0)
                for ti in track_indices
            ])
            det_mass = np.asarray([
                max(self.get_det_score(dets[di], 1.0), 0.05) for di in det_indices
            ])
            ot_cfg = dict(self.topology_uot_cfg())
            ot_cfg.update({
                "W_UNARY": float(cfg.get("W_UNARY", 0.60)),
                "W_ANCHOR": float(cfg.get("W_ANCHOR", 0.20)),
                "W_GRAPH": float(cfg.get("W_GRAPH", 0.20)),
                "EFFECTIVE_ANCHOR_COUNT": len(anchors),
                "MATCH_COST_GATE": float(cfg.get("MATCH_COST_GATE", 0.95)),
                "UNMATCHED_COST_RATIO": float(cfg.get("UNMATCHED_COST_RATIO", 0.75)),
                "MIN_TRANSPORT_CONFIDENCE": 0.0,
                "MIN_CONFIDENCE_MARGIN": 0.0,
                "MIN_GRAPH_STRUCTURE_GAIN": float(cfg.get("MIN_GRAPH_STRUCTURE_GAIN", 0.005)),
                "MAX_GRAPH_BASE_REGRET": float(cfg.get("MAX_GRAPH_BASE_REGRET", 0.03)),
            })
            if len(track_indices) < 3:
                ot_cfg["W_GRAPH"] = 0.0
            sensor_cfg = self.cfg.get("IR_RECOVERY", {})
            ot_cfg["SENSOR_X"] = float(sensor_cfg.get("SENSOR_X", 0.0))
            ot_cfg["SENSOR_Y"] = float(sensor_cfg.get("SENSOR_Y", 0.0))
            unary_cfg = dict(ot_cfg)
            unary_cfg.update({"W_UNARY": 1.0, "W_ANCHOR": 0.0, "W_GRAPH": 0.0})
            unary_result = solve_topology_uot(
                unary, anchor_cost, local_valid, track_xy, det_xy,
                track_mass, det_mass, unary_cfg,
            )
            topology_eligible = (
                len(track_indices) == len(det_indices)
                and
                min(len(track_indices), len(det_indices))
                >= int(cfg.get("MIN_TOPOLOGY_COMPONENT_SIZE", 4))
                and (float(ot_cfg.get("W_ANCHOR", 0.0)) > 0.0
                     or float(ot_cfg.get("W_GRAPH", 0.0)) > 0.0)
            )
            result = (
                solve_topology_uot(
                    unary, anchor_cost, local_valid, track_xy, det_xy,
                    track_mass, det_mass, ot_cfg,
                )
                if topology_eligible else unary_result
            )

            def complete_support(candidate):
                return (
                    len(candidate.matches) == baseline_count
                    and len({int(item["track_idx"]) for item in candidate.matches}) == baseline_count
                    and len({int(item["det_idx"]) for item in candidate.matches}) == baseline_count
                )

            if not complete_support(unary_result):
                continue
            if not complete_support(result):
                result = unary_result

            unary_mapping = {
                int(item["track_idx"]): int(item["det_idx"])
                for item in unary_result.matches
            }
            topology_mapping = {
                int(item["track_idx"]): int(item["det_idx"])
                for item in result.matches
            }
            topology_proposed = topology_mapping != unary_mapping
            topology_applied = False
            anchor_gain = 0.0
            topology_unary_regret = 0.0
            image_pair_gain = 0.0
            if topology_proposed:
                unary_pairs = list(unary_mapping.items())
                topology_pairs = list(topology_mapping.items())
                anchor_gain = float(
                    np.mean([anchor_cost[i, j] for i, j in unary_pairs])
                    - np.mean([anchor_cost[i, j] for i, j in topology_pairs])
                )
                topology_unary_regret = float(
                    np.mean([unary[i, j] for i, j in topology_pairs])
                    - np.mean([unary[i, j] for i, j in unary_pairs])
                )
                image_pair_gain = float(
                    np.mean([image_pair_cost[i, j] for i, j in unary_pairs])
                    - np.mean([image_pair_cost[i, j] for i, j in topology_pairs])
                )
                graph_applied = any(item.get("graph_applied", False) for item in result.matches)
                topology_applied = (
                    topology_eligible
                    and topology_unary_regret <= float(cfg.get("MAX_TOPOLOGY_UNARY_REGRET", 0.02))
                    and image_pair_gain >= float(cfg.get("MIN_IMAGE_PAIR_GAIN", 0.01))
                    and (
                        graph_applied
                        or anchor_gain >= float(cfg.get("MIN_ANCHOR_TOPOLOGY_GAIN", 0.02))
                    )
                )
                if not topology_applied:
                    result = unary_result
            # The full method is a topology-gated trust-region refinement of
            # the original Stage-1 Hungarian assignment.  UOT provides the
            # candidate support/proposal, but must not silently replace the
            # baseline when the independent topology checks reject it.  The
            # pure-UOT ablation leaves this switch disabled.
            require_topology = bool(cfg.get("REQUIRE_TOPOLOGY_FOR_CHANGE", False))
            accept_refinement = (not require_topology) or topology_applied
            before_pairs = sorted(baseline_component)
            if accept_refinement:
                for ti, _ in baseline_component:
                    output.pop(int(ti), None)
                for item in result.matches:
                    output[int(track_indices[item["track_idx"]])] = int(det_indices[item["det_idx"]])
                after_pairs = sorted([
                    (int(track_indices[item["track_idx"]]), int(det_indices[item["det_idx"]]))
                    for item in result.matches
                ])
            else:
                after_pairs = before_pairs
            if bool(cfg.get("AUDIT", False)):
                sample = result.matches[0]
                self.primary_topo_refine_audit.append({
                    "frame": int(self.current_frame_id),
                    "component_id": int(component_id),
                    "tracks": [int(trajs[ti].track_id) for ti in track_indices],
                    "track_ages": [
                        len([bbox for bbox in trajs[ti].bboxes
                             if not bool(getattr(bbox, "is_fake", False))])
                        for ti in track_indices
                    ],
                    "track_gaps": [
                        int(getattr(trajs[ti], "unmatch_length", 0)) for ti in track_indices
                    ],
                    "before_pairs": before_pairs,
                    "after_pairs": after_pairs,
                    "changed": before_pairs != after_pairs,
                    "topology_proposed": topology_proposed,
                    "topology_applied": topology_applied,
                    "refinement_accepted": accept_refinement,
                    "anchor_topology_gain": anchor_gain,
                    "topology_unary_regret": topology_unary_regret,
                    "image_pair_gain": image_pair_gain,
                    "anchors": len(anchors),
                    "edges": edge_count,
                    "graph_proposed": bool(sample.get("graph_proposed", False)),
                    "graph_applied": bool(sample.get("graph_applied", False)),
                    "graph_structure_gain": sample.get("graph_structure_gain"),
                    "graph_base_regret": sample.get("graph_base_regret"),
                    "unary_cost_matrix": unary.tolist(),
                    "cross_view_topology_matrix": anchor_cost.tolist(),
                    "image_pair_cost_matrix": image_pair_cost.tolist(),
                    "valid_mask": local_valid.astype(int).tolist(),
                    "unary_local_mapping": unary_mapping,
                    "topology_local_mapping": topology_mapping,
                })

        return np.asarray(sorted(output.items()), dtype=int).reshape(-1, 2)

    def build_topology_anchors(self, trajs, dets, match_res):
        """
        Use reliable BEV matched pairs as topology anchors.
        The track position is the predicted position before update,
        and the detection position is the current observed position.
        """
        anchors = []
        # The final two-stage method uses BEV topology. Image-plane topology
        # is an optional ablation and should not trigger a history scan for
        # every matched trajectory in normal inference.
        use_image_topology = bool(
            self.topo_cfg().get("USE_IMAGE_TOPOLOGY", False)
        )
        match_res = self._safe_match_res(match_res)

        for trk_idx, det_idx in match_res:
            if trk_idx < 0 or trk_idx >= len(trajs) or det_idx < 0 or det_idx >= len(dets):
                continue
            traj = trajs[trk_idx]
            det = dets[det_idx]
            if traj is None or len(traj.bboxes) == 0:
                continue

            trk_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
            det_xy = self.get_bbox_xy(det, prefer_predict=False)
            if trk_xy is None or det_xy is None:
                continue

            anchors.append({
                "traj_id": traj.track_id,
                "trk_xy": trk_xy.astype(float),
                "det_xy": det_xy.astype(float),
                "trk_uv": (
                    self.predict_traj_bottom_center_2d(traj)
                    if use_image_topology else None
                ),
                "det_uv": (
                    self.get_bottom_center_2d(det, prefer_predict=False)
                    if use_image_topology else None
                ),
            })
        return anchors

    def verify_primary_matches(self, trajs, dets, match_res, cost_matrix):
        """Audit/veto Stage-1 edges with current-frame topology, using no future data."""
        cfg = self.cfg.get("PRIMARY_MATCH_VERIFY", {})
        if not bool(cfg.get("ENABLE", False)) and not bool(cfg.get("AUDIT", False)):
            return match_res
        audit_frames = {
            int(frame_id) for frame_id in cfg.get("AUDIT_FRAMES", [])
        }
        audit_this_frame = bool(cfg.get("AUDIT", False)) and (
            not audit_frames or int(self.current_frame_id) in audit_frames
        )
        anchors = self.build_topology_anchors(trajs, dets, match_res)
        kept = []
        for trk_idx, det_idx in self._safe_match_res(match_res):
            traj, det = trajs[trk_idx], dets[det_idx]
            other_anchors = [anchor for anchor in anchors if anchor["traj_id"] != traj.track_id]
            topo_eval_cfg = dict(self.topo_cfg())
            topo_eval_cfg["MIN_ANCHORS"] = int(cfg.get("COST_MIN_ANCHORS", 1))
            topo_eval_cfg["ANCHOR_RADIUS"] = float(cfg.get("ANCHOR_RADIUS", 30.0))
            topo_cost, topo_count = self.topology_cost_with_cfg(
                traj, det, other_anchors, topo_eval_cfg
            )
            real_boxes = [bbox for bbox in traj.bboxes if not bool(getattr(bbox, "is_fake", False))]
            gap = int(self.current_frame_id - real_boxes[-1].frame_id) if real_boxes else -1
            kalman_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
            history_xy = self.historical_linear_xy(traj)
            det_xy = self.get_bbox_xy(det, prefer_predict=False)
            history_distance = float(np.linalg.norm(history_xy - det_xy)) if history_xy is not None else None
            matched_cost = float(cost_matrix[int(trk_idx), int(det_idx)])
            row_values = np.asarray(cost_matrix[int(trk_idx)], dtype=float)
            col_values = np.asarray(cost_matrix[:, int(det_idx)], dtype=float)
            row_alternatives = np.delete(row_values, int(det_idx))
            col_alternatives = np.delete(col_values, int(trk_idx))
            row_second = (
                float(np.min(row_alternatives[np.isfinite(row_alternatives)]))
                if np.any(np.isfinite(row_alternatives)) else np.inf
            )
            col_second = (
                float(np.min(col_alternatives[np.isfinite(col_alternatives)]))
                if np.any(np.isfinite(col_alternatives)) else np.inf
            )
            anisotropic = self.roadside_anisotropic_motion(traj, det)
            record = {
                "frame": int(self.current_frame_id), "track_id": int(traj.track_id),
                "track_age": len(real_boxes), "observation_gap": gap,
                "topology_cost": float(topo_cost), "anchor_count": int(topo_count),
                "kalman_distance": float(np.linalg.norm(kalman_xy - det_xy)) if kalman_xy is not None else None,
                "history_distance": history_distance,
                "stage1_cost": matched_cost,
                "row_margin": float(row_second - matched_cost),
                "column_margin": float(col_second - matched_cost),
                "image_pair_cost": float(self.image_motion_pair_cost(traj, det)),
                "anisotropic_distance": (
                    anisotropic["normalized_distance"]
                    if anisotropic is not None else None
                ),
                "radial_residual": (
                    anisotropic["radial_residual"]
                    if anisotropic is not None else None
                ),
                "tangent_residual": (
                    anisotropic["tangent_residual"]
                    if anisotropic is not None else None
                ),
                "rejected": False,
            }
            reject = False
            if bool(cfg.get("ENABLE", False)):
                if gap > int(cfg.get("MAX_DIRECT_GAP", 17)):
                    reject = (
                        history_distance is None
                        or history_distance > float(cfg.get("LONG_GAP_HISTORY_GATE", 2.5))
                        or (topo_count >= int(cfg.get("MIN_ANCHORS", 3))
                            and topo_cost > float(cfg.get("LONG_GAP_TOPO_GATE", 0.20)))
                    )
                if (not reject and gap <= int(cfg.get("SHORT_GAP_MAX", 2))
                        and topo_count >= int(cfg.get("MIN_ANCHORS", 3))
                        and topo_cost > float(cfg.get("TOPOLOGY_VETO_GATE", 0.65))):
                    reject = True
            record["rejected"] = reject
            if audit_this_frame:
                self.primary_match_audit.append(record)
            if not reject:
                kept.append((int(trk_idx), int(det_idx)))
        return np.asarray(kept, dtype=int).reshape(-1, 2)

    def get_anchor_subset(self, traj_xy, anchors):
        cfg = self.topo_cfg()
        k = int(cfg.get("K_NEIGHBORS", 5))
        radius = float(cfg.get("ANCHOR_RADIUS", 25.0))

        if traj_xy is None or len(anchors) == 0:
            return []

        items = []
        for a in anchors:
            d = float(np.linalg.norm(traj_xy - a["trk_xy"]))
            if d <= radius:
                items.append((d, a))
        items.sort(key=lambda x: x[0])
        return [a for _, a in items[:k]]

    def topology_order_cost(self, old_xy, old_anchor_xy, new_xy, new_anchor_xy):
        """
        Sensor-centric radial/bearing order consistency.
        This is more suitable for roadside view than simple x/y sign.
        """
        ir_cfg = self.cfg.get("IR_RECOVERY", {})
        sensor_xy = np.array([
            float(ir_cfg.get("SENSOR_X", 0.0)),
            float(ir_cfg.get("SENSOR_Y", 0.0)),
        ], dtype=float)

        def rb(p):
            v = p - sensor_xy
            return np.linalg.norm(v), np.arctan2(v[1], v[0])

        old_r, old_b = rb(old_xy)
        old_ar, old_ab = rb(old_anchor_xy)
        new_r, new_b = rb(new_xy)
        new_ar, new_ab = rb(new_anchor_xy)

        old_radial_sign = np.sign(old_r - old_ar)
        new_radial_sign = np.sign(new_r - new_ar)

        old_bearing_sign = np.sign(norm_realative_radian(old_b - old_ab))
        new_bearing_sign = np.sign(norm_realative_radian(new_b - new_ab))

        radial_cost = 0.0 if old_radial_sign == new_radial_sign else 1.0
        bearing_cost = 0.0 if old_bearing_sign == new_bearing_sign else 1.0
        return 0.5 * radial_cost + 0.5 * bearing_cost

    def topology_cost(self, traj, det, anchors):
        cfg = self.topo_cfg()
        if not bool(cfg.get("USE_ANCHOR_TOPOLOGY", True)):
            return 0.0, 0
        min_anchors = int(cfg.get("MIN_ANCHORS", 3))
        dist_norm = float(cfg.get("DIST_NORM", 10.0))
        w_rel_dist = float(cfg.get("W_REL_DIST", 0.40))
        w_rel_angle = float(cfg.get("W_REL_ANGLE", 0.35))
        w_order = float(cfg.get("W_ORDER", 0.25))

        if traj is None or det is None or len(traj.bboxes) == 0:
            return 1.0, 0

        trk_xy = self.candidate_track_xy(traj, det)
        det_xy = self.get_bbox_xy(det, prefer_predict=False)
        if trk_xy is None or det_xy is None:
            return 1.0, 0

        anchor_subset = self.get_anchor_subset(trk_xy, anchors)
        if len(anchor_subset) < min_anchors:
            allow_sparse = bool(cfg.get("ALLOW_SPARSE_TOPO", False))
            sparse_cost = float(cfg.get("SPARSE_TOPO_COST", 0.60))
            if allow_sparse and len(anchor_subset) > 0:
                return sparse_cost, len(anchor_subset)
            return 1.0, len(anchor_subset)

        costs = []
        for a in anchor_subset:
            old_vec = trk_xy - a["trk_xy"]
            new_vec = det_xy - a["det_xy"]

            old_dist = np.linalg.norm(old_vec)
            new_dist = np.linalg.norm(new_vec)
            rel_dist_cost = min(abs(new_dist - old_dist) / max(dist_norm, 1e-6), 1.0)

            old_ang = np.arctan2(old_vec[1], old_vec[0])
            new_ang = np.arctan2(new_vec[1], new_vec[0])
            rel_angle_cost = abs(norm_realative_radian(new_ang - old_ang)) / np.pi
            rel_angle_cost = min(max(rel_angle_cost, 0.0), 1.0)

            order_cost = self.topology_order_cost(trk_xy, a["trk_xy"], det_xy, a["det_xy"])

            costs.append(w_rel_dist * rel_dist_cost + w_rel_angle * rel_angle_cost + w_order * order_cost)

        return float(np.mean(costs)), len(anchor_subset)

    def bev_motion_cost(self, traj, det):
        cfg = self.topo_cfg()
        if traj is None or det is None or len(traj.bboxes) == 0:
            return 1.0, np.inf
        trk_xy = self.candidate_track_xy(traj, det)
        det_xy = self.get_bbox_xy(det, prefer_predict=False)
        if trk_xy is None or det_xy is None:
            return 1.0, np.inf
        dist = float(np.linalg.norm(trk_xy - det_xy))
        gate = float(cfg.get("BEV_DIST_GATE", 6.0))
        return min(dist / max(gate, 1e-6), 1.0), dist

    def roadside_anisotropic_motion(self, traj, det):
        """Range-adaptive radial/tangential residual for roadside sensing.

        Far-range depth estimates are substantially noisier along the sensor
        ray than perpendicular to it.  Treating both directions equally turns
        a one-frame depth jump into a track death and a new birth.  This
        normalized residual preserves a strict tangential gate while allowing
        uncertainty-supported radial recovery inside the existing Stage-2 UOT.
        """
        cfg = self.cfg.get(
            "ANISOTROPIC_MOTION",
            self.topo_cfg().get("ANISOTROPIC_MOTION", {}),
        )
        if not bool(cfg.get("ENABLE", False)):
            return None
        if traj is None or det is None or len(traj.bboxes) == 0:
            return None

        predicted = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
        observed = self.get_bbox_xy(det, prefer_predict=False)
        if predicted is None or observed is None:
            return None

        sensor_cfg = self.cfg.get("IR_RECOVERY", {})
        sensor = np.asarray([
            float(sensor_cfg.get("SENSOR_X", 0.0)),
            float(sensor_cfg.get("SENSOR_Y", 0.0)),
        ], dtype=float)
        ray = predicted - sensor
        radial_range = float(np.linalg.norm(ray))
        if radial_range <= 1e-6:
            return None
        radial_axis = ray / radial_range
        tangent_axis = np.asarray([-radial_axis[1], radial_axis[0]], dtype=float)
        residual = observed - predicted
        radial_residual = float(np.dot(residual, radial_axis))
        tangent_residual = float(np.dot(residual, tangent_axis))
        miss_age = max(int(getattr(traj, "unmatch_length", 0)), 0)

        radial_sigma = (
            float(cfg.get("RADIAL_SIGMA_BASE", 1.0))
            + float(cfg.get("RADIAL_SIGMA_RANGE", 0.04)) * radial_range
            + float(cfg.get("RADIAL_SIGMA_MISS", 0.25)) * miss_age
        )
        tangent_sigma = (
            float(cfg.get("TANGENT_SIGMA_BASE", 0.55))
            + float(cfg.get("TANGENT_SIGMA_RANGE", 0.006)) * radial_range
            + float(cfg.get("TANGENT_SIGMA_MISS", 0.08)) * miss_age
        )
        radial_sigma = max(radial_sigma, 1e-3)
        tangent_sigma = max(tangent_sigma, 1e-3)
        normalized = float(np.sqrt(
            (radial_residual / radial_sigma) ** 2
            + (tangent_residual / tangent_sigma) ** 2
        ))
        return {
            "normalized_distance": normalized,
            "radial_residual": abs(radial_residual),
            "tangent_residual": abs(tangent_residual),
            "radial_sigma": radial_sigma,
            "tangent_sigma": tangent_sigma,
            "radial_range": radial_range,
        }

    def yaw_cost(self, traj, det):
        if traj is None or det is None or len(traj.bboxes) == 0:
            return 0.5, 0.0
        yaw1 = self.get_bbox_yaw(traj.bboxes[-1], prefer_predict=True)
        yaw2 = self.get_bbox_yaw(det, prefer_predict=False)
        if yaw1 is None or yaw2 is None:
            return 0.5, 0.0

        diff = abs(norm_realative_radian(yaw1 - yaw2))
        if bool(self.topo_cfg().get("YAW_FLIP_TOLERANT", True)):
            diff = min(diff, abs(np.pi - diff))
        diff_deg = diff * 180.0 / np.pi
        return min(diff / (np.pi / 2.0), 1.0), diff_deg

    def size_cost(self, traj, det):
        if traj is None or det is None or len(traj.bboxes) == 0:
            return 0.5, 1.0
        s1 = self.get_bbox_lwh(traj.bboxes[-1], prefer_predict=True)
        s2 = self.get_bbox_lwh(det, prefer_predict=False)
        if s1 is None or s2 is None:
            return 0.5, 1.0
        s1 = np.maximum(np.asarray(s1, dtype=float), 1e-3)
        s2 = np.maximum(np.asarray(s2, dtype=float), 1e-3)
        ratios = np.maximum(s1 / s2, s2 / s1)
        max_ratio = float(np.max(ratios))
        return min((max_ratio - 1.0) / 1.0, 1.0), max_ratio

    def motion_smooth_cost(self, traj, det):
        cfg = self.topo_cfg()
        if not bool(cfg.get("USE_MOTION_SMOOTH", True)):
            return 0.0
        if traj is None or det is None or len(traj.bboxes) < 2:
            return 0.3

        p0 = self.get_bbox_xy(traj.bboxes[-2])
        p1 = self.get_bbox_xy(traj.bboxes[-1])
        p2 = self.get_bbox_xy(det)
        if p0 is None or p1 is None or p2 is None:
            return 0.3

        v_old = p1 - p0
        v_new = p2 - p1
        speed_old = np.linalg.norm(v_old)
        speed_new = np.linalg.norm(v_new)

        if speed_old < 1e-3:
            return min(speed_new / 5.0, 1.0)

        speed_cost = min(abs(speed_new - speed_old) / max(speed_old, 1.0), 1.0)
        denom = max(np.linalg.norm(v_old) * np.linalg.norm(v_new), 1e-6)
        cos_sim = float(np.dot(v_old, v_new) / denom)
        cos_sim = min(max(cos_sim, -1.0), 1.0)
        direction_cost = 0.5 * (1.0 - cos_sim)
        return float(0.6 * speed_cost + 0.4 * direction_cost)

    def pass_topology_basic_gates(self, traj, det):
        cfg = self.topo_cfg()

        if not self.same_category(traj, det):
            return False

        min_track_age = int(cfg.get("MIN_TRACK_AGE", 3))
        if traj is None or len(traj.bboxes) < min_track_age:
            return False

        min_det_score = float(cfg.get("MIN_DET_SCORE", 0.30))
        if self.get_det_score(det, 1.0) < min_det_score:
            return False

        _, dist = self.bev_motion_cost(traj, det)
        if dist > float(cfg.get("BEV_DIST_GATE", 6.0)):
            return False
        real_boxes = [bbox for bbox in traj.bboxes if not bool(getattr(bbox, "is_fake", False))]
        if real_boxes:
            gap = int(self.current_frame_id - real_boxes[-1].frame_id)
            if gap > int(self.cfg.get("PRIMARY_MATCH_VERIFY", {}).get("MAX_DIRECT_GAP", 17)):
                history_xy = self.historical_linear_xy(traj)
                det_xy = self.get_bbox_xy(det, prefer_predict=False)
                if (history_xy is None or det_xy is None
                        or np.linalg.norm(history_xy - det_xy) > float(
                            self.cfg.get("PRIMARY_MATCH_VERIFY", {}).get("LONG_GAP_HISTORY_GATE", 2.5)
                        )):
                    return False

        _, yaw_diff = self.yaw_cost(traj, det)
        if yaw_diff > float(cfg.get("YAW_GATE_DEG", 90.0)):
            return False

        _, max_ratio = self.size_cost(traj, det)
        if max_ratio > float(cfg.get("MAX_SIZE_RATIO", 1.80)):
            return False

        return True

    def topology_id_recovery_after_bev(self, unmatched_trajs, unmatched_dets, anchors):
        """Stage 2: topology-conditioned Partial-UOT recovery."""
        cfg = self.topo_cfg()
        if not bool(cfg.get("USE_ANCHOR_TOPOLOGY", True)):
            anchors = []
        if not self.is_topo_recovery_enabled():
            return []
        if len(unmatched_trajs) == 0 or len(unmatched_dets) == 0:
            return []

        audit_enabled = bool(cfg.get("AUDIT", False))
        audit_frames = {
            int(frame_id) for frame_id in cfg.get("AUDIT_FRAMES", [])
        }
        audit_this_frame = audit_enabled and (
            not audit_frames or int(self.current_frame_id) in audit_frames
        )
        temporal_global_cfg = self.cfg.get("TEMPORAL_TOPOLOGY_TRUST", {})
        min_anchors = int(cfg.get("MIN_ANCHORS", 3))
        if (len(anchors) < min_anchors
                and not bool(cfg.get("ALLOW_SPARSE_TOPO", False))
                and not bool(
                    temporal_global_cfg.get(
                        "ALLOW_SPARSE_RADIAL_CANDIDATES", False
                    )
                )
                and not audit_this_frame):
            return []

        n_track, n_det = len(unmatched_trajs), len(unmatched_dets)
        cost_gate = float(cfg.get("COST_GATE", 0.60))
        topo_gate = float(cfg.get("TOPO_COST_GATE", 0.65))
        max_topology_weight = float(cfg.get("MAX_TOPOLOGY_WEIGHT", 0.35))
        anchor_saturation = max(float(cfg.get("ANCHOR_SATURATION", 3.0)), 1e-6)
        loose_distance = float(cfg.get("CANDIDATE_BEV_GATE", 8.0))
        loose_yaw = float(cfg.get("CANDIDATE_YAW_GATE_DEG", 120.0))
        loose_size = float(cfg.get("CANDIDATE_MAX_SIZE_RATIO", 2.0))
        topk = max(int(cfg.get("CANDIDATE_TOPK", 3)), 1)

        unary = np.ones((n_track, n_det), dtype=float)
        anchor_cost = np.ones((n_track, n_det), dtype=float)
        base_cost = np.ones((n_track, n_det), dtype=float) * 1e6
        prevalid = np.zeros((n_track, n_det), dtype=bool)
        occlusion_probe = np.zeros((n_track, n_det), dtype=bool)
        track_xy = np.zeros((n_track, 2), dtype=float)
        det_xy = np.zeros((n_det, 2), dtype=float)
        for ti, traj in enumerate(unmatched_trajs):
            xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
            if xy is not None:
                track_xy[ti] = xy
        for di, det in enumerate(unmatched_dets):
            xy = self.get_bbox_xy(det, prefer_predict=False)
            if xy is not None:
                det_xy[di] = xy

        evidence_by_pair = {}
        for ti, traj in enumerate(unmatched_trajs):
            if traj is None or len(traj.bboxes) < int(cfg.get("MIN_TRACK_AGE", 3)):
                if audit_this_frame and traj is not None:
                    real_boxes = [
                        bbox for bbox in traj.bboxes
                        if not bool(getattr(bbox, "is_fake", False))
                    ]
                    observation_gap = (
                        int(self.current_frame_id - real_boxes[-1].frame_id)
                        if real_boxes else None
                    )
                    self.topo_id_audit.append({
                        "kind": "track_rejected",
                        "reason": "min_track_age",
                        "frame": int(self.current_frame_id),
                        "track_id": int(traj.track_id),
                        "track_age": len(real_boxes),
                        "observation_gap": observation_gap,
                    })
                continue
            for di, det in enumerate(unmatched_dets):
                det_score = self.get_det_score(det, 1.0)
                if not self.same_category(traj, det):
                    if audit_this_frame:
                        self.topo_id_audit.append({
                            "kind": "pair_rejected",
                            "reason": "category",
                            "frame": int(self.current_frame_id),
                            "track_id": int(traj.track_id),
                            "det_index": int(di),
                            "det_score": float(det_score),
                        })
                    continue
                if det_score < float(cfg.get("MIN_DET_SCORE", 0.30)):
                    if audit_this_frame:
                        self.topo_id_audit.append({
                            "kind": "pair_rejected",
                            "reason": "det_score",
                            "frame": int(self.current_frame_id),
                            "track_id": int(traj.track_id),
                            "det_index": int(di),
                            "det_score": float(det_score),
                        })
                    continue
                motion_cost, motion_distance = self.bev_motion_cost(traj, det)
                yaw_c, yaw_difference = self.yaw_cost(traj, det)
                size_c, size_ratio = self.size_cost(traj, det)
                anisotropic = self.roadside_anisotropic_motion(traj, det)
                image_pair_cost = self.image_motion_pair_cost(traj, det)
                jump_cfg = self.cfg.get("DEPTH_JUMP_RESCUE", {})
                real_boxes = [
                    bbox for bbox in traj.bboxes
                    if not bool(getattr(bbox, "is_fake", False))
                ]
                observation_gap = (
                    int(self.current_frame_id - real_boxes[-1].frame_id)
                    if real_boxes else 0
                )
                extended_jump = observation_gap > 1
                jump_min_track_age = int(jump_cfg.get(
                    "EXTENDED_MIN_TRACK_AGE" if extended_jump else "MIN_TRACK_AGE",
                    jump_cfg.get("MIN_TRACK_AGE", 8),
                ))
                jump_max_image_cost = float(jump_cfg.get(
                    "EXTENDED_MAX_IMAGE_COST" if extended_jump else "MAX_IMAGE_COST",
                    jump_cfg.get("MAX_IMAGE_COST", 0.20),
                ))
                jump_max_radial = float(jump_cfg.get(
                    "EXTENDED_MAX_RADIAL_RESIDUAL" if extended_jump else "MAX_RADIAL_RESIDUAL",
                    jump_cfg.get("MAX_RADIAL_RESIDUAL", 20.0),
                ))
                jump_max_tangent = float(jump_cfg.get(
                    "EXTENDED_MAX_TANGENT_RESIDUAL" if extended_jump else "MAX_TANGENT_RESIDUAL",
                    jump_cfg.get("MAX_TANGENT_RESIDUAL", 1.0),
                ))
                depth_jump_trusted = (
                    bool(jump_cfg.get("ENABLE", False))
                    and anisotropic is not None
                    and observation_gap <= int(jump_cfg.get("MAX_GAP", 1))
                    and len(real_boxes) >= jump_min_track_age
                    and self.get_det_score(det, 1.0)
                    >= float(jump_cfg.get("MIN_DET_SCORE", 0.85))
                    and anisotropic["radial_residual"]
                    <= jump_max_radial
                    and anisotropic["tangent_residual"]
                    <= jump_max_tangent
                    and image_pair_cost <= jump_max_image_cost
                )
                temporal_cfg = self.cfg.get("TEMPORAL_TOPOLOGY_TRUST", {})
                temporal_long_candidate = (
                    bool(temporal_cfg.get("ENABLE", False))
                    and anisotropic is not None
                    and int(temporal_cfg.get("MIN_GAP", 3))
                    <= observation_gap
                    <= int(temporal_cfg.get("MAX_GAP", 40))
                    and len(real_boxes) >= int(
                        temporal_cfg.get("MIN_TRACK_AGE", 5)
                    )
                    and self.get_det_score(det, 1.0) >= float(
                        temporal_cfg.get("MIN_DET_SCORE", 0.90)
                    )
                    and image_pair_cost <= float(
                        temporal_cfg.get("MAX_IMAGE_COST", 0.20)
                    )
                    and anisotropic["normalized_distance"] <= float(
                        temporal_cfg.get("MAX_ANISOTROPIC_DISTANCE", 1.20)
                    )
                    and size_ratio <= float(
                        temporal_cfg.get("MAX_SIZE_RATIO", 1.80)
                    )
                )
                temporal_radial_candidate = (
                    bool(temporal_cfg.get("ENABLE", False))
                    and anisotropic is not None
                    and int(temporal_cfg.get("RADIAL_MIN_GAP", 3))
                    <= observation_gap
                    <= int(temporal_cfg.get("RADIAL_MAX_GAP", 8))
                    and len(real_boxes) >= int(
                        temporal_cfg.get("RADIAL_MIN_TRACK_AGE", 15)
                    )
                    and self.get_det_score(det, 1.0) >= float(
                        temporal_cfg.get("MIN_DET_SCORE", 0.90)
                    )
                    and image_pair_cost <= float(
                        temporal_cfg.get("RADIAL_MAX_IMAGE_COST", 0.13)
                    )
                    and anisotropic["radial_residual"] <= float(
                        temporal_cfg.get("RADIAL_MAX_RESIDUAL", 10.0)
                    )
                    and anisotropic["tangent_residual"] <= float(
                        temporal_cfg.get("RADIAL_MAX_TANGENT_RESIDUAL", 1.10)
                    )
                    and size_ratio <= float(
                        temporal_cfg.get("RADIAL_MAX_SIZE_RATIO", 1.40)
                    )
                )
                temporal_candidate = (
                    temporal_long_candidate or temporal_radial_candidate
                )
                jump_size_gate = float(
                    jump_cfg.get("MAX_SIZE_RATIO", loose_size)
                )
                temporal_size_gate = float(
                    temporal_cfg.get("MAX_SIZE_RATIO", loose_size)
                )
                size_gate = (
                    jump_size_gate if depth_jump_trusted
                    else temporal_size_gate if temporal_candidate
                    else loose_size
                )
                if ((motion_distance > loose_distance
                     and not depth_jump_trusted and not temporal_candidate)
                        or yaw_difference > loose_yaw or size_ratio > size_gate):
                    if audit_this_frame:
                        reject_reasons = []
                        if motion_distance > loose_distance and not depth_jump_trusted:
                            reject_reasons.append("motion_distance")
                        if yaw_difference > loose_yaw:
                            reject_reasons.append("yaw")
                        if size_ratio > size_gate:
                            reject_reasons.append("size")
                        history_xy = self.historical_linear_xy(traj)
                        observed_xy = self.get_bbox_xy(det, prefer_predict=False)
                        self.topo_id_audit.append({
                            "kind": "pair_rejected",
                            "reason": "+".join(reject_reasons),
                            "frame": int(self.current_frame_id),
                            "track_id": int(traj.track_id),
                            "track_age": len(real_boxes),
                            "observation_gap": observation_gap,
                            "det_index": int(di),
                            "det_score": float(det_score),
                            "motion_cost": float(motion_cost),
                            "motion_distance": float(motion_distance),
                            "history_distance": (
                                float(np.linalg.norm(history_xy - observed_xy))
                                if history_xy is not None and observed_xy is not None
                                else None
                            ),
                            "yaw_difference": float(yaw_difference),
                            "size_ratio": float(size_ratio),
                            "image_pair_cost": float(image_pair_cost),
                            "anisotropic_distance": (
                                anisotropic["normalized_distance"]
                                if anisotropic is not None else None
                            ),
                            "radial_residual": (
                                anisotropic["radial_residual"]
                                if anisotropic is not None else None
                            ),
                            "tangent_residual": (
                                anisotropic["tangent_residual"]
                                if anisotropic is not None else None
                            ),
                            "depth_jump_trusted": bool(depth_jump_trusted),
                        })
                    continue
                topo_cost, topo_count = self.topology_cost(traj, det, anchors)
                if (
                    temporal_radial_candidate
                    and 0 < topo_count < min_anchors
                ):
                    topo_cost = float(
                        temporal_cfg.get("RADIAL_SPARSE_TOPO_COST", 0.60)
                    )
                temporal_topology_trusted = (
                    (
                        temporal_long_candidate
                        and topo_count >= int(
                            temporal_cfg.get("MIN_ANCHORS", 3)
                        )
                        and topo_cost <= float(
                            temporal_cfg.get("MAX_TOPOLOGY_COST", 0.17)
                        )
                    )
                    or (
                        temporal_radial_candidate
                        and topo_count >= int(
                            temporal_cfg.get("RADIAL_MIN_ANCHORS", 1)
                        )
                        and topo_cost <= float(
                            temporal_cfg.get(
                                "RADIAL_MAX_TOPOLOGY_COST", 0.60
                            )
                        )
                    )
                )
                if (
                    depth_jump_trusted
                    and observation_gap > 1
                    and topo_count > int(
                        jump_cfg.get("MAX_ANCHORS_FOR_EXTENDED_GAP", 2)
                    )
                ):
                    depth_jump_trusted = False
                smooth_cost = self.motion_smooth_cost(traj, det)
                # Historical predictive likelihood. The candidate position
                # selects the more reliable of the Kalman and robust history
                # extrapolations, while the variance grows with observation
                # gap. Yaw and size remain safety gates rather than extra
                # additive terms in the transport objective.
                history_sigma = (
                    float(cfg.get("HISTORY_SIGMA_BASE", 1.25))
                    + float(cfg.get("HISTORY_SIGMA_GAP", 0.30))
                    * max(float(observation_gap), 0.0)
                )
                history_sigma = max(history_sigma, 1e-3)
                unary_cost = float(
                    1.0 - np.exp(-0.5 * (motion_distance / history_sigma) ** 2)
                )
                topology_reliability = max_topology_weight * (
                    1.0 - np.exp(-float(topo_count) / anchor_saturation)
                )
                anisotropic_cfg = self.cfg.get(
                    "ANISOTROPIC_MOTION",
                    cfg.get("ANISOTROPIC_MOTION", {}),
                )
                anisotropic_unary_trusted = (
                    anisotropic is not None
                    and observation_gap <= int(
                        anisotropic_cfg.get("MAX_UNARY_GAP", 2)
                    )
                )
                if anisotropic_unary_trusted:
                    unary_cost = float(
                        1.0 - np.exp(
                            -0.5 * anisotropic["normalized_distance"] ** 2
                        )
                    )
                if depth_jump_trusted:
                    image_weight = float(np.clip(
                        jump_cfg.get("IMAGE_UNARY_WEIGHT", 0.70), 0.0, 1.0
                    ))
                    unary_cost = float(
                        (1.0 - image_weight) * unary_cost
                        + image_weight * image_pair_cost
                    )
                elif temporal_radial_candidate:
                    image_weight = float(np.clip(
                        temporal_cfg.get(
                            "RADIAL_IMAGE_UNARY_WEIGHT", 0.85
                        ),
                        0.0,
                        1.0,
                    ))
                    unary_cost = float(
                        (1.0 - image_weight) * unary_cost
                        + image_weight * image_pair_cost
                    )
                final_cost = (
                    (1.0 - topology_reliability) * unary_cost
                    + topology_reliability * topo_cost
                )

                unary[ti, di] = float(np.clip(unary_cost, 0.0, 1.0))
                anchor_cost[ti, di] = float(np.clip(topo_cost, 0.0, 1.0))
                base_cost[ti, di] = float(final_cost)
                prevalid[ti, di] = True
                kalman_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
                history_xy = self.historical_linear_xy(traj)
                observed_xy = self.get_bbox_xy(det, prefer_predict=False)
                kalman_distance = (
                    float(np.linalg.norm(kalman_xy - observed_xy))
                    if kalman_xy is not None and observed_xy is not None
                    else None
                )
                history_distance = (
                    float(np.linalg.norm(history_xy - observed_xy))
                    if history_xy is not None and observed_xy is not None
                    else None
                )
                occlusion_cfg = self.cfg.get("OCCLUSION_CONTINUITY", {})
                occlusion_probe[ti, di] = bool(
                    occlusion_cfg.get("ENABLE", False)
                    and int(occlusion_cfg.get("MIN_GAP", 3))
                    <= observation_gap
                    <= int(occlusion_cfg.get("MAX_GAP", 6))
                    and len(real_boxes) >= int(
                        occlusion_cfg.get("MIN_TRACK_AGE", 15)
                    )
                    and det_score >= float(
                        occlusion_cfg.get("MIN_DET_SCORE", 0.95)
                    )
                    and topo_count <= int(
                        occlusion_cfg.get("MAX_ANCHORS", 2)
                    )
                    and final_cost <= float(
                        occlusion_cfg.get("MAX_FINAL_COST", 0.30)
                    )
                    and motion_distance <= float(
                        occlusion_cfg.get("MAX_MOTION_DISTANCE", 1.50)
                    )
                    and history_distance is not None
                    and history_distance <= float(
                        occlusion_cfg.get("MAX_HISTORY_DISTANCE", 1.10)
                    )
                    and image_pair_cost <= float(
                        occlusion_cfg.get("MAX_IMAGE_COST", 0.20)
                    )
                    and anisotropic is not None
                    and anisotropic["radial_residual"] <= float(
                        occlusion_cfg.get("MAX_RADIAL_RESIDUAL", 1.00)
                    )
                    and anisotropic["tangent_residual"] <= float(
                        occlusion_cfg.get("MAX_TANGENT_RESIDUAL", 2.50)
                    )
                    and size_ratio <= float(
                        occlusion_cfg.get("MAX_SIZE_RATIO", 1.15)
                    )
                    and yaw_difference <= float(
                        occlusion_cfg.get("MAX_YAW_DEG", 10.0)
                    )
                )
                evidence_by_pair[(ti, di)] = {
                    "kind": "candidate",
                    "frame": int(self.current_frame_id), "track_id": int(traj.track_id),
                    "track_age": len(real_boxes),
                    "observation_gap": observation_gap,
                    "final_cost": float(final_cost), "unary_cost": float(unary_cost),
                    "topology_cost": float(topo_cost), "anchor_count": int(topo_count),
                    "motion_cost": float(motion_cost), "motion_distance": float(motion_distance),
                    "smooth_cost": float(smooth_cost), "yaw_cost": float(yaw_c),
                    "topology_reliability": float(topology_reliability),
                    "yaw_difference": float(yaw_difference), "size_cost": float(size_c),
                    "size_ratio": float(size_ratio),
                    "kalman_distance": kalman_distance,
                    "history_distance": history_distance,
                    "anisotropic_distance": (
                        anisotropic["normalized_distance"]
                        if anisotropic is not None else None
                    ),
                    "radial_residual": (
                        anisotropic["radial_residual"]
                        if anisotropic is not None else None
                    ),
                    "tangent_residual": (
                        anisotropic["tangent_residual"]
                        if anisotropic is not None else None
                    ),
                    "image_pair_cost": float(image_pair_cost),
                    "depth_jump_trusted": bool(depth_jump_trusted),
                    "temporal_topology_trusted": bool(
                        temporal_topology_trusted
                    ),
                    "occlusion_continuity_trusted": False,
                }

        # A short occlusion may leave too few reliable topology anchors.  In
        # that case, admit only a mutually unique, strongly motion-consistent
        # edge into the same Stage-2 transport problem.  This is not a later
        # recovery pass: it only defines the causal support of Partial-UOT.
        for ti, di in zip(*np.nonzero(occlusion_probe)):
            mutually_unique = (
                int(np.count_nonzero(occlusion_probe[ti, :])) == 1
                and int(np.count_nonzero(occlusion_probe[:, di])) == 1
            )
            evidence = evidence_by_pair.get((int(ti), int(di)))
            if evidence is not None:
                evidence["occlusion_continuity_trusted"] = bool(
                    mutually_unique
                )

        if audit_this_frame:
            self.topo_id_audit.extend(dict(item) for item in evidence_by_pair.values())

        # Bidirectional union Top-K keeps genuine 2x2 ambiguity while remaining sparse.
        valid = np.zeros_like(prevalid)
        rank_cost = unary + float(cfg.get("CANDIDATE_ANCHOR_RANK_WEIGHT", 0.15)) * anchor_cost
        for ti in range(n_track):
            indices = np.flatnonzero(prevalid[ti])
            for di in indices[np.argsort(rank_cost[ti, indices])[:topk]]:
                valid[ti, int(di)] = True
        for di in range(n_det):
            indices = np.flatnonzero(prevalid[:, di])
            for ti in indices[np.argsort(rank_cost[indices, di])[:topk]]:
                valid[int(ti), di] = True

        def safe_accept(ti, di):
            evidence = evidence_by_pair.get((int(ti), int(di)))
            if evidence is None:
                return False
            anisotropic_cfg = self.cfg.get(
                "ANISOTROPIC_MOTION",
                cfg.get("ANISOTROPIC_MOTION", {}),
            )
            anisotropic_trusted = (
                bool(anisotropic_cfg.get("ENABLE", False))
                and evidence["observation_gap"]
                <= int(anisotropic_cfg.get("MAX_TRUST_GAP", 2))
                and evidence.get("anisotropic_distance") is not None
                and evidence["anisotropic_distance"]
                <= float(anisotropic_cfg.get("MAX_NORMALIZED_DISTANCE", 1.35))
                and evidence.get("radial_residual") is not None
                and evidence["radial_residual"]
                <= float(anisotropic_cfg.get("MAX_RADIAL_RESIDUAL", 8.0))
                and evidence.get("tangent_residual") is not None
                and evidence["tangent_residual"]
                <= float(anisotropic_cfg.get("MAX_TANGENT_RESIDUAL", 1.5))
            )
            depth_jump_trusted = bool(evidence.get("depth_jump_trusted", False))
            temporal_topology_trusted = bool(
                evidence.get("temporal_topology_trusted", False)
            )
            occlusion_continuity_trusted = bool(
                evidence.get("occlusion_continuity_trusted", False)
            )
            topology_trusted = (
                evidence["topology_cost"] <= topo_gate
                or (
                    (
                        anisotropic_trusted
                        or depth_jump_trusted
                        or temporal_topology_trusted
                        or occlusion_continuity_trusted
                    )
                    and evidence["anchor_count"] < int(cfg.get("MIN_ANCHORS", 3))
                )
            )
            sparse_min_observations = max(
                int(cfg.get("SPARSE_MIN_REAL_OBSERVATIONS", 0)), 0
            )
            sparse_history_trusted = not (
                evidence["anchor_count"] < int(cfg.get("MIN_ANCHORS", 3))
                and evidence["track_age"] < sparse_min_observations
            )
            return (
                evidence["final_cost"] <= cost_gate
                and topology_trusted
                and sparse_history_trusted
                and (
                    evidence["motion_cost"] <= float(cfg.get("MAX_MOTION_COST", 1.0))
                    or anisotropic_trusted
                    or depth_jump_trusted
                    or temporal_topology_trusted
                    or occlusion_continuity_trusted
                )
                and (
                    not bool(cfg.get("REQUIRE_HISTORY_TRUST", False))
                    or (
                        (
                            evidence.get("history_distance") is not None
                            and evidence["history_distance"]
                            <= float(cfg.get("MAX_HISTORY_DISTANCE", 1.0))
                        )
                        or anisotropic_trusted
                        or depth_jump_trusted
                        or temporal_topology_trusted
                        or occlusion_continuity_trusted
                    )
                )
                and evidence["yaw_difference"] <= float(cfg.get("YAW_GATE_DEG", 90.0))
                and evidence["size_ratio"] <= (
                    float(self.cfg.get("DEPTH_JUMP_RESCUE", {}).get(
                        "MAX_SIZE_RATIO",
                        cfg.get("MAX_SIZE_RATIO", 1.80),
                    ))
                    if depth_jump_trusted
                    else float(self.cfg.get(
                        "TEMPORAL_TOPOLOGY_TRUST", {}
                    ).get(
                        "MAX_SIZE_RATIO",
                        cfg.get("MAX_SIZE_RATIO", 1.80),
                    ))
                    if temporal_topology_trusted
                    else float(cfg.get("MAX_SIZE_RATIO", 1.80))
                )
            )

        # Project hard physical/history constraints onto the transport support
        # before solving.  Post-hoc rejection alone lets an infeasible
        # low-cost edge absorb transport mass and suppress a valid identity
        # recovery in the same component.
        for ti, di in zip(*np.nonzero(valid)):
            if not safe_accept(int(ti), int(di)):
                valid[int(ti), int(di)] = False

        candidates = [
            (float(base_cost[ti, di]), int(ti), int(di))
            for ti, di in zip(*np.nonzero(valid))
        ]

        assignment_mode = str(cfg.get("ASSIGNMENT_MODE", "Greedy")).lower()
        if assignment_mode in ("racpgwuot", "rac-pgwuot"):
            ot_cfg = dict(self.topology_uot_cfg())
            ot_cfg.update({
                "W_UNARY": float(cfg.get("OT_W_UNARY", 0.60)),
                "W_ANCHOR": float(cfg.get("OT_W_ANCHOR", 0.20)),
                "W_GRAPH": float(cfg.get("OT_W_GRAPH", 0.20)),
                "EFFECTIVE_ANCHOR_COUNT": len(anchors),
                "MATCH_COST_GATE": float(cfg.get("OT_MATCH_COST_GATE", 0.58)),
                "PLAN_BONUS": float(cfg.get("OT_PLAN_BONUS", 0.02)),
                "MIN_TRANSPORT_CONFIDENCE": float(cfg.get("OT_MIN_CONFIDENCE", 0.25)),
                "MIN_CONFIDENCE_MARGIN": float(cfg.get("OT_MIN_MARGIN", 0.03)),
            })
            sensor_cfg = self.cfg.get("IR_RECOVERY", {})
            ot_cfg["SENSOR_X"] = float(sensor_cfg.get("SENSOR_X", 0.0))
            ot_cfg["SENSOR_Y"] = float(sensor_cfg.get("SENSOR_Y", 0.0))
            age_norm = max(float(ot_cfg.get("TRACK_AGE_NORM", 10.0)), 1.0)
            miss_decay = max(float(ot_cfg.get("TRACK_MISS_DECAY", 4.0)), 1e-3)
            track_mass = np.asarray([
                (0.35 + 0.65 * min(len(traj.bboxes) / age_norm, 1.0))
                * np.exp(-float(getattr(traj, "unmatch_length", 0)) / miss_decay)
                for traj in unmatched_trajs
            ])
            det_mass = np.asarray([
                max(self.get_det_score(det, 1.0), float(cfg.get("MIN_DET_SCORE", 0.35)))
                for det in unmatched_dets
            ])
            result_matches = solve_componentwise_topology_uot(
                unary, anchor_cost, valid, track_xy, det_xy, track_mass, det_mass, ot_cfg
            )
            matches = [
                (item["track_idx"], item["det_idx"], float(base_cost[item["track_idx"], item["det_idx"]]))
                for item in result_matches
                if safe_accept(item["track_idx"], item["det_idx"])
            ]
            if audit_this_frame:
                for item in result_matches:
                    if not safe_accept(item["track_idx"], item["det_idx"]):
                        continue
                    evidence = dict(evidence_by_pair.get((item["track_idx"], item["det_idx"]), {}))
                    evidence.update({
                        "transport_confidence": item["confidence"],
                        "transport_margin": item["margin"],
                        "graph_cost": item["graph_cost"],
                        "transport_mass": item["transport_mass"],
                          "component_tracks": item["component_tracks"],
                          "component_detections": item["component_detections"],
                          "relational_component": item["relational_component"],
                          "graph_proposed": item.get("graph_proposed", False),
                          "graph_applied": item.get("graph_applied", False),
                          "graph_structure_gain": item.get("graph_structure_gain"),
                          "graph_base_regret": item.get("graph_base_regret"),
                      })
                    self.topo_id_audit.append(evidence)
            return matches

        if assignment_mode == "hungarian":
            if not candidates:
                return []
            matrix = np.full((len(unmatched_trajs), len(unmatched_dets)), 1e6, dtype=float)
            for cost, ti, di in candidates:
                matrix[int(ti), int(di)] = min(matrix[int(ti), int(di)], float(cost))
            rows, columns = linear_sum_assignment(matrix)
            matches = [
                (int(ti), int(di), float(matrix[ti, di]))
                for ti, di in zip(rows, columns)
                if np.isfinite(matrix[ti, di]) and safe_accept(ti, di)
            ]
            if audit_this_frame:
                self.topo_id_audit.extend(
                    evidence_by_pair[(ti, di)] for ti, di, _ in matches
                    if (ti, di) in evidence_by_pair
                )
            return matches

        if assignment_mode == "partialot":
            matches = self.partial_ot_assignment(
                candidates,
                len(unmatched_trajs),
                len(unmatched_dets),
                cost_gate,
                float(cfg.get("UNMATCHED_COST_RATIO", 0.5)),
            )
            matches = [match for match in matches if safe_accept(match[0], match[1])]
            if audit_this_frame:
                self.topo_id_audit.extend(evidence_by_pair[(ti, di)] for ti, di, _ in matches if (ti, di) in evidence_by_pair)
            return matches

        # Backward-compatible greedy matching for ablations.
        candidates.sort(key=lambda x: x[0])
        used_t, used_d = set(), set()
        matches = []
        for cost, ti, di in candidates:
            if ti in used_t or di in used_d or not safe_accept(ti, di):
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di, float(cost)))
        return matches

    def suppress_one_frame_shadow_births(
        self, trajs, dets, unmatched_traj_indices, unmatched_det_indices, transform_matrix
    ):
        """Delay a birth that is a 2D near-match but an implausible 3D jump.

        A high-confidence detector can occasionally output one frame at the
        correct image location with corrupted depth.  Updating the mature
        trajectory corrupts its motion state, while immediate birth creates a
        one-frame ID flicker.  We therefore hold the first such observation for
        one frame.  A spatially consistent observation in the next frame is
        released for normal birth, so persistent new objects are only delayed.
        """
        cfg = self.cfg.get("BIRTH_SHADOW_SUPPRESSION", {})
        if not bool(cfg.get("ENABLE", False)):
            self.pending_shadow_births = []
            return np.asarray(unmatched_det_indices, dtype=int)

        previous = [
            item for item in self.pending_shadow_births
            if int(self.current_frame_id) - int(item["frame"]) == 1
        ]
        self.pending_shadow_births = []
        if len(unmatched_traj_indices) == 0 or len(unmatched_det_indices) == 0:
            return np.asarray(unmatched_det_indices, dtype=int)

        local_trajs = [trajs[int(i)] for i in unmatched_traj_indices]
        local_dets = [dets[int(i)] for i in unmatched_det_indices]
        rv_cost, _, _ = cost_calculate_general(
            local_trajs, local_dets, self.cfg, transform_matrix, is_rv=True
        )
        rv_threshold = float(self.cfg["THRESHOLD"]["RV"]["COST_THRE"][0])
        max_near_miss_cost = float(cfg.get("MAX_NEAR_MISS_RV_COST", -0.29))
        min_age = int(cfg.get("MIN_TRACK_AGE", 15))
        min_score = float(cfg.get("MIN_DET_SCORE", 0.90))
        min_bev = float(cfg.get("MIN_BEV_JUMP", 4.5))
        max_bev = float(cfg.get("MAX_BEV_JUMP", 8.0))
        max_yaw = float(cfg.get("MAX_YAW_DEG", 45.0))
        max_size = float(cfg.get("MAX_SIZE_RATIO", 1.35))
        confirm_dist = float(cfg.get("CONFIRM_BEV_DISTANCE", 3.0))

        suppressed = set()
        for local_di, det in enumerate(local_dets):
            det_xy = self.get_bbox_xy(det, prefer_predict=False)
            if det_xy is None or self.get_det_score(det, 1.0) < min_score:
                continue
            confirmed = any(
                np.linalg.norm(det_xy - item["xy"]) <= confirm_dist for item in previous
            )
            if confirmed:
                continue
            for local_ti, traj in enumerate(local_trajs):
                cost = float(rv_cost[local_ti, local_di])
                if (not np.isfinite(cost) or cost <= rv_threshold
                        or cost > max_near_miss_cost or len(traj.bboxes) < min_age):
                    continue
                trk_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
                if trk_xy is None:
                    continue
                jump = float(np.linalg.norm(trk_xy - det_xy))
                _, yaw_diff = self.yaw_cost(traj, det)
                _, size_ratio = self.size_cost(traj, det)
                if (min_bev <= jump <= max_bev
                        and yaw_diff <= max_yaw and size_ratio <= max_size):
                    suppressed.add(local_di)
                    self.pending_shadow_births.append({
                        "frame": int(self.current_frame_id),
                        "xy": np.asarray(det_xy, dtype=float),
                    })
                    break

        return np.asarray([
            int(det_idx) for local_di, det_idx in enumerate(unmatched_det_indices)
            if local_di not in suppressed
        ], dtype=int)


    # ================================================================
    # Conservative lost-track reappearance ID recovery
    # ================================================================
    def reappear_cfg(self):
        # 閺備即鍘ょ純顔兼健娴兼ê鍘涢敍娑樺悑鐎硅妫?LOST_TRACK_RECOVERY
        if "REAPPEAR_ID_RECOVERY" in self.cfg:
            return self.cfg.get("REAPPEAR_ID_RECOVERY", {})
        return self.cfg.get("LOST_TRACK_RECOVERY", {})

    def is_reappear_recovery_enabled(self):
        return bool(self.reappear_cfg().get("ENABLE", True))

    def get_lost_age(self, track_id):
        return int(self.lost_meta.get(track_id, {}).get("lost_age", 0))

    def get_speed_per_frame(self, traj):
        if traj is None or len(traj.bboxes) < 2:
            return 0.0
        p0 = self.get_bbox_xy(traj.bboxes[-2], prefer_predict=False)
        p1 = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=False)
        if p0 is None or p1 is None:
            return 0.0
        return float(np.linalg.norm(p1 - p0))

    def get_reappear_position_gate(self, traj, cfg):
        lost_age = self.get_lost_age(traj.track_id)
        speed = self.get_speed_per_frame(traj)

        base = float(cfg.get("POS_GATE_BASE", 2.5))
        miss_add = float(cfg.get("POS_GATE_MISS_ADD", 0.25))
        speed_add = float(cfg.get("POS_GATE_SPEED_ADD", 0.30))
        max_gate = float(cfg.get("POS_GATE_MAX", 6.0))

        gate = base + lost_age * miss_add + speed * speed_add
        return min(gate, max_gate)

    def reappear_position_cost(self, traj, det, cfg):
        trk_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
        det_xy = self.get_bbox_xy(det, prefer_predict=False)
        if trk_xy is None or det_xy is None:
            return 1.0, np.inf, 0.0

        dist = float(np.linalg.norm(trk_xy - det_xy))
        gate = self.get_reappear_position_gate(traj, cfg)

        return min(dist / max(gate, 1e-6), 1.0), dist, gate

    def get_anchor_subset_with_cfg(self, traj_xy, anchors, cfg):
        k = int(cfg.get("K_NEIGHBORS", 5))
        radius = float(cfg.get("ANCHOR_RADIUS", 22.0))

        if traj_xy is None or len(anchors) == 0:
            return []

        items = []
        for a in anchors:
            d = float(np.linalg.norm(traj_xy - a["trk_xy"]))
            if d <= radius:
                items.append((d, a))
        items.sort(key=lambda x: x[0])
        return [a for _, a in items[:k]]

    def topology_cost_with_cfg(self, traj, det, anchors, cfg):
        min_anchors = int(cfg.get("MIN_ANCHORS", 3))
        dist_norm = float(cfg.get("DIST_NORM", 10.0))

        w_rel_dist = float(cfg.get("W_REL_DIST", 0.40))
        w_rel_angle = float(cfg.get("W_REL_ANGLE", 0.35))
        w_order = float(cfg.get("W_ORDER", 0.25))

        if traj is None or det is None or len(traj.bboxes) == 0:
            return 1.0, 0

        trk_xy = self.get_bbox_xy(traj.bboxes[-1], prefer_predict=True)
        det_xy = self.get_bbox_xy(det, prefer_predict=False)
        if trk_xy is None or det_xy is None:
            return 1.0, 0

        anchor_subset = self.get_anchor_subset_with_cfg(trk_xy, anchors, cfg)
        if len(anchor_subset) < min_anchors:
            return 1.0, len(anchor_subset)

        costs = []
        for a in anchor_subset:
            old_vec = trk_xy - a["trk_xy"]
            new_vec = det_xy - a["det_xy"]

            old_dist = np.linalg.norm(old_vec)
            new_dist = np.linalg.norm(new_vec)
            rel_dist_cost = min(abs(new_dist - old_dist) / max(dist_norm, 1e-6), 1.0)

            old_ang = np.arctan2(old_vec[1], old_vec[0])
            new_ang = np.arctan2(new_vec[1], new_vec[0])
            rel_angle_cost = abs(norm_realative_radian(new_ang - old_ang)) / np.pi
            rel_angle_cost = min(max(rel_angle_cost, 0.0), 1.0)

            order_cost = self.topology_order_cost(trk_xy, a["trk_xy"], det_xy, a["det_xy"])

            costs.append(
                w_rel_dist * rel_dist_cost
                + w_rel_angle * rel_angle_cost
                + w_order * order_cost
            )

        return float(np.mean(costs)), len(anchor_subset)

    def image_topology_cost_with_cfg(self, traj, det, anchors, cfg):
        """Depth-invariant relational signature in the roadside image plane."""
        if traj is None or det is None or len(traj.bboxes) == 0:
            return 1.0, 0
        trk_uv = self.predict_traj_bottom_center_2d(traj)
        det_uv = self.get_bottom_center_2d(det, prefer_predict=False)
        if trk_uv is None or det_uv is None:
            return 1.0, 0
        valid_anchors = [
            anchor for anchor in anchors
            if anchor.get("trk_uv") is not None and anchor.get("det_uv") is not None
        ]
        if not valid_anchors:
            return 1.0, 0
        valid_anchors.sort(key=lambda anchor: float(np.linalg.norm(trk_uv - anchor["trk_uv"])))
        valid_anchors = valid_anchors[:max(int(cfg.get("IMAGE_K_NEIGHBORS", 7)), 1)]
        if len(valid_anchors) < int(cfg.get("MIN_ANCHORS", 3)):
            return 1.0, len(valid_anchors)

        log_scale = max(float(cfg.get("IMAGE_LOG_DISTANCE_SCALE", np.log(2.0))), 1e-6)
        w_distance = float(cfg.get("IMAGE_W_DISTANCE", 0.35))
        w_angle = float(cfg.get("IMAGE_W_ANGLE", 0.35))
        w_order = float(cfg.get("IMAGE_W_ORDER", 0.30))
        normalizer = max(w_distance + w_angle + w_order, 1e-6)
        costs = []
        for anchor in valid_anchors:
            old_vec = trk_uv - np.asarray(anchor["trk_uv"], dtype=float)
            new_vec = det_uv - np.asarray(anchor["det_uv"], dtype=float)
            old_distance = max(float(np.linalg.norm(old_vec)), 1.0)
            new_distance = max(float(np.linalg.norm(new_vec)), 1.0)
            distance_cost = min(abs(np.log(new_distance / old_distance)) / log_scale, 1.0)
            old_angle = np.arctan2(old_vec[1], old_vec[0])
            new_angle = np.arctan2(new_vec[1], new_vec[0])
            angle_cost = min(abs(norm_realative_radian(new_angle - old_angle)) / np.pi, 1.0)
            order_cost = 0.5 * (
                float(np.sign(old_vec[0]) != np.sign(new_vec[0]))
                + float(np.sign(old_vec[1]) != np.sign(new_vec[1]))
            )
            costs.append(
                (w_distance * distance_cost + w_angle * angle_cost + w_order * order_cost)
                / normalizer
            )
        return float(np.mean(costs)), len(valid_anchors)

    def cross_view_topology_cost_with_cfg(self, traj, det, anchors, cfg):
        """Fuse 3D and image-plane topology with the image cue dominant."""
        cost_3d, count_3d = self.topology_cost_with_cfg(traj, det, anchors, cfg)
        cost_2d, count_2d = self.image_topology_cost_with_cfg(traj, det, anchors, cfg)
        w_3d = max(float(cfg.get("CROSS_VIEW_W_3D", 0.25)), 0.0) if count_3d else 0.0
        w_2d = max(float(cfg.get("CROSS_VIEW_W_2D", 0.75)), 0.0) if count_2d else 0.0
        total = w_3d + w_2d
        if total <= 1e-9:
            return 1.0, 0
        return float((w_3d * cost_3d + w_2d * cost_2d) / total), max(count_3d, count_2d)

    def pass_reappear_basic_gates(self, traj, det, cfg):
        if traj is None or det is None or len(traj.bboxes) == 0:
            return False

        if not self.same_category(traj, det):
            return False

        # 閸欘亜鍘戠拋鍛婂灇閻旂喕寤烘潻纭呯箻閸?reappear recovery閿涘矂浼╅崗宥囩叚鏉炪劏鎶楁稊杈ㄤ划婢?
        min_track_age = int(cfg.get("MIN_TRACK_AGE", 8))
        if len(traj.bboxes) < min_track_age:
            return False

        # lost 婢额亙绠欐稉宥嗕划婢跺稄绱濋梼鍙夘剾閺傛媽婧呯悮顐︽晩鐠囶垱甯撮幋鎰＋鏉?
        max_lost_age = int(cfg.get("MAX_LOST_AGE", 15))
        if self.get_lost_age(traj.track_id) > max_lost_age:
            return False

        min_det_score = float(cfg.get("MIN_DET_SCORE", 0.40))
        if self.get_det_score(det, default=1.0) < min_det_score:
            return False

        _, dist, gate = self.reappear_position_cost(traj, det, cfg)
        if dist > gate:
            return False

        yaw_c, yaw_diff = self.yaw_cost(traj, det)
        if yaw_diff > float(cfg.get("YAW_GATE_DEG", 90.0)):
            return False

        size_c, max_ratio = self.size_cost(traj, det)
        if max_ratio > float(cfg.get("MAX_SIZE_RATIO", 1.70)):
            return False

        return True

    def move_track_to_lost_pool(self, track_id, frame_id):
        """
        active track 鏉堟儳鍩岄崚鐘绘珟閻樿埖鈧焦妞傞敍灞肩瑝缁斿鍩㈡潻娑樺弳 all_dead_trajs閿?
        閼板本妲搁崗鍫ｇ箻閸?lost pool閿涘瞼鐡戝鍛翠紕閹糕€虫倵闁插秵鏌婇崙铏瑰箛閹垹顦查崢?ID閵?
        """
        if track_id not in self.all_trajs:
            return

        cfg = self.reappear_cfg()
        traj = self.all_trajs[track_id]

        min_track_age = int(cfg.get("MIN_TRACK_AGE", 8))
        if len(traj.bboxes) < min_track_age:
            self.all_dead_trajs[track_id] = traj
            del self.all_trajs[track_id]
            return

        self.lost_trajs[track_id] = traj
        self.lost_meta[track_id] = {
            "lost_age": 0,
            "start_lost_frame": frame_id,
        }
        del self.all_trajs[track_id]

    def prune_lost_tracks(self):
        cfg = self.reappear_cfg()
        max_lost_age = int(cfg.get("MAX_LOST_AGE", 15))

        for track_id in list(self.lost_trajs.keys()):
            if self.get_lost_age(track_id) > max_lost_age:
                self.all_dead_trajs[track_id] = self.lost_trajs[track_id]
                del self.lost_trajs[track_id]
                if track_id in self.lost_meta:
                    del self.lost_meta[track_id]

    def recover_lost_tracks_before_birth(self, dets, unmatched_det_indices, anchors):
        """
        閸欘亜婀?birth 閸撳秷袝閸欐垹娈戞穱婵嗙暓閺?ID 閹垹顦查妴?

        鐎瑰啩绗夐弨鐟板綁閻滅増婀?BEV / 閹锋挻澧?/ RV 娑撶粯绁︾粙瀣剁礉閸欘亣袙閸愮绱?
            lost track 閻╊喗鐖ｉ柌宥嗘煀閸戣櫣骞囬弮璁圭礉閺堫亜灏柊?detection 鐞氼偆娲块幒?birth 閹存劖鏌?ID 閻ㄥ嫰妫舵０妯糕偓?
        """
        cfg = self.reappear_cfg()

        if not self.is_reappear_recovery_enabled():
            return unmatched_det_indices

        if len(self.lost_trajs) == 0 or len(unmatched_det_indices) == 0:
            return unmatched_det_indices

        lost_ids = sorted(self.lost_trajs.keys())
        local_dets = [dets[int(i)] for i in unmatched_det_indices]

        use_topo_veto = bool(cfg.get("USE_TOPOLOGY_AS_VETO", True))
        require_topo = bool(cfg.get("REQUIRE_TOPOLOGY_WHEN_AVAILABLE", True))
        min_anchors = int(cfg.get("MIN_ANCHORS", 3))
        topo_gate = float(cfg.get("TOPO_COST_GATE", 0.60))

        recovery_gate = float(cfg.get("RECOVERY_COST_GATE", 0.50))

        w_pos = float(cfg.get("W_POS", 0.55))
        w_vel = float(cfg.get("W_VEL", 0.20))
        w_yaw = float(cfg.get("W_YAW", 0.10))
        w_size = float(cfg.get("W_SIZE", 0.10))
        w_topo = float(cfg.get("W_TOPO", 0.05))

        candidates = []

        for li, track_id in enumerate(lost_ids):
            traj = self.lost_trajs[track_id]

            for local_di, det in enumerate(local_dets):
                audit_item = None
                if bool(cfg.get("AUDIT", False)):
                    _, audit_dist, audit_gate = self.reappear_position_cost(traj, det, cfg)
                    _, audit_yaw = self.yaw_cost(traj, det)
                    _, audit_size = self.size_cost(traj, det)
                    audit_item = {
                        "frame": int(self.current_frame_id), "track_id": int(track_id),
                        "lost_age": self.get_lost_age(track_id), "track_age": len(traj.bboxes),
                        "det_index": int(unmatched_det_indices[local_di]),
                        "distance": audit_dist, "position_gate": audit_gate,
                        "yaw_deg": audit_yaw, "size_ratio": audit_size,
                        "det_score": self.get_det_score(det, 1.0), "accepted": False,
                    }
                    if audit_dist <= float(cfg.get("AUDIT_DISTANCE", 15.0)):
                        self.reappear_audit.append(audit_item)
                if not self.pass_reappear_basic_gates(traj, det, cfg):
                    continue

                pos_c, dist, pos_gate = self.reappear_position_cost(traj, det, cfg)
                vel_c = self.motion_smooth_cost(traj, det)
                yaw_c, _ = self.yaw_cost(traj, det)
                size_c, _ = self.size_cost(traj, det)

                topo_c = 0.0
                anchor_num = 0

                if use_topo_veto and len(anchors) >= min_anchors:
                    topo_c, anchor_num = self.topology_cost_with_cfg(traj, det, anchors, cfg)
                    if require_topo and topo_c > topo_gate:
                        continue
                elif bool(cfg.get("REQUIRE_TOPOLOGY_ALWAYS", False)):
                    continue

                final_c = (
                    w_pos * pos_c
                    + w_vel * vel_c
                    + w_yaw * yaw_c
                    + w_size * size_c
                    + w_topo * topo_c
                )

                if final_c <= recovery_gate:
                    candidates.append((final_c, li, local_di))
                    if audit_item is not None:
                        audit_item.update({
                            "candidate": True, "final_cost": float(final_c),
                            "topology_cost": float(topo_c), "anchor_count": int(anchor_num),
                        })

        if str(cfg.get("ASSIGNMENT_MODE", "Greedy")).lower() == "partialot":
            selected = self.partial_ot_assignment(
                candidates,
                len(lost_ids),
                len(local_dets),
                recovery_gate,
                float(cfg.get("UNMATCHED_COST_RATIO", 0.5)),
            )
            candidates = [(cost, li, local_di) for li, local_di, cost in selected]
        else:
            candidates.sort(key=lambda x: x[0])

        used_lost = set()
        used_det = set()
        recovered_local_dets = set()

        for cost, li, local_di in candidates:
            if li in used_lost or local_di in used_det:
                continue

            track_id = lost_ids[li]
            if track_id not in self.lost_trajs:
                continue

            det = local_dets[local_di]
            traj = self.lost_trajs[track_id]

            # 閸忔娊鏁敍姘划婢跺秵妫?ID閿涘矁鈧奔绗夐弰?birth 閺?ID
            traj.update(det, float(cost))
            self.all_trajs[track_id] = traj

            del self.lost_trajs[track_id]
            if track_id in self.lost_meta:
                del self.lost_meta[track_id]

            used_lost.add(li)
            used_det.add(local_di)
            recovered_local_dets.add(local_di)
            if bool(cfg.get("AUDIT", False)):
                for item in reversed(self.reappear_audit):
                    if item["frame"] == int(self.current_frame_id) and item["track_id"] == int(track_id):
                        item["accepted"] = True
                        break

        remaining = [
            int(det_idx)
            for local_di, det_idx in enumerate(unmatched_det_indices)
            if local_di not in recovered_local_dets
        ]
        return np.array(remaining, dtype=int)


    # ================================================================
    # Main tracking function
    # ================================================================
    def track_single_frame(self, frame_info):
        self.current_frame_id = frame_info.frame_id
        self.predict_before_associate()

        trajs = self.get_trajectory_bbox(self.all_trajs)
        dets = frame_info.bboxes
        trajs_cnt, dets_cnt = len(trajs), len(dets)

        # ------------------------------------------------------------
        # Stage 1: BEV / 3D matching
        # ------------------------------------------------------------
        match_res, match_costs, cost_matrix = match_trajs_and_dets(
            trajs, dets, self.cfg, return_full_cost=True
        )
        match_res = self._safe_match_res(match_res)
        match_res = self.refine_primary_ambiguous_matches(
            trajs, dets, match_res, cost_matrix
        )
        match_costs = np.asarray([
            float(cost_matrix[int(ti), int(di)]) for ti, di in match_res
        ], dtype=float)
        match_res = self.verify_primary_matches(trajs, dets, match_res, cost_matrix)

        matched_traj_indices = set(match_res[:, 0].tolist()) if len(match_res) > 0 else set()
        matched_det_indices = set(match_res[:, 1].tolist()) if len(match_res) > 0 else set()

        unmatched_traj_indices = np.array(
            [i for i in range(trajs_cnt) if i not in matched_traj_indices], dtype=int
        )
        unmatched_det_indices = np.array(
            [i for i in range(dets_cnt) if i not in matched_det_indices], dtype=int
        )

        # Use reliable BEV matches as topology anchors before updating them.
        anchors = self.build_topology_anchors(trajs, dets, match_res)

        # Update BEV matched trajectories.
        for trk_idx, det_idx in match_res:
            if trk_idx < 0 or trk_idx >= trajs_cnt or det_idx < 0 or det_idx >= dets_cnt:
                continue
            track_id = trajs[trk_idx].track_id
            try:
                matched_cost = float(cost_matrix[trk_idx, det_idx])
            except Exception:
                matched_cost = 0.0
            self.all_trajs[track_id].update(dets[det_idx], matched_cost)

        # ------------------------------------------------------------
        # Stage 2: one unified topology-conditioned Partial-UOT recovery.
        # Active unmatched and short-term lost tracks compete in the same
        # transport problem; there is no later RV or reappearance matcher.
        # ------------------------------------------------------------
        recovered_traj_indices = set()
        recovered_det_indices = set()

        unmatched_trajs_after_bev = [trajs[i] for i in unmatched_traj_indices]
        lost_ids = sorted(self.lost_trajs.keys())
        unified_recovery_trajs = unmatched_trajs_after_bev + [
            self.lost_trajs[track_id] for track_id in lost_ids
        ]
        unmatched_dets_after_bev = [dets[i] for i in unmatched_det_indices]

        topo_matches = self.topology_id_recovery_after_bev(
            unified_recovery_trajs, unmatched_dets_after_bev, anchors
        )

        for local_ti, local_di, topo_cost in topo_matches:
            global_di = int(unmatched_det_indices[local_di])
            if local_ti < len(unmatched_trajs_after_bev):
                global_ti = int(unmatched_traj_indices[local_ti])
                track_id = trajs[global_ti].track_id
                self.all_trajs[track_id].update(dets[global_di], float(topo_cost))
                recovered_traj_indices.add(global_ti)
            else:
                lost_index = int(local_ti - len(unmatched_trajs_after_bev))
                track_id = int(lost_ids[lost_index])
                recovered = self.lost_trajs[track_id]
                recovered.update(dets[global_di], float(topo_cost))
                self.all_trajs[track_id] = recovered
                del self.lost_trajs[track_id]
                self.lost_meta.pop(track_id, None)
            recovered_det_indices.add(global_di)

        unmatched_traj_indices = np.array(
            [i for i in unmatched_traj_indices if i not in recovered_traj_indices], dtype=int
        )
        unmatched_det_indices = np.array(
            [i for i in unmatched_det_indices if i not in recovered_det_indices], dtype=int
        )

        # ------------------------------------------------------------
        # Unmatched tracks update after Stage 2 recovery fails
        # ------------------------------------------------------------
        unmatched_det_indices = self.suppress_one_frame_shadow_births(
            trajs,
            dets,
            unmatched_traj_indices,
            unmatched_det_indices,
            frame_info.transform_matrix,
        )

        for global_ti in unmatched_traj_indices:
            if global_ti < 0 or global_ti >= len(trajs):
                continue
            track_id = trajs[global_ti].track_id
            self.all_trajs[track_id].unmatch_update(frame_info.frame_id)

        # ------------------------------------------------------------
        # Birth new trajectories for remaining unmatched detections
        # ------------------------------------------------------------
        birth_cfg = self.cfg.get("BIRTH", {})
        min_birth_score = float(birth_cfg.get("MIN_SCORE", -1.0))

        for det_idx in unmatched_det_indices:
            det_idx = int(det_idx)
            if det_idx < 0 or det_idx >= len(dets):
                continue

            # 婵″倹鐏夐柊宥囩枂娴?BIRTH.MIN_SCORE閿涘苯鍨担搴″瀻 unmatched detection 娑撳秴鍟€閻╁瓨甯?birth 閺?ID閵?
            # 閸樼喍鍞惍浣圭梾閺堝顕伴崣?BIRTH.MIN_SCORE閿涘苯娲滃銈堢殶鐠囥儱寮弫棰佺瑝娴兼氨鏁撻弫鍫涒偓?
            if self.get_det_score(dets[det_idx], default=1.0) < min_birth_score:
                continue

            self.all_trajs[self.track_id_counter] = Trajectory(
                track_id=self.track_id_counter,
                init_bbox=dets[det_idx],
                cfg=self.cfg,
            )
            self.track_id_counter += 1

        # ------------------------------------------------------------
        # Move dead active trajectories into lost pool first
        # ------------------------------------------------------------
        for track_id in list(self.all_trajs.keys()):
            if self.all_trajs[track_id].status_flag == 4:
                self.move_track_to_lost_pool(track_id, frame_info.frame_id)

        # Expire old lost tracks
        self.prune_lost_tracks()

        output_trajs = self.get_output_trajs(frame_info.frame_id)
        return output_trajs

    def get_output_trajs(self, frame_id):
        output_trajs = {}
        for track_id in list(self.all_trajs.keys()):
            if self.all_trajs[track_id].status_flag == 1 or frame_id < 3:
                bbox = self.all_trajs[track_id].bboxes[-1]
                if bbox.det_score == self.all_trajs[track_id]._is_filter_predict_box:
                    continue
                output_trajs[track_id] = bbox
                self.all_trajs[track_id].is_output = True
        return output_trajs

    def post_processing(self):
        trajs = {}
        for track_id in self.all_dead_trajs.keys():
            traj = self.all_dead_trajs[track_id]
            traj.filtering()
            trajs[track_id] = traj
        for track_id in self.all_trajs.keys():
            traj = self.all_trajs[track_id]
            traj.filtering()
            trajs[track_id] = traj
        for track_id in self.lost_trajs.keys():
            traj = self.lost_trajs[track_id]
            traj.filtering()
            trajs[track_id] = traj
        return trajs
