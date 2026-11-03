# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import numpy as np
import copy

from .bbox import BBox
from typing import List
from kalmanfilter.extend_kalman import *

np.set_printoptions(formatter={"float": "{:0.4f}".format})

def linear_func(x, a, b):
    return a * x + b


def _wrap_angle(angle):
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


class Trajectory:
    def __init__(
        self,
        track_id,
        init_bbox=None,
        first_bbox=True,
        cfg=None,
    ):
        self.track_id = track_id
        self.category_num = cfg["CATEGORY_MAP_TO_NUMBER"][init_bbox.category]

        self.first_bbox = first_bbox
        self.track_length = 1
        self.unmatch_length = 0
        self.out_range_length = 0
        self.is_output = False
        self.first_updated_frame = init_bbox.frame_id
        self.last_updated_frame = init_bbox.frame_id
        self.cfg = cfg
        self.bboxes: List[BBox] = [init_bbox]
        self.matched_scores = []

        cv_init_pose = np.array(init_bbox.global_xyz_lwh_yaw[:2] + init_bbox.global_velocity)
        ca_init_pose = np.array(init_bbox.global_xyz_lwh_yaw[:2] + [0, 0, 0, 0])
        ctra_init_pose = np.array(
            init_bbox.global_xyz_lwh_yaw[:2] + [0.1, 0.1, 0.1, 0.1]
        )
        
        cv_init_yaw = np.array([init_bbox.global_yaw, 0.0])
        cv_init_size = np.array([init_bbox.lwh[0], init_bbox.lwh[1], 0.0, 0.0])

        self.frame_rate = cfg["FRAME_RATE"]
        self.cost_mode = cfg["MATCHING"]["BEV"]["COST_MODE"][self.category_num]
        self._cache_bbox_len = cfg["THRESHOLD"]["TRAJECTORY_THRE"]["CACHE_BBOX_LENGTH"][
            self.category_num
        ]
        self._max_predict_len = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "PREDICT_BBOX_LENGTH"
        ][self.category_num]
        self._max_unmatch_len = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "MAX_UNMATCH_LENGTH"
        ][self.category_num]
        self._confirmed_track_length = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "CONFIRMED_TRACK_LENGTH"
        ][self.category_num]
        self._delet_out_track_length = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "DELET_OUT_VIEW_LENGTH"
        ][self.category_num]
        self._confirmed_det_score = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "CONFIRMED_DET_SCORE"
        ][self.category_num]
        self._confirmed_match_score = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "CONFIRMED_MATCHED_SCORE"
        ][self.category_num]
        self._is_filter_predict_box = cfg["THRESHOLD"]["TRAJECTORY_THRE"][
            "IS_FILTER_PREDICT_BOX"
        ][self.category_num]
        
        self.status_flag = 1  # 0:initialization / 1: confirmed / 2: obscured / 4: dead
        # we have tried to set the status_flag to 0, but it seems that it is not necessary

        self.cv_filter_pose = EKF_CV(
            dt=1 / self.frame_rate,
            n=cfg["KALMAN_FILTER_POSE"]["CV"]["N"],
            m=cfg["KALMAN_FILTER_POSE"]["CV"]["M"],
            P=np.diag(cfg["KALMAN_FILTER_POSE"]["CV"]["NOISE"][self.category_num]["P"]),
            Q=np.diag(cfg["KALMAN_FILTER_POSE"]["CV"]["NOISE"][self.category_num]["Q"]),
            R=np.diag(cfg["KALMAN_FILTER_POSE"]["CV"]["NOISE"][self.category_num]["R"]),
            init_x=cv_init_pose,
        )
        self.ca_filter_pose  = EKF_CA(
            dt=1 / self.frame_rate,
            n=cfg["KALMAN_FILTER_POSE"]["CA"]["N"],
            m=cfg["KALMAN_FILTER_POSE"]["CA"]["M"],
            P=np.diag(cfg["KALMAN_FILTER_POSE"]["CA"]["NOISE"][self.category_num]["P"]),
            Q=np.diag(cfg["KALMAN_FILTER_POSE"]["CA"]["NOISE"][self.category_num]["Q"]),
            R=np.diag(cfg["KALMAN_FILTER_POSE"]["CA"]["NOISE"][self.category_num]["R"]),
            init_x=ca_init_pose,
        )
        self.ctra_filter_pose  = EKF_CTRA(
            dt=1 / self.frame_rate,
            n=cfg["KALMAN_FILTER_POSE"]["CTRA"]["N"],
            m=cfg["KALMAN_FILTER_POSE"]["CTRA"]["M"],
            P=np.diag(cfg["KALMAN_FILTER_POSE"]["CTRA"]["NOISE"][self.category_num]["P"]),
            Q=np.diag(cfg["KALMAN_FILTER_POSE"]["CTRA"]["NOISE"][self.category_num]["Q"]),
            R=np.diag(cfg["KALMAN_FILTER_POSE"]["CTRA"]["NOISE"][self.category_num]["R"]),
            init_x=ctra_init_pose,
        )
        self.kalman_filter_yaw = KF_YAW(
            dt=1 / self.frame_rate,
            n=cfg["KALMAN_FILTER_YAW"]["CV"]["N"],
            m=cfg["KALMAN_FILTER_YAW"]["CV"]["M"],
            P=np.diag(cfg["KALMAN_FILTER_YAW"]["CV"]["NOISE"][self.category_num]["P"]),
            Q=np.diag(cfg["KALMAN_FILTER_YAW"]["CV"]["NOISE"][self.category_num]["Q"]),
            R=np.diag(cfg["KALMAN_FILTER_YAW"]["CV"]["NOISE"][self.category_num]["R"]),
            init_x=cv_init_yaw,
        )
        self.kalman_filter_size = KF_SIZE(
            dt=1 / self.frame_rate,
            n=cfg["KALMAN_FILTER_SIZE"]["CV"]["N"],
            m=cfg["KALMAN_FILTER_SIZE"]["CV"]["M"],
            P=np.diag(cfg["KALMAN_FILTER_SIZE"]["CV"]["NOISE"][self.category_num]["P"]),
            Q=np.diag(cfg["KALMAN_FILTER_SIZE"]["CV"]["NOISE"][self.category_num]["Q"]),
            R=np.diag(cfg["KALMAN_FILTER_SIZE"]["CV"]["NOISE"][self.category_num]["R"]),
            init_x=cv_init_size,
        )
        
        if cfg["KALMAN_FILTER_POSE"]["MOTION_MODE"][self.category_num] == "CV":
            self.kalman_filter_pose = self.cv_filter_pose
        elif cfg["KALMAN_FILTER_POSE"]["MOTION_MODE"][self.category_num] == "CA":
            self.kalman_filter_pose = self.ca_filter_pose 
        elif cfg["KALMAN_FILTER_POSE"]["MOTION_MODE"][self.category_num] == "CTRA":
            self.kalman_filter_pose = self.ctra_filter_pose 
        
        if cfg["IS_RV_MATCHING"]:
            xywh = init_bbox.transform_bbox_tlbr2xywh()
            init_rvbox = np.array(xywh.tolist() + [0.0, 0.0, 0.0, 0.0])
            self.kalman_filter_rvbox = EKF_RVBOX(
                dt=1 / self.frame_rate,
                n=cfg["KALMAN_FILTER_RVBOX"]["CV"]["N"],
                m=cfg["KALMAN_FILTER_RVBOX"]["CV"]["M"],
                P=np.diag(cfg["KALMAN_FILTER_RVBOX"]["CV"]["NOISE"][self.category_num]["P"]),
                Q=np.diag(cfg["KALMAN_FILTER_RVBOX"]["CV"]["NOISE"][self.category_num]["Q"]),
                R=np.diag(cfg["KALMAN_FILTER_RVBOX"]["CV"]["NOISE"][self.category_num]["R"]),
                init_x=init_rvbox,
            )


    def get_measure(self, bbox: BBox, filter_flag="pose"):
        global_xyz = bbox.global_xyz
        global_yaw = bbox.global_yaw
        global_velocity = bbox.global_velocity
        lwh = bbox.lwh
        
        if filter_flag == "pose":
            measure = np.array([global_xyz[0], global_xyz[1], global_velocity[0], global_velocity[1]])
        elif filter_flag == "yaw":
            vel_yaw = np.arctan2(global_velocity[1], global_velocity[0]+1e-5)
            vel_yaw_norm = norm_radian(vel_yaw)
            pose_yaw_norm = norm_radian(global_yaw)
            measure = np.array([pose_yaw_norm, vel_yaw_norm])
        elif filter_flag == "size":
            measure = np.array([lwh[0], lwh[1]])
        elif filter_flag == "rvbox":
            measure = np.array(bbox.transform_bbox_tlbr2xywh())
        else:
            raise ValueError(f"Unexpected filter_flag value: {filter_flag}")

        return measure

    def turn_aware_prediction(self, ca_xy):
        """Estimate online maneuver confidence and conservatively extrapolate turns.

        Detection jitter can make consecutive displacement headings look like a
        turn.  We therefore estimate curvature from two-frame baselines, require
        a consistent rotation direction, and alter the CA mean only after a
        missed observation.  During ordinary matched frames the estimate is used
        solely to adapt the predictive covariance.
        """
        motion_cfg = self.cfg.get("TURN_AWARE_MOTION", {})
        if not bool(motion_cfg.get("ENABLE", False)):
            return np.asarray(ca_xy, dtype=float), 0.0, None, None

        real_boxes = [
            bbox for bbox in self.bboxes
            if not bool(getattr(bbox, "is_fake", False))
        ]
        window = max(int(motion_cfg.get("WINDOW", 7)), 5)
        real_boxes = real_boxes[-window:]
        if len(real_boxes) < 5:
            return np.asarray(ca_xy, dtype=float), 0.0, None, None

        positions = np.asarray(
            [bbox.global_xyz_lwh_yaw_fusion[:2] for bbox in real_boxes],
            dtype=float,
        )
        frame_ids = np.asarray([bbox.frame_id for bbox in real_boxes], dtype=float)
        # A two-frame chord is considerably less sensitive to detector jitter
        # than the heading of two adjacent detections.
        frame_gaps = np.maximum(frame_ids[2:] - frame_ids[:-2], 1.0)
        displacements = (positions[2:] - positions[:-2]) / frame_gaps[:, None]
        speeds = np.linalg.norm(displacements, axis=1)
        min_speed = float(motion_cfg.get("MIN_SPEED_PER_FRAME", 0.15))
        valid = speeds >= min_speed
        if np.count_nonzero(valid) < 2:
            return np.asarray(ca_xy, dtype=float), 0.0, None, None

        headings = np.arctan2(displacements[:, 1], displacements[:, 0])
        turn_steps = np.asarray(
            [_wrap_angle(headings[i] - headings[i - 1]) for i in range(1, len(headings))],
            dtype=float,
        )
        usable = valid[1:] & valid[:-1]
        turn_steps = turn_steps[usable]
        if turn_steps.size == 0:
            return np.asarray(ca_xy, dtype=float), 0.0, None, None

        max_turn = np.deg2rad(float(motion_cfg.get("MAX_PLAUSIBLE_TURN_DEG", 12.0)))
        turn_steps = turn_steps[np.abs(turn_steps) <= max_turn]
        if turn_steps.size < 2:
            return np.asarray(ca_xy, dtype=float), 0.0, None, None

        median_turn = float(np.median(turn_steps))
        dispersion_consistency = float(
            np.exp(-np.std(turn_steps) / max(float(motion_cfg.get("TURN_STD_SCALE", 0.12)), 1e-3))
        )
        sign_consistency = float(abs(np.mean(np.sign(turn_steps))))
        turn_consistency = dispersion_consistency * sign_consistency
        turn_start = np.deg2rad(float(motion_cfg.get("TURN_START_DEG", 1.5)))
        turn_full = np.deg2rad(float(motion_cfg.get("TURN_FULL_DEG", 6.0)))
        turn_strength = np.clip(
            (abs(median_turn) - turn_start) / max(turn_full - turn_start, 1e-6),
            0.0,
            1.0,
        )
        confidence = float(np.clip(turn_strength * turn_consistency, 0.0, 1.0))
        if confidence <= 0.0:
            return np.asarray(ca_xy, dtype=float), 0.0, median_turn, headings[-1]

        # Mean correction is deliberately inactive on continuously observed
        # tracks.  It is a guarded fallback for the nonlinear portion of an
        # occlusion, rather than a competing predictor on every frame.
        min_miss = int(motion_cfg.get("MIN_MISS_FOR_MEAN", 1))
        mean_weight = 0.0
        if int(self.unmatch_length) >= min_miss:
            mean_weight = confidence * float(motion_cfg.get("MAX_MEAN_WEIGHT", 0.25))

        recent_count = min(2, len(displacements))
        last_displacement = np.mean(displacements[-recent_count:], axis=0)
        cosine, sine = np.cos(median_turn), np.sin(median_turn)
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)
        miss_horizon = max(int(self.unmatch_length) + 1, 1)
        turn_displacement = last_displacement.copy()
        turn_xy = positions[-1].copy()
        for _ in range(miss_horizon):
            turn_displacement = rotation @ turn_displacement
            turn_xy += turn_displacement

        blended = (
            (1.0 - mean_weight) * np.asarray(ca_xy, dtype=float)
            + mean_weight * turn_xy
        )
        return blended, confidence, median_turn, headings[-1]
    
    def predict(self):
        predict_state = self.kalman_filter_pose.predict()
        # Association uses the one-step predictive covariance without mutating
        # the Kalman filter; the actual predict/update remains in update().
        transition = np.asarray(
            self.kalman_filter_pose.getF(
                np.asarray(predict_state, dtype=float).reshape(-1, 1)
            ),
            dtype=float,
        )
        posterior_covariance = np.asarray(self.kalman_filter_pose.P, dtype=float)
        process_covariance = np.asarray(self.kalman_filter_pose.Q, dtype=float)
        self.pose_covariance_predict = (
            transition @ posterior_covariance @ transition.T + process_covariance
        )[:2, :2]
        predict_yaw = self.kalman_filter_yaw.predict()
        predict_size = self.kalman_filter_size.predict()
        # if self.cfg["IS_RV_MATCHING"]:
        #     predict_rvbox = self.kalman_filter_rvbox.predict()
        #     self.bboxes[-1].x1y1x2y2_predict = predict_rvbox[:4]
        
        global_xyz_lwh_yaw_fusion = self.bboxes[-1].global_xyz_lwh_yaw_fusion

        predict_xy, turn_confidence, turn_rate, motion_heading = (
            self.turn_aware_prediction(predict_state[:2])
        )
        self.turn_model_weight = float(turn_confidence)
        self.turn_rate_per_frame = turn_rate
        motion_cfg = self.cfg.get("TURN_AWARE_MOTION", {})
        if motion_heading is not None and turn_confidence > 0.0:
            tangent = np.asarray(
                [np.cos(motion_heading), np.sin(motion_heading)], dtype=float
            )
            normal = np.asarray([-tangent[1], tangent[0]], dtype=float)
            longitudinal = float(motion_cfg.get("COV_LONGITUDINAL", 0.25))
            lateral = float(motion_cfg.get("COV_LATERAL", 2.0))
            maneuver_covariance = (
                longitudinal * np.outer(tangent, tangent)
                + lateral * np.outer(normal, normal)
            )
            self.pose_covariance_predict += float(turn_confidence) * maneuver_covariance
        predict_xyz = predict_xy.tolist() + [global_xyz_lwh_yaw_fusion[2]]
        # predict_lwh = predict_size[:2].tolist() + [global_xyz_lwh_yaw_fusion[5]]
        predict_lwh = [global_xyz_lwh_yaw_fusion[3], global_xyz_lwh_yaw_fusion[4], global_xyz_lwh_yaw_fusion[5]]
        predict_box_yaw = global_xyz_lwh_yaw_fusion[6]
        if turn_rate is not None and int(self.unmatch_length) >= int(
            motion_cfg.get("MIN_MISS_FOR_MEAN", 1)
        ):
            predict_box_yaw = _wrap_angle(
                predict_box_yaw
                + float(turn_confidence)
                * float(motion_cfg.get("MAX_MEAN_WEIGHT", 0.25))
                * float(turn_rate)
            )
        self.bboxes[-1].global_xyz_lwh_yaw_predict = predict_xyz + predict_lwh + [predict_box_yaw]
        self.bboxes[-1].pose_covariance_predict = self.pose_covariance_predict.copy()

        self.bboxes[-1].global_yaw_fusion = predict_yaw[0]
        self.bboxes[-1].lwh_fusion = predict_lwh   

    def update(self, bbox: BBox, matched_score):
        bbox.track_id = self.track_id
        self.track_length += 1
        bbox.track_length = self.track_length
        self.last_updated_frame = bbox.frame_id
        self.unmatch_length = 0
        self.bboxes.append(bbox)

        if len(self.bboxes) > self._cache_bbox_len:
            self.bboxes.pop(0)

        self.matched_scores.append(matched_score)
        
        global_velocity_diff = self.cal_diff_velocity()
        self.bboxes[-1].global_velocity_diff = global_velocity_diff
        global_velocity_curve = self.cal_curve_velocity()
        self.bboxes[-1].global_velocity_curve = global_velocity_curve
        
        # ======== pose filter ==========
        pose_mesure = self.get_measure(bbox, filter_flag="pose")   
        if self.kalman_filter_pose.m == 2:
            pose_mesure = pose_mesure[:2]
        update_state = self.kalman_filter_pose.update(pose_mesure)
        self.bboxes[-1].global_velocity_fusion = update_state[2:4].tolist()
        
        # ======== yaw filter ==========
        yaw_mesure = self.get_measure(bbox, filter_flag="yaw")
        update_yaw = self.kalman_filter_yaw.update(yaw_mesure)
        self.bboxes[-1].global_yaw_fusion = update_yaw[0]
        
        # ======== size filter ==========
        size_mesure = self.get_measure(bbox, filter_flag="size")  
        update_size = self.kalman_filter_size.update(size_mesure)
        update_lwh = update_size[:2].tolist() + [self.bboxes[-1].lwh[2]]
        self.bboxes[-1].lwh_fusion = update_lwh

        # ======== rv box filter ==========
        # if self.cfg["IS_RV_MATCHING"]:
        #     rvbox_mesure = self.get_measure(bbox, filter_flag="rvbox")  
        #     update_rvbox = self.kalman_filter_rvbox.update(rvbox_mesure)
        #     self.bboxes[-1].x1y1x2y2_fusion = bbox.transform_bbox_xywh2tlbr(update_rvbox[:4])

        # self.bboxes[-1].global_xyz_lwh_yaw_fusion = update_xyz + update_lwh + [update_yaw[0]]
        self.bboxes[-1].global_xyz_lwh_yaw_fusion = np.append(
            update_state[:2], self.bboxes[-1].global_xyz_lwh_yaw[2:]
        )
        if bool(self.cfg.get("ONLINE_2D_REFINEMENT", {}).get("ENABLE", False)):
            self.refine_online_2d_bbox()

        self.bboxes[-1].matched_score = matched_score 

        if self.track_length > self._confirmed_track_length or (
            matched_score > self._confirmed_match_score
            and self.bboxes[-1].det_score > self._confirmed_det_score
        ):
            self.status_flag = 1

        return self.bboxes[-1]

    @staticmethod
    def _tlbr_to_center_size(box):
        try:
            x1, y1, x2, y2 = [float(value) for value in box]
        except (TypeError, ValueError):
            return None
        width = x2 - x1
        height = y2 - y1
        if not np.isfinite([x1, y1, x2, y2]).all() or width <= 1e-3 or height <= 1e-3:
            return None
        return np.asarray(
            [(x1 + x2) * 0.5, (y1 + y2) * 0.5, width, height],
            dtype=float,
        )

    @staticmethod
    def _center_size_to_tlbr(state):
        center_x, center_y, width, height = np.asarray(state, dtype=float)
        width = max(float(width), 1e-3)
        height = max(float(height), 1e-3)
        return [
            float(center_x - width * 0.5),
            float(center_y - height * 0.5),
            float(center_x + width * 0.5),
            float(center_y + height * 0.5),
        ]

    def refine_online_2d_bbox(self):
        """Causally refine the current image box without adding a match stage.

        The roadside camera is static, so a short history provides a useful
        image-plane constant-velocity prior.  The current detection remains the
        dominant observation; the prior is used only for small innovations and
        is discarded on abrupt scale or center changes.
        """
        cfg = self.cfg.get("ONLINE_2D_REFINEMENT", {})
        current = self.bboxes[-1]
        raw_state = self._tlbr_to_center_size(
            getattr(current, "x1y1x2y2", None)
        )
        if raw_state is None:
            return
        current.x1y1x2y2_fusion = self._center_size_to_tlbr(raw_state)
        if not bool(cfg.get("ENABLE", False)):
            return

        history = []
        for bbox in reversed(self.bboxes[:-1]):
            if bool(getattr(bbox, "is_fake", False)):
                continue
            if self._tlbr_to_center_size(
                getattr(bbox, "x1y1x2y2_fusion", None)
            ) is None:
                continue
            history.append(bbox)
            if len(history) >= 2:
                break
        history.reverse()
        min_history = max(int(cfg.get("MIN_HISTORY", 2)), 1)
        if len(history) < min_history:
            return

        previous = history[-1]
        gap = int(current.frame_id - previous.frame_id)
        if gap <= 0 or gap > int(cfg.get("MAX_GAP", 2)):
            return

        previous_state = self._tlbr_to_center_size(
            previous.x1y1x2y2_fusion
        )
        velocity = np.zeros(4, dtype=float)
        if len(history) >= 2:
            older = history[-2]
            older_state = self._tlbr_to_center_size(
                older.x1y1x2y2_fusion
            )
            history_gap = int(previous.frame_id - older.frame_id)
            if older_state is not None and history_gap > 0:
                velocity = (previous_state - older_state) / history_gap

        max_center_speed = float(cfg.get("MAX_CENTER_SPEED_RATIO", 0.45))
        max_size_speed = float(cfg.get("MAX_SIZE_SPEED_RATIO", 0.20))
        center_limit = np.maximum(previous_state[2:4], 1.0) * max_center_speed
        size_limit = np.maximum(previous_state[2:4], 1.0) * max_size_speed
        velocity[:2] = np.clip(velocity[:2], -center_limit, center_limit)
        velocity[2:4] = np.clip(velocity[2:4], -size_limit, size_limit)
        predicted = previous_state + velocity * gap
        predicted[2:4] = np.maximum(predicted[2:4], 1.0)

        scale = np.maximum(raw_state[2:4], predicted[2:4])
        center_residual = np.linalg.norm(
            (raw_state[:2] - predicted[:2]) / np.maximum(scale, 1.0)
        )
        size_residual = float(np.max(np.abs(
            np.log(np.maximum(raw_state[2:4], 1.0)
                   / np.maximum(predicted[2:4], 1.0))
        )))
        center_gate = max(float(cfg.get("CENTER_GATE", 0.35)), 1e-6)
        size_gate = max(float(cfg.get("LOG_SIZE_GATE", 0.30)), 1e-6)
        if center_residual > center_gate or size_residual > size_gate:
            return

        confidence = np.exp(
            -0.5 * (center_residual / center_gate) ** 2
            -0.5 * (size_residual / size_gate) ** 2
        )
        score = float(np.clip(getattr(current, "det_score", 1.0), 0.0, 1.0))
        low_score_gain = max(float(cfg.get("LOW_SCORE_GAIN", 0.0)), 0.0)
        confidence *= 1.0 + low_score_gain * (1.0 - score)
        max_prediction_weight = float(
            cfg.get("MAX_PREDICTION_WEIGHT", 0.35)
        )
        center_weight = float(np.clip(
            float(cfg.get(
                "CENTER_PREDICTION_WEIGHT",
                cfg.get("PREDICTION_WEIGHT", 0.20),
            )) * confidence,
            0.0,
            max_prediction_weight,
        ))
        size_weight = float(np.clip(
            float(cfg.get(
                "SIZE_PREDICTION_WEIGHT",
                cfg.get("PREDICTION_WEIGHT", 0.20),
            )) * confidence,
            0.0,
            max_prediction_weight,
        ))

        fused = raw_state.copy()
        fused[:2] = (
            (1.0 - center_weight) * raw_state[:2]
            + center_weight * predicted[:2]
        )
        fused[2:4] = (
            (1.0 - size_weight) * raw_state[2:4]
            + size_weight * predicted[2:4]
        )
        fused[2:4] = np.maximum(fused[2:4], 1.0)
        current.x1y1x2y2_fusion = self._center_size_to_tlbr(fused)

    def unmatch_update(self, frame_id):
        self.unmatch_length += 1

        predict_state = self.kalman_filter_pose.predict()
        predict_yaw = self.kalman_filter_yaw.predict()
        predict_size = self.kalman_filter_size.predict()
        # if self.cfg["IS_RV_MATCHING"]:
        #     predict_rvbox = self.kalman_filter_rvbox.predict()
        #     fake_update_rvbox = self.kalman_filter_rvbox.update(predict_rvbox[:4])
        if self.kalman_filter_pose.m == 2:
            predict_state = predict_state[:2]
        fake_update_state = self.kalman_filter_pose.update(predict_state)
        # fake_update_yaw = self.kalman_filter_yaw.update(predict_yaw[:2])
        # fake_update_size = self.kalman_filter_size.update(predict_size[:2])

        fake_bbox = copy.deepcopy(self.bboxes[-1])
        fake_bbox.det_score = 0
        fake_bbox.is_fake = True
        fake_bbox.frame_id = frame_id
        
        fake_xyz = fake_update_state[:2].tolist() + [fake_bbox.global_xyz_lwh_yaw[2]]
        fake_lwh = predict_size[:2].tolist() + [fake_bbox.global_xyz_lwh_yaw[5]]
        fake_bbox.global_xyz_lwh_yaw = fake_xyz + fake_lwh + [self.bboxes[-1].global_xyz_lwh_yaw[-1]]
        fake_bbox.global_xyz_lwh_yaw_fusion = fake_xyz + fake_lwh + [self.bboxes[-1].global_xyz_lwh_yaw[-1]]
        
        self.bboxes.append(fake_bbox)
        self.matched_scores.append(0)
        self.bboxes[-1].matched_score = 0
        self.bboxes[-1].unmatch_length = self.unmatch_length
        
        global_velocity_diff = self.cal_diff_velocity()
        self.bboxes[-1].global_velocity_diff = global_velocity_diff
        global_velocity_curve = self.cal_curve_velocity()
        self.bboxes[-1].global_velocity_curve = global_velocity_curve

        if len(self.bboxes) > self._cache_bbox_len:
            self.bboxes.pop(0)

        if self.status_flag == 0 and self.track_length > self._confirmed_track_length: 
            self.status_flag = 4

        if self.status_flag == 1 and self.unmatch_length > self._max_unmatch_len:
            self.status_flag = 2

        if self.status_flag == 2 and self.unmatch_length > self._max_predict_len:
            self.status_flag = 4

        return

    def logit(self, y):
        if y == 0:
            return -10000
        if y <= 0 or y >= 1:
            raise ValueError("Input must be in the range (0, 1).")
        return np.log(y / (1 - y))
    
    def filtering(self):
        '''
        Refer: https://github.com/hailanyi/3D-Multi-Object-Tracker/blob/master/tracker/trajectory.py
        Info: filtering the trajectory in a global or near online way
        '''
        detected_num = 0.00001
        score_sum = 0
        if_has_unmatched = 0
        unmatch_bbox_sum = 0
        start_xyz_lwh_yaw = None 
        start_frame = 0

        last_xyz_lwh_yaw_fusion = None
        for bbox in self.bboxes:
            frame_id = bbox.frame_id
            bbox.det_score = self.logit(bbox.det_score)
            if bbox.det_score > -10000:
                detected_num += 1
                score_sum += bbox.det_score  
            if self.first_updated_frame <= frame_id <= self.last_updated_frame and bbox.is_fake and self.is_output: 
                bbox.is_interpolation = True
                if if_has_unmatched == 0:
                    start_xyz_lwh_yaw = last_xyz_lwh_yaw_fusion
                    if_has_unmatched = 1
                    unmatch_bbox_sum = 1
                    start_frame = frame_id
                else:
                    unmatch_bbox_sum += 1
            elif not bbox.is_fake and if_has_unmatched == 1:
                end_frame = frame_id - 1
                end_xyz_lwh_yaw = bbox.global_xyz_lwh_yaw_fusion
                gap = (end_xyz_lwh_yaw - start_xyz_lwh_yaw) / (unmatch_bbox_sum + 1)
                last_xyz_lwh_yaw = start_xyz_lwh_yaw
                if unmatch_bbox_sum >= 2:
                    cnt = 0
                    for bbox_tmp in self.bboxes:
                        if bbox_tmp.frame_id >= start_frame and bbox_tmp.frame_id <= end_frame:
                            cnt += 1
                            last_xyz_lwh_yaw += gap
                            bbox_tmp.global_xyz_lwh_yaw_fusion[0] = last_xyz_lwh_yaw[0]
                            bbox_tmp.global_xyz_lwh_yaw_fusion[1] = last_xyz_lwh_yaw[1]
                            bbox_tmp.global_xyz_lwh_yaw_fusion[2] = last_xyz_lwh_yaw[2]

                if_has_unmatched = 0
            last_xyz_lwh_yaw_fusion = bbox.global_xyz_lwh_yaw_fusion
                
        score = score_sum / detected_num
        for bbox in self.bboxes:
            bbox.det_score = score
            
    def cal_diff_velocity(self):
        if len(self.bboxes) > 1:
            prev_bbox = self.bboxes[-2]
            cur_bbox = self.bboxes[-1]
            time_diff = (cur_bbox.frame_id - prev_bbox.frame_id) / self.frame_rate
            if time_diff > 0:
                position_diff = np.array(cur_bbox.global_xyz[:2]) - np.array(prev_bbox.global_xyz[:2])
                global_velocity_diff = (position_diff / time_diff).tolist()
            else:
                global_velocity_diff = [0.0, 0.0]
        else:
            global_velocity_diff = [0.0, 0.0]
        return global_velocity_diff
    
    def cal_curve_velocity(self):
        if len(self.bboxes) > 2:
            frames = np.asarray(
                [bb.frame_id for bb in self.bboxes[-3:]], dtype=np.float64
            )
            positions = np.asarray(
                [bb.global_xyz[:2] for bb in self.bboxes[-3:]], dtype=np.float64
            )
            centered_frames = frames - np.mean(frames)
            denominator = float(centered_frames @ centered_frames)
            if denominator > 1e-12:
                # Closed-form ordinary least-squares slope. This is the same
                # linear model previously solved by scipy.curve_fit, without
                # iterative optimizer and covariance-estimation overhead.
                slopes = centered_frames @ positions / denominator
                global_velocity_curve = slopes.tolist()
            else:
                global_velocity_curve = [0.0, 0.0]
        else:
            global_velocity_curve = [0.0, 0.0]
        
        return global_velocity_curve
