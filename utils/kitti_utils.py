# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import numpy as np
import copy
import os

from utils.file_process import *


def get_global_yaw(yaw, pose):
    new_yaw = (np.pi - yaw) + np.pi / 2
    ang = get_registration_angle(pose)
    global_yaw = new_yaw + ang
    return global_yaw


def get_lidar_yaw(yaw, pose):
    ang = get_registration_angle(pose)
    new_yaw = yaw + ang
    lidar_yaw = -new_yaw - np.pi / 2
    return lidar_yaw


def get_registration_angle(mat):
    cos_theta = mat[0, 0]
    sin_theta = mat[1, 0]

    if cos_theta < -1:
        cos_theta = -1
    if cos_theta > 1:
        cos_theta = 1

    theta_cos = np.arccos(cos_theta)

    if sin_theta >= 0:
        return theta_cos
    else:
        return 2 * np.pi - theta_cos


def corners3d_to_img_boxes(P2, corners3d):
    """
    Project 3D box corners from camera coordinates to image coordinates.

    Args:
        P2:
            Projection matrix, shape (3, 4).
        corners3d:
            3D corners, shape (N, 8, 3).

    Returns:
        img_boxes:
            2D boxes in [x1, y1, x2, y2], shape (N, 4).
        boxes_corner:
            Projected corners, shape (N, 8, 2).
        is_invalid:
            Whether the projected box is invalid.
    """
    sample_num = corners3d.shape[0]

    corners3d_hom = np.concatenate(
        (corners3d, np.ones((sample_num, 8, 1))),
        axis=2,
    )

    img_pts = np.matmul(corners3d_hom, P2.T)

    x = img_pts[:, :, 0] / img_pts[:, :, 2]
    y = img_pts[:, :, 1] / img_pts[:, :, 2]

    x1 = np.min(x, axis=1)
    y1 = np.min(y, axis=1)
    x2 = np.max(x, axis=1)
    y2 = np.max(y, axis=1)

    img_boxes = np.concatenate(
        (
            x1.reshape(-1, 1),
            y1.reshape(-1, 1),
            x2.reshape(-1, 1),
            y2.reshape(-1, 1),
        ),
        axis=1,
    )

    boxes_corner = np.concatenate(
        (
            x.reshape(-1, 8, 1),
            y.reshape(-1, 8, 1),
        ),
        axis=2,
    )

    is_invalid = bbox_is_invalid(img_boxes)

    # Keep original KITTI clipping logic.
    img_boxes[:, 0] = np.clip(img_boxes[:, 0], 0, 1242 - 1)
    img_boxes[:, 1] = np.clip(img_boxes[:, 1], 0, 375 - 1)
    img_boxes[:, 2] = np.clip(img_boxes[:, 2], 0, 1242 - 1)
    img_boxes[:, 3] = np.clip(img_boxes[:, 3], 0, 375 - 1)

    return img_boxes, boxes_corner, is_invalid


def bb3d_2_bb2d(bb3d, P2):
    x, y, z, l, w, h, yaw = (
        bb3d[0],
        bb3d[1],
        bb3d[2],
        bb3d[3],
        bb3d[4],
        bb3d[5],
        bb3d[6],
    )

    pt1 = [l / 2, 0, w / 2, 1]
    pt2 = [l / 2, 0, -w / 2, 1]
    pt3 = [-l / 2, 0, w / 2, 1]
    pt4 = [-l / 2, 0, -w / 2, 1]
    pt5 = [l / 2, -h, w / 2, 1]
    pt6 = [l / 2, -h, -w / 2, 1]
    pt7 = [-l / 2, -h, w / 2, 1]
    pt8 = [-l / 2, -h, -w / 2, 1]

    pts = np.array([[pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8]])

    transpose = np.array(
        [
            [np.cos(np.pi - yaw), 0, -np.sin(np.pi - yaw), x],
            [0, 1, 0, y],
            [np.sin(np.pi - yaw), 0, np.cos(np.pi - yaw), z],
            [0, 0, 0, 1],
        ]
    )

    pts = np.matmul(pts, transpose.T)

    box, _, is_invalid = corners3d_to_img_boxes(P2, pts[:, :, 0:3])

    return box, is_invalid


def bbox_is_invalid(img_boxes):
    intervals = np.array([[0, 1241], [0, 374], [0, 1241], [0, 374]])

    def check_point_in_interval(point, interval):
        return interval[0] <= point <= interval[1]

    left_top = img_boxes[0, :2]
    right_bottom = img_boxes[0, 2:]

    left_top_x_in_interval = check_point_in_interval(left_top[0], intervals[0])
    left_top_y_in_interval = check_point_in_interval(left_top[1], intervals[1])

    left_top_flag = (not left_top_x_in_interval and left_top_y_in_interval) or (
        not left_top_y_in_interval and left_top_x_in_interval
    )

    right_bottom_x_in_interval = check_point_in_interval(right_bottom[0], intervals[2])
    right_bottom_y_in_interval = check_point_in_interval(right_bottom[1], intervals[3])

    right_bottom_flag = (
        not right_bottom_x_in_interval and right_bottom_y_in_interval
    ) or (
        not right_bottom_y_in_interval and right_bottom_x_in_interval
    )

    is_invalid = False

    if left_top_flag and right_bottom_flag:
        is_invalid = True
    elif (
        (not left_top_x_in_interval and not left_top_y_in_interval)
        and (right_bottom_x_in_interval and right_bottom_y_in_interval)
    ) or (
        (not right_bottom_x_in_interval and not right_bottom_y_in_interval)
        and (left_top_x_in_interval and left_top_y_in_interval)
    ):
        is_invalid = False

    in_intervals = (img_boxes >= intervals[:, 0]) & (img_boxes <= intervals[:, 1])
    is_invalid = not np.any(in_intervals)

    in_intervals_lower = img_boxes >= intervals[:, 1]
    in_intervals_upper = img_boxes <= intervals[:, 0]
    is_invalid = np.any(in_intervals_lower) or np.any(in_intervals_upper)

    return is_invalid


def transform_bbox_to_lidar(bbox, global2lidar):
    global_bbox = bbox.global_xyz_lwh_yaw_fusion

    lidar_bbox = bbox.transform_bbox_global2lidar(global_bbox, global2lidar)

    lidar_bbox[-1] = get_lidar_yaw(global_bbox[-1], global2lidar)

    # KITTI camera-format box uses bottom-center convention.
    lidar_bbox[2] -= lidar_bbox[5] / 2

    return lidar_bbox


def get_input_2d_box_from_bbox(bbox, cfg=None):
    """
    Use original 2D detection bbox when exporting KITTI-format tracking results.

    This is important for SPD infrastructure-only tracking because the
    base_version transform_matrix may contain dummy camera calibration.
    If we project 3D boxes with dummy calibration, the exported 2D boxes
    become invalid, such as [0, 0, 0, 0], and KITTI 2D TrackEval removes
    all tracker detections.

    Returns:
        kitti_bbox_2d:
            np.ndarray with shape (1, 4), or None.
        is_invalid:
            bool.
        use_input_box:
            bool.
    """

    candidate_attrs = [
        "x1y1x2y2_fusion",
        "x1y1x2y2_predict",
        "x1y1x2y2",
    ]

    for attr in candidate_attrs:
        if not hasattr(bbox, attr):
            continue

        box = getattr(bbox, attr)

        if box is None:
            continue

        try:
            box = [float(v) for v in box]
        except Exception:
            continue

        if len(box) != 4:
            continue

        x1, y1, x2, y2 = box

        if x2 > x1 and y2 > y1:
            calibration = (
                cfg.get("OUTPUT_2D_CALIBRATION", {})
                if isinstance(cfg, dict) else {}
            )
            if bool(calibration.get("ENABLE", False)):
                width = x2 - x1
                height = y2 - y1
                center_x = 0.5 * (x1 + x2)
                center_y = 0.5 * (y1 + y2)
                center_x += float(calibration.get("SHIFT_X_RATIO", 0.0)) * width
                center_y += float(calibration.get("SHIFT_Y_RATIO", 0.0)) * height
                width *= float(calibration.get("SCALE_X", 1.0))
                height *= float(calibration.get("SCALE_Y", 1.0))
                x1 = center_x - 0.5 * width
                y1 = center_y - 0.5 * height
                x2 = center_x + 0.5 * width
                y2 = center_y + 0.5 * height
            kitti_bbox_2d = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            return kitti_bbox_2d, False, True

    return None, True, False


def transform_bbox_to_kitti(bbox, transform_matrix, cfg=None):
    global2lidar = np.array(transform_matrix["global2lidar"])

    lidar2camera = np.array(
        transform_matrix["cameras_transform_matrix"]["CAM_FRONT"]["lidar2camera"]
    )

    camera2image = np.array(
        transform_matrix["cameras_transform_matrix"]["CAM_FRONT"]["camera2image"]
    )

    # Keep original 3D conversion logic for output columns:
    # h, w, l, x, y, z, rotation_y.
    lidar_bbox = transform_bbox_to_lidar(bbox, global2lidar)
    camera_bbox = bbox.transform_bbox_lidar2camera(lidar_bbox, lidar2camera)
    kitti_bbox_3d = copy.deepcopy(camera_bbox)

    # ------------------------------------------------------------------
    # SPD infrastructure modification:
    # Prefer original input 2D bbox.
    #
    # The old implementation always used:
    #     bb3d_2_bb2d(kitti_bbox_3d, camera2image)
    #
    # This fails when camera2image/lidar2camera are dummy matrices.
    # ------------------------------------------------------------------
    kitti_bbox_2d, is_invalid, use_input_box = get_input_2d_box_from_bbox(
        bbox, cfg
    )

    if not use_input_box:
        kitti_bbox_2d, is_invalid = bb3d_2_bb2d(kitti_bbox_3d, camera2image)

    return kitti_bbox_2d, kitti_bbox_3d, is_invalid


def save_scene_results(scene_id, scene_result, cfg):
    save_path = os.path.join(
        cfg["SAVE_PATH"],
        cfg["DETECTOR"],
        cfg["SPLIT"],
        "data",
    )

    os.makedirs(save_path, exist_ok=True)

    save_name = os.path.join(save_path, scene_id + ".txt")

    save_image_dir = os.path.join(
        cfg["SAVE_PATH"],
        cfg["DETECTOR"],
        cfg["SPLIT"],
        "image",
        scene_id,
    )

    os.makedirs(save_image_dir, exist_ok=True)

    # Use "w" instead of "a" to avoid appending old results when rerunning.
    with open(save_name, "w") as file:
        for frame_id, frame_data in scene_result.items():
            trajs = frame_data["trajs"]
            transform_matrix = frame_data["transform_matrix"]

            if trajs:
                for track_id, bbox in trajs.items():
                    kitti_bbox_2d, kitti_bbox_3d, _ = transform_bbox_to_kitti(
                        bbox,
                        transform_matrix,
                        cfg,
                    )

                    category = bbox.category.capitalize()

                    # KITTI tracking output format:
                    # frame track_id type truncated occluded alpha
                    # bbox_left bbox_top bbox_right bbox_bottom
                    # h w l x y z rotation_y score
                    str_to_write = (
                        f"{frame_id} {track_id} {category} -1 -1 -10 "
                        f"{kitti_bbox_2d[0][0]:.4f} "
                        f"{kitti_bbox_2d[0][1]:.4f} "
                        f"{kitti_bbox_2d[0][2]:.4f} "
                        f"{kitti_bbox_2d[0][3]:.4f} "
                        f"{kitti_bbox_3d[5]:.4f} "
                        f"{kitti_bbox_3d[4]:.4f} "
                        f"{kitti_bbox_3d[3]:.4f} "
                        f"{kitti_bbox_3d[0]:.4f} "
                        f"{kitti_bbox_3d[1]:.4f} "
                        f"{kitti_bbox_3d[2]:.4f} "
                        f"{kitti_bbox_3d[6]:.4f} "
                        f"{bbox.det_score:.4f}\n"
                    )

                    file.write(str_to_write)


def save_results_kitti(tracking_results, cfg):
    for scene_id in sorted(tracking_results.keys()):
        save_scene_results(scene_id, tracking_results[scene_id], cfg)
