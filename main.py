# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import hashlib
import json
import yaml
import copy
import argparse
import os
import time
import multiprocessing
from tqdm import tqdm
from datetime import datetime
from functools import partial
from tracker.base_tracker import Base3DTracker
from dataset.baseversion_dataset import BaseVersionTrackingDataset
from evaluation.static_evaluation.kitti.evaluation_HOTA.scripts.run_kitti import (
    eval_kitti,
)
from utils.kitti_utils import save_results_kitti
from tracker.matching import assignment_backend, require_lapjv


def _deep_merge_config(base, override):
    """Recursively merge a YAML override without mutating either input."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml_config(config_path, active_paths=None):
    """Load YAML with optional relative ``BASE_CONFIG`` inheritance.

    Ablation files contain only the parameter under test.  A base path is
    resolved relative to the child YAML, dictionaries are merged recursively,
    and lists/scalars replace their base values.  Cycles are rejected.
    """
    config_path = os.path.abspath(config_path)
    active_paths = set() if active_paths is None else set(active_paths)
    if config_path in active_paths:
        chain = " -> ".join(list(active_paths) + [config_path])
        raise ValueError(f"Cyclic BASE_CONFIG inheritance: {chain}")
    active_paths.add(config_path)

    with open(config_path, "r", encoding="utf-8") as cfg_file:
        current = yaml.safe_load(cfg_file) or {}
    if not isinstance(current, dict):
        raise TypeError(f"Top-level YAML config must be a mapping: {config_path}")

    base_value = current.pop("BASE_CONFIG", None)
    if base_value is None:
        return current
    base_items = base_value if isinstance(base_value, list) else [base_value]
    merged = {}
    for base_item in base_items:
        base_path = os.path.expanduser(os.path.expandvars(str(base_item)))
        if not os.path.isabs(base_path):
            base_path = os.path.join(os.path.dirname(config_path), base_path)
        merged = _deep_merge_config(
            merged,
            load_yaml_config(base_path, active_paths),
        )
    return _deep_merge_config(merged, current)


def run(scene_id, scenes_data, cfg, tracking_results, fps_results):
    """Track one sequence without using future frames."""
    scene_data = scenes_data[scene_id]
    dataset = BaseVersionTrackingDataset(scene_id, scene_data, cfg=cfg)
    tracker = Base3DTracker(cfg=cfg)
    all_trajs = {}

    scene_start_time = time.time()
    total_frames = len(dataset)

    for index in tqdm(range(total_frames), desc=f"Processing {scene_id}"):
        frame_info = dataset[index]
        frame_id = frame_info.frame_id
        cur_sample_token = frame_info.cur_sample_token

        all_traj = tracker.track_single_frame(frame_info)

        result_info = {
            "frame_id": frame_id,
            "cur_sample_token": cur_sample_token,
            "trajs": copy.deepcopy(all_traj),
            "transform_matrix": frame_info.transform_matrix,
        }
        all_trajs[frame_id] = result_info

    if cfg.get("TOPO_ID_RECOVERY", {}).get("AUDIT", False):
        audit_root = os.path.join(cfg["SAVE_PATH"], "topo_id_audit")
        os.makedirs(audit_root, exist_ok=True)
        with open(os.path.join(audit_root, scene_id + ".json"), "w", encoding="utf-8") as handle:
            json.dump(tracker.topo_id_audit, handle, ensure_ascii=False, indent=2)
    if cfg.get("PRIMARY_TOPO_REFINEMENT", {}).get("AUDIT", False):
        audit_root = os.path.join(cfg["SAVE_PATH"], "primary_topo_refine_audit")
        os.makedirs(audit_root, exist_ok=True)
        with open(os.path.join(audit_root, scene_id + ".json"), "w", encoding="utf-8") as handle:
            json.dump(
                tracker.primary_topo_refine_audit,
                handle,
                ensure_ascii=False,
                indent=2,
            )
    if cfg.get("PRIMARY_MATCH_VERIFY", {}).get("AUDIT", False):
        audit_root = os.path.join(cfg["SAVE_PATH"], "primary_match_audit")
        os.makedirs(audit_root, exist_ok=True)
        with open(os.path.join(audit_root, scene_id + ".json"), "w", encoding="utf-8") as handle:
            json.dump(
                tracker.primary_match_audit,
                handle,
                ensure_ascii=False,
                indent=2,
            )
    scene_end_time = time.time()
    scene_elapsed_time = scene_end_time - scene_start_time
    scene_fps = total_frames / scene_elapsed_time if scene_elapsed_time > 0 else 0.0

    print(
        f"[Scene {scene_id}] Frames: {total_frames}, "
        f"Time: {scene_elapsed_time:.4f}s, FPS: {scene_fps:.4f}"
    )

    tracking_results[scene_id] = all_trajs
    fps_results[scene_id] = {
        "num_frames": total_frames,
        "elapsed_time": scene_elapsed_time,
        "fps": scene_fps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Online roadside 3D multi-object tracking")
    parser.add_argument("--eval", "-e", action="store_true", help="evaluation")
    parser.add_argument("--process", "-p", type=int, default=1, help="multi-process!")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML path. Defaults to config/kitti.yaml.",
    )
    parser.add_argument(
        "--detections",
        type=str,
        default=None,
        help="Detection JSON path. Overrides MCTRACK_DETECTIONS_FILE and kitti.yaml.",
    )
    parser.add_argument("--detections-sha256", type=str, default=None)
    parser.add_argument("--save-root", type=str, default=None)
    parser.add_argument("--sequences", type=str, default=None)
    parser.add_argument(
        "--frame-rate",
        type=float,
        default=None,
        help="Override FRAME_RATE for a dataset with a different sampling rate.",
    )
    parser.add_argument(
        "--eval-gt-folder",
        type=str,
        default=None,
        help="External KITTI tracking GT root containing label_02 and seqmap.",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default=None,
        help="Seqmap suffix inside --eval-gt-folder, for example val.",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.path.abspath(args.config) if args.config else os.path.join(
        project_root, "config", "kitti.yaml"
    )

    cfg = load_yaml_config(cfg_path)
    if args.frame_rate is not None:
        if args.frame_rate <= 0:
            raise ValueError("--frame-rate must be positive")
        cfg["FRAME_RATE"] = float(args.frame_rate)
    if args.eval_gt_folder is not None:
        cfg["EVAL_GT_FOLDER"] = os.path.abspath(
            os.path.expanduser(os.path.expandvars(args.eval_gt_folder))
        )
    if args.eval_split is not None:
        cfg["EVAL_SPLIT"] = args.eval_split
    elif args.eval_gt_folder is not None:
        cfg["EVAL_SPLIT"] = str(cfg.get("SPLIT", "val"))
    if str(cfg.get("TRACKING_MODE", "")).upper() != "ONLINE":
        raise ValueError("This release only supports TRACKING_MODE: ONLINE")

    require_exact_lap = bool(
        cfg.get("MATCHING", {}).get("BEV", {}).get("REQUIRE_LAPJV", False)
    )
    if require_exact_lap:
        require_lapjv()
    print(f"[Association solver] {assignment_backend()}")

    output_root = (
        os.path.abspath(args.save_root)
        if args.save_root
        else os.path.abspath(os.path.join(project_root, "outputs"))
    )
    save_path = os.path.join(
        output_root,
        cfg["DATASET"],
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(save_path, exist_ok=True)
    cfg["SAVE_PATH"] = save_path

    total_start_time = time.time()

    detections_root = args.detections or os.environ.get("MCTRACK_DETECTIONS_FILE") or cfg.get("DETECTIONS_FILE") or os.path.join(
        cfg["DETECTIONS_ROOT"], cfg["DETECTOR"], cfg["SPLIT"] + ".json"
    )
    detections_root = os.path.expanduser(os.path.expandvars(detections_root))
    if not os.path.isabs(detections_root):
        detections_root = os.path.abspath(os.path.join(project_root, detections_root))
    if not os.path.isfile(detections_root):
        raise FileNotFoundError(
            f"Detection file not found: {detections_root}\n"
            "Pass the Linux path explicitly, for example:\n"
            "  python main.py -e -p 4 --detections /path/to/val.json"
        )
    print(f"[Detection input] {detections_root}")
    expected_hash = args.detections_sha256 or cfg.get("DETECTIONS_SHA256")
    if expected_hash:
        digest = hashlib.sha256()
        with open(detections_root, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_hash = digest.hexdigest().upper()
        if actual_hash != str(expected_hash).upper():
            raise RuntimeError(
                "Detection SHA256 mismatch.\n"
                f"  file:     {detections_root}\n"
                f"  expected: {str(expected_hash).upper()}\n"
                f"  actual:   {actual_hash}\n"
                "This is a different detection input, so it cannot reproduce the reported metrics. "
                "Use the correct val.json instead of changing DETECTIONS_SHA256."
            )
    with open(detections_root, "r", encoding="utf-8") as file:
        print(f"Loading data from {detections_root}...")
        data = json.load(file)
        print("Data loaded successfully.")
    if args.sequences:
        requested = [item.strip().zfill(4) for item in args.sequences.split(",") if item.strip()]
        missing = [scene_id for scene_id in requested if scene_id not in data]
        if missing:
            raise KeyError("Sequences absent from detection JSON: %s" % ",".join(missing))
        data = {scene_id: data[scene_id] for scene_id in requested}
    cfg["TRACKING_SEQS"] = [int(scene_id) for scene_id in data.keys()]
    scene_lists = list(data.keys())
    print("[Evaluation split] %d sequences" % len(scene_lists))

    stream_results = bool(cfg.get("STREAM_RESULTS", False))
    if stream_results and args.process != 1:
        raise ValueError("STREAM_RESULTS requires --process 1")
    if args.process > 1:
        manager = multiprocessing.Manager()
        tracking_results = manager.dict()
        fps_results = manager.dict()
    else:
        tracking_results, fps_results = {}, {}

    if args.process > 1:
        pool = multiprocessing.Pool(args.process)
        func = partial(
            run,
            scenes_data=data,
            cfg=cfg,
            tracking_results=tracking_results,
            fps_results=fps_results,
        )
        pool.map(func, scene_lists)
        pool.close()
        pool.join()
    else:
        for scene_id in tqdm(scene_lists, desc="Running scenes"):
            run(scene_id, data, cfg, tracking_results, fps_results)
            if stream_results:
                # The exporter writes each scene independently. Do not keep
                # all sequence snapshots or serialize them to a Manager.
                save_results_kitti(tracking_results, cfg)
                tracking_results.clear()

    tracking_results = dict(tracking_results)
    fps_results = dict(fps_results)

    if not stream_results:
        save_results_kitti(tracking_results, cfg)
    if args.eval:
        eval_kitti(cfg)

    total_end_time = time.time()
    total_elapsed_time = total_end_time - total_start_time

    total_frames_all = sum(info["num_frames"] for info in fps_results.values())
    tracking_elapsed_sum = sum(
        info["elapsed_time"] for info in fps_results.values()
    )
    tracking_only_fps = (
        total_frames_all / tracking_elapsed_sum if tracking_elapsed_sum > 0 else 0.0
    )
    avg_scene_fps = (
        sum(info["fps"] for info in fps_results.values()) / len(fps_results)
        if len(fps_results) > 0
        else 0.0
    )
    overall_fps = total_frames_all / total_elapsed_time if total_elapsed_time > 0 else 0.0

    fps_summary = {
        "total_frames": total_frames_all,
        "tracking_elapsed_sum_seconds": tracking_elapsed_sum,
        "tracking_only_fps": tracking_only_fps,
        "end_to_end_wall_seconds": total_elapsed_time,
        "parallel_end_to_end_fps": overall_fps,
        "average_scene_fps": avg_scene_fps,
        "processes": args.process,
        "per_scene": {key: fps_results[key] for key in sorted(fps_results)},
    }
    with open(os.path.join(save_path, "fps_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(fps_summary, handle, indent=2)

    print("\n========== FPS Statistics ==========")
    for scene_id in sorted(fps_results.keys()):
        print(
            f"Scene {scene_id}: "
            f"Frames={fps_results[scene_id]['num_frames']}, "
            f"Time={fps_results[scene_id]['elapsed_time']:.4f}s, "
            f"FPS={fps_results[scene_id]['fps']:.4f}"
        )

    print("------------------------------------")
    print(f"Total frames: {total_frames_all}")
    print(f"Total elapsed time: {total_elapsed_time:.4f} seconds")
    print(f"Tracking-only FPS (serial-equivalent): {tracking_only_fps:.4f}")
    print(f"Overall FPS: {overall_fps:.4f}")
    print(f"Average Scene FPS: {avg_scene_fps:.4f}")
    print("====================================")
