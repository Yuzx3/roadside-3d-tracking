# Online Roadside 3D Multi-Object Tracking

A research implementation of geometry-based primary association and local-topology-assisted recovery, built upon MCTrack. It consumes precomputed detections and requires no association-network training. This is a research source snapshot, not an official MCTrack release.

## Installation

Use Python 3.11 in a dedicated environment. Run commands from the repository root.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell, instead of the command above:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/run_compat.py --help
```

Tracking runs on CPU; detector inference is not included. The compatibility launcher handles legacy NumPy aliases. Syntax and entry-point checks passed in the development environment; this archive has not been validated through a fresh-environment installation and a new full-dataset run.

## Repository Structure

```text
config/         Expanded V2X-Seq and V2X-Real configurations
dataset/        BaseVersion detection reader
tracker/        Association and trajectory management
kalmanfilter/   Motion filters
utils/          Geometry and output helpers
evaluation/     KITTI 2D tracking evaluation
scripts/        Compatibility launcher
main.py         Entry point
```

Datasets, GT, images, detector weights, environments and experiment outputs are excluded. Obtain data separately under the relevant dataset terms.

## Data Preparation

Input must use MCTrack BaseVersion JSON, not raw KITTI detection text. The top-level object maps sequence IDs to temporally ordered frame lists. Each frame contains `frame_id`, `timestamp`, `cur_sample_token`, `transform_matrix`, and `bboxes`.

Required detection fields include `category`, `detection_score`, `lwh`, `global_xyz`, `global_orientation`, `global_yaw`, `global_velocity`, and `global_acceleration`. Supply `bbox_image` with `camera_type` and `x1y1x2y2` for meaningful image-box evaluation. See `dataset/baseversion_dataset.py` and `tracker/bbox.py` for the exact reader contract.

Use consistent coordinates and units across frames. Dimensions are ordered length–width–height; the tracking ground plane is XY. Do not invent calibration or treat unverified coordinates as sensor coordinates. This adapter preserves supplied image boxes for KITTI 2D evaluation.

Suggested local layout:

```text
data/v2xseq/val.json
data/v2xseq/gt/label_02/...
data/v2xreal/all.json
data/v2xreal/gt/label_02/...
```

Each GT root must also contain the evaluator's corresponding seqmap files. Sequence IDs and frame numbers must match the detection conversion.

## Configuration

| File | Dataset | Frame rate |
|---|---|---:|
| `config/v2xseq.yaml` | V2X-Seq | 10 Hz |
| `config/v2xreal.yaml` | V2X-Real | 12 Hz |

Configurations are expanded and do not depend on historical parameter-search files.

- Pass detection paths with `--detections` and output paths with `--save-root`.
- Set `FRAME_RATE`, or use `--frame-rate`, to match your actual sampling rate.
- The supplied configurations evaluate `car`; adding categories requires reviewing all class-indexed settings.
- `STREAM_RESULTS` is enabled. Use `--process 1` for this memory-saving mode.
- `OUTPUT_2D_CALIBRATION.ENABLE` is false. Keep output-box processing identical across comparisons.
- `DETECTIONS_SHA256` guards the historical input files. If using new data, verify its provenance and intentionally update this value or pass `--detections-sha256`. Do not bypass an unexpected input mismatch.

Compute a file hash with:

```bash
python -c "import hashlib; print(hashlib.sha256(open('data/v2xseq/val.json','rb').read()).hexdigest())"
```

## Run Tracking

Start with one sequence:

```bash
python scripts/run_compat.py --config config/v2xseq.yaml --detections data/v2xseq/val.json --sequences 0037 --process 1 --save-root outputs/smoke
```

Run complete inputs:

```bash
python scripts/run_compat.py --config config/v2xseq.yaml --detections data/v2xseq/val.json --process 1 --save-root outputs/v2xseq
python scripts/run_compat.py --config config/v2xreal.yaml --detections data/v2xreal/all.json --process 1 --save-root outputs/v2xreal
```

The program creates timestamped output directories. Tracking text files are saved under the detector/split `data` directory. Check both sequence coverage and frame counts before interpreting a run as complete.

## Evaluation

Provide a GT root containing `label_02` and the matching seqmap:

```bash
python scripts/run_compat.py --config config/v2xseq.yaml --detections data/v2xseq/val.json --process 1 --save-root outputs/v2xseq_eval --eval --eval-gt-folder data/v2xseq/gt --eval-split training
python scripts/run_compat.py --config config/v2xreal.yaml --detections data/v2xreal/all.json --process 1 --save-root outputs/v2xreal_eval --eval --eval-gt-folder data/v2xreal/gt --eval-split all
```

The split suffixes above follow the historical conversion's filenames. Adjust them to your actual seqmap; they do not describe detector training membership. Do not pass the `label_02` folder itself as the GT root.

The evaluator reports **KITTI 2D-box HOTA/CLEAR**, not 3D HOTA or AMOTA. Historical results associated with the configurations are:

| Dataset | HOTA | MOTA | IDSW |
|---|---:|---:|---:|
| V2X-Seq | 82.522 | 92.721 | 48 |
| V2X-Real | 84.580 | 90.899 | 44 |

These are prior experiment records, not new measurements of this archive. V2X-Real full-set results include development sequences. State timing boundaries explicitly; tracking-only FPS excludes detection inference.

## Troubleshooting

- **Hash mismatch:** verify the input version before updating its recorded hash.
- **Missing fields:** use the BaseVersion conversion contract, not renamed KITTI text.
- **Missing GT/seqmap:** check GT root and split suffix.
- **Unexpected 2D scores:** inspect image boxes, frame alignment, categories, and scaling.
- **Memory usage:** use streaming with a single process.

## Provenance and Licensing

`SOURCE_MANIFEST.json` records the copied source-file hashes. The export preserves existing tracking logic and engineering enhancements. Configuration inheritance was resolved and local paths were replaced.

Original copyright notices are retained. No project-level license was found in the supplied local source directory. This snapshot does not grant a new license for third-party code. Verify upstream redistribution permissions and evaluation-toolkit terms before publishing a public fork. Add author information and licensing for your own contributions without replacing upstream notices.

## Acknowledgments

- **Detection:** We thank the authors and contributors of **BEVFusion** for providing the detection framework used to generate the 3D detections for our tracking experiments.
- **Tracking:** We thank the authors and contributors of [MCTrack](https://github.com/megvii-research/MCTrack) for providing the tracking framework on which our method is built.

We also acknowledge the contributors of the evaluation toolkit and the supporting libraries. Please cite the relevant detection, tracking, dataset, and evaluation papers when using this code in research.
