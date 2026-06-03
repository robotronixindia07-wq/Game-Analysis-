# Sports Vision — Junior Dev Ramp
### Week 1 · YOLO Foundations on Football Footage

> Goal: Reliable player and ball detection on real match clips. No tracking yet.

---

## Project Structure

```
sports_vision/
├── README.md
├── .env.example
├── requirements.txt
├── Makefile
│
├── src/
│   ├── infer.py          # Week 1 inference pipeline (Day 1–4)
│   ├── track.py          # Day 6 — ByteTrack integration
│   └── debug_calib.py    # Colour calibration debug tool
│
├── configs/
│   └── train.yaml        # YOLO training config
│
├── samples/              # Short test clips (git-tracked)
├── datasets/
│   └── dataset_summary.md
├── weights/              # Model weights — NOT committed (see below)
└── outputs/              # Generated frames and reports — NOT committed
```

---

## Setup

```bash
git clone <your-repo-url>
cd sports_vision

python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# edit .env with your paths
```

---

## Requirements

```
python >= 3.10
ultralytics >= 8.0
opencv-python >= 4.8
numpy >= 1.24
scikit-learn >= 1.3
```

Install:
```bash
pip install ultralytics opencv-python numpy scikit-learn
```

---

## Usage

### Run inference on a clip
```bash
# basic — auto-detects team colours
python src/infer.py --clips videos/clip.mp4

# hardcode colours (BGR format: team_a team_b referee)
python src/infer.py --clips videos/clip.mp4 --colors "43,51,200 55,143,170 210,198,83"

# manually confirm team colour assignments
python src/infer.py --clips videos/clip.mp4 --confirm

# run on all 3 clips
python src/infer.py --clips videos/broadcast.mp4 videos/tactical.mp4 videos/phone.mp4

# quick test — first 300 frames only
python src/infer.py --clips videos/clip.mp4 --max_frames 300

# save annotated video
python src/infer.py --clips videos/clip.mp4 --save_video
```

### Or use Make
```bash
make infer CLIP=samples/clip1.mp4
make infer CLIP=samples/clip1.mp4 COLORS="43,51,200 55,143,170 210,198,83"
```

---

## Pipeline (What infer.py does)

```
Every frame goes through 5 stages:

Stage 0 — Calibration (first 50 frames)
  Sample player torso colours → K-Means(k=3) → discover team colours

Stage 1 — Quality gate
  Laplacian blur check + pixel noise check
  FAIL → saved to outputs/<clip>/rejected_blur/

Stage 2 — YOLO detection
  YOLOv8 detects: person, sports ball

Stage 3 — Team classification
  Crop upper 1/3 of each player bbox (jersey only)
  Mask out green pitch + white line pixels
  Dominant LAB colour → nearest team colour centre
  Label: team_a / team_b / referee / person (unclassified)

Stage 4 — Ball gate
  No ball detected → saved to outputs/<clip>/rejected_no_ball/

Stage 5 — Output
  Side-by-side original + annotated → saved to outputs/<clip>/good_frames/
```

### Output folders
```
outputs/
  <clip_label>/
    good_frames/        ← ball detected, all players labelled
    rejected_blur/      ← failed quality gate
    rejected_no_ball/   ← clean frame but no ball
    calib_swatch.jpg    ← detected kit colours
    calib.json          ← colour values
pipeline_results.json
pipeline_results.csv
```

---

## CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--clips` | required | One or more video paths |
| `--model` | `yolov8n.pt` | YOLO weights file |
| `--colors` | auto | Hardcode BGR: `"B,G,R B,G,R B,G,R"` (team_a team_b referee) |
| `--confirm` | off | Pause after calibration to verify colours |
| `--save_video` | off | Write annotated `.mp4` |
| `--max_frames` | 0 (all) | Cap frames processed |
| `--calib_frames` | 50 | Frames sampled for colour detection |
| `--blur_threshold` | 80.0 | Laplacian variance threshold |

---

## Day-by-Day Progress

### Day 1 — Environment + YOLO Basics ✅
Ran pre-trained YOLOv8n on 3 clips.

| Clip | Resolution | Ball Recall | Person Recall | Note |
|---|---|---|---|---|
| Broadcast | 1080×1920 | 62.6% | 100.0% | Baseline |
| Tactical cam | 640×360 | **0.3%** ⚠️ | 98.9% | Low res kills ball |
| Phone/handheld | 1280×720 | 34.8% | 95.7% | Motion blur |

**Key finding:** Tactical cam ball recall near zero — 640×360 collapses ball to 4–8 pixels, indistinguishable from noise. Fix: 1280px input (Day 4).

---

### Day 2 — Dataset Exploration ✅
See [`datasets/dataset_summary.md`](datasets/dataset_summary.md) for full notes.

- Dataset: [your dataset name + URL]
- Total images: [N]
- Class distribution: player [N] / goalkeeper [N] / referee [N] / ball [N]
- Ball-to-person ratio: [1:X] — ball severely underrepresented
- Label noise found: 3 examples documented in dataset_summary.md

---

### Day 3 — Fine-tune YOLO v1 ✅
Fine-tuned YOLOv8m on player / goalkeeper / referee / ball.

| Metric | Pretrained YOLOv8n | Fine-tuned YOLOv8m |
|---|---|---|
| mAP@50 | [baseline] | [result] |
| mAP@50-95 | [baseline] | [result] |
| Ball recall | 62.6% | [result] |

Training config: [`configs/train.yaml`](configs/train.yaml)

---

### Day 4 — Ball Detection Problem ✅
Compared 640px vs 1280px input on tactical cam clip.

| Input size | Ball Recall | FPS |
|---|---|---|
| 640px (default) | 0.3% | ~3.4 |
| 1280px | [result] | [result] |

**Finding:** [your observation here]

---

### Day 5 — Repo + Reproducibility Gate ✅
`make infer CLIP=samples/clip1.mp4` runs end-to-end on a fresh clone. ✓

---

## Model Weights

Weights are **not committed** to this repo. Download or place them in `weights/`:

```bash
# YOLOv8n pretrained (auto-downloads on first run)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Fine-tuned weights (Day 3+)
# Download from: [your storage link / S3 / Google Drive]
# Place at: weights/yolov8m_football.pt
```

---

## Key Observations (Week 1 Summary)

**What works:**
- Person detection is strong across all 3 clip types (95–100% recall)
- Team colour classification works well in good lighting with distinct kits
- Quality gate correctly filters blurry and dark frames

**What doesn't work yet:**
- Ball detection on tactical cam (0.3% recall) — needs 1280px input
- Ball detection on phone footage (34.8%) — motion blur
- Team classification fails on occluded players and shadows
- No tracking — each frame is independent (fixed Day 6)

**What's next (Week 2):**
- Day 6: ByteTrack — persistent player IDs across frames
- Day 7: ByteTrack vs BoT-SORT comparison
- Day 8: Pitch homography — map pixel coords to real-world metres

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```env
# Model weights
MODEL_PATH=weights/yolov8n.pt

# Default clip for make infer
SAMPLE_CLIP=samples/clip1.mp4

# Team colours (BGR) — override auto-detection
TEAM_A_BGR=43,51,200
TEAM_B_BGR=55,143,170
REFEREE_BGR=210,198,83

# Thresholds
CONF_THRESHOLD=0.20
BLUR_THRESHOLD=80.0
```

---

## Known Failure Modes

| Failure | Cause | Fix |
|---|---|---|
| Ball not detected on tactical cam | Resolution too low (640×360) | Use 1280px input |
| Players labelled wrong team | Jersey in shadow shifts LAB values | Tune `LAB_DIST_THRESHOLD` |
| Players not detected at all | YOLO confidence too high | Lower `--conf` or fine-tune |
| All frames in rejected_blur | Blur threshold too strict | Lower `--blur_threshold` |

---

## References

- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com)
- [SoccerNet dataset](https://soccer-net.org)
- [Roboflow football datasets](https://roboflow.com/search?q=football)
- [ByteTrack paper](https://arxiv.org/abs/2110.06864)
- Reference repos studied: `roboflow/sports`, `abdullahtarek/football_analysis`