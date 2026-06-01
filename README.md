# Football Analysis System ⚽

A computer vision system that analyzes football match videos to track players, estimate team possession, measure speed and distance, and compensate for camera movement — all in real time.

---

## Demo

| Input | Output |
|-------|--------|
| Raw match video | Annotated video with player tracking, team colors, speed, and ball possession |

---

## Features

- 🎯 **Player & Ball Tracking** — Detects and tracks players, referees, and the ball across every frame using a custom-trained YOLO model
- 🏃 **Speed & Distance Estimation** — Calculates real-world speed (km/h) and distance covered per player
- 🎨 **Team Assignment** — Automatically identifies team colors using K-Means clustering and assigns each player to their team
- ⚽ **Ball Possession** — Determines which player and team controls the ball at each frame
- 📷 **Camera Movement Compensation** — Estimates and corrects for camera pan/zoom so player positions are accurate
- 🗺️ **View Transformation** — Maps player positions from camera perspective to a top-down tactical view

---

## Project Structure

```
football_analysis/
│
├── main.py                        # Entry point — runs the full pipeline
│
├── tracks/                        # Object tracking (players, ball, referees)
├── team_assigner/                 # K-Means team color classification
├── player_ball_assigner/          # Ball possession detection
├── camera_movement_estimator/     # Optical flow camera compensation
├── view_transformer/              # Perspective-to-top-down transformation
├── speed_and_distance_astimator/  # Real-world speed & distance calculation
│
├── utils/                         # Video I/O helpers
├── models/                        # YOLO model weights (best.pt)
├── stubs/                         # Cached tracking results (pickle files)
├── input_videos/                  # Source match videos
├── output_videos/                 # Annotated output videos
└── training notebook/             # Model training experiments
```

---

## How It Works

```
Input Video
    │
    ▼
Object Tracking (YOLO)
    │
    ├──► Ball Interpolation
    ├──► Camera Movement Estimation
    ├──► View Transformation
    ├──► Team Assignment (K-Means)
    ├──► Ball Possession Detection
    └──► Speed & Distance Estimation
    │
    ▼
Annotated Output Video
```

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-muhamedsliem/football-analysis.git
cd football-analysis
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your model and video**
- Place your YOLO model weights at `models/best.pt`
- Place your match video at `input_videos/video.mp4`

**4. Run**
```bash
python main.py
```

Output will be saved to `output_videos/output_video.avi`

---

## Requirements

```
ultralytics
opencv-python
numpy
supervision
scikit-learn
```

---

## Technologies Used

- **YOLOv8** — Object detection and tracking
- **OpenCV** — Video processing and optical flow
- **K-Means Clustering** — Team color classification
- **NumPy** — Numerical computations
- **Supervision** — Tracking utilities

---

## Notes

- Set `read_from_stub=True` in `main.py` to load cached tracking results and skip re-running inference (much faster for testing)
- The view transformer uses fixed field keypoints — update `view_transformer/` if your camera angle differs
