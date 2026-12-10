# HoopVision

**Basketball video → player tracking → tactical court map.**

HoopVision reads a broadcast clip, finds the players and the ball, gives every
player a stable ID, splits the two teams by jersey colour, and draws a top-down
court map with trails. It runs on public COCO weights: no dataset, no API key,
no labels to annotate.

![HoopVision demo](assets/demo.gif)

*Sample clip: 17 s, 1280×720. The bottom band shows the tactical map and live
counts. Still frame: [assets/poster.jpg](assets/poster.jpg).*

## What it does

- **Detection** — RF-DETR Nano (Apache 2.0) with the public COCO weights.
  Only `person` and `sports ball` detections are kept.
- **Court filter** — a floor calibration removes spectators, the bench, and the
  scorer's table before tracking.
- **Tracking** — ByteTrack via the `trackers` package. Each player keeps an ID
  through short occlusions.
- **Teams** — torso colours in CIELAB, split with 2-means. No uniform labels.
- **Tactical map** — the calibration projects feet into court metres (FIBA
  28 × 15 m). The map shows the full court, player dots, IDs, and short trails.
- **Dashboard** — a 1280 × 1020 MP4 with the clip on top and the map plus live
  counts below. Written with FFmpeg and H.264.

## Measured result

Run on the bundled clip (509 frames, 1280×720, 30 fps) on an **NVIDIA RTX 4060
8 GB**:

| Metric | Result |
| --- | --- |
| Frames processed | 509 |
| Time | 13.7 s |
| End-to-end speed (detect + track + teams + render + encode) | **37 fps** |
| Detector | RF-DETR Nano, FP32 PyTorch |
| Output | 1280 × 1020 H.264 |

That number is processing speed on this machine, not detector latency and not
accuracy. The project has no labelled broadcast test set, so it makes no mAP
claim. The sample map is calibrated by hand for this camera.

A batch check ran the pipeline over **30 recordings of high-school games** from
the Internet Archive (Attleboro High School, CC BY-NC-ND 3.0), one 12 s segment
per recording, 300 frames each: **9,000 frames, 30 of 30 clips processed, no
errors, 86 fps mean** on 640×360, 854×480, and 640×480 footage. The source
videos are not redistributed, and they have no court calibration, so this check
exercises detection, tracking, team colours, and encoding, not the map.

## Quickstart

Requirements: Python 3.10+, FFmpeg on `PATH`, and a CUDA GPU for real-time speed.
CPU works but is slow. The first run downloads the RF-DETR weights (about 350 MB)
into `~/.cache/roboflow/models`.

```bash
git clone https://github.com/dany331x/hoopvision.git
cd hoopvision
uv venv --python 3.11
# Tested GPU build (CUDA 12.4). Skip this line for CPU, which is much slower.
uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install -e .
```

Run the bundled clip:

```bash
hoopvision data/sample_canberra.mp4 -c data/sample_calibration.json
```

The result goes to `runs/sample_canberra_hoopvision.mp4`.

Open the Gradio demo:

```bash
python -m hoopvision.app
```

The bundled clip uses its floor calibration. Uploaded clips run detection and
tracking only, because a map needs a calibration for that camera; their count is
reported as players in frame, not on court.

Useful flags:

```text
-c, --calibration   floor calibration JSON
--confidence        detector threshold (default 0.35)
--max-frames        stop after N frames, for a quick test
--no-minimap        render tracking only
-o, --output        output path
```

## How it works

```mermaid
flowchart LR
    A[Video frame] --> B[RF-DETR Nano]
    B -->|person| C[Court filter]
    B -->|sports ball| H[Ball marker]
    C --> D[ByteTrack IDs]
    C --> E[Jersey colour teams]
    D --> F[Court calibration]
    F --> G[Minimap with trails]
    D --> I[Dashboard render]
    E --> G
    G --> I
    H --> I
    I --> J[H.264 MP4]
```

1. **Detect.** RF-DETR returns boxes in one pass, without NMS. The wrapper keeps
   people and the ball, and rejects implausible ball boxes.
2. **Filter.** A foot point that falls outside the calibrated floor is dropped.
   A height check removes most people in the stands.
3. **Track.** ByteTrack links boxes into IDs. Unconfirmed tracks are hidden.
4. **Assign teams.** Torso crops feed a two-cluster k-means in CIELAB. The model
   fits after a short warm-up and then labels every frame.
5. **Map.** A homography from five floor landmarks turns feet into court metres.
   Coordinates are clamped to the court, and the map keeps a short trail per ID.
6. **Render.** The clip and the map are composed into one dashboard and streamed
   to FFmpeg.

## Calibration

A calibration is a JSON file with image points and the court coordinates they
represent, in metres:

```json
{
  "name": "my-camera",
  "image_points": [[600, 510], [890, 494], [1050, 418], [1150, 650]],
  "court_points": [[14.0, 7.5], [22.2, 7.5], [28.0, 15.0], [28.0, 0.0]],
  "floor_polygon": [[0, 408], [1280, 408], [1280, 652], [0, 652]]
}
```

- `image_points` are pixels in the video, for any frame while the camera is still.
- `court_points` are the same landmarks in court metres. `x` runs from 0 at the
  left baseline to 28 at the right baseline. `y` runs from 0 at the near
  sideline to 15 at the far sideline.
- Four points are the minimum. More points reduce the effect of a single sloppy
  click.
- `floor_polygon` is optional. It is the visible floor in pixels and rejects the
  bench, the scorer table, and the stands before tracking.

The bundled file uses the centre circle, the free-throw circle, and the two
corners of the visible baseline. It is hand-measured, so expect about one to two
metres of error away from those anchors. Any fixed camera works; a panning camera
needs one calibration per shot, which this version does not do.

## Project layout

```text
src/hoopvision/
  app.py        Gradio demo
  batch.py      run a folder of clips, one report
  cli.py        command line entry point
  config.py     pipeline settings
  court.py      calibration, homography, court filter
  detector.py   RF-DETR wrapper
  minimap.py    court drawing, dots, trails
  pipeline.py   frame loop and output
  render.py     boxes, ball, HUD, dashboard
  teams.py      jersey colour clustering
  tracker.py    ByteTrack wrapper
  video.py      FFmpeg writer
tests/          unit tests for the geometry, teams, map, and config
data/           sample clip, calibration, attribution
assets/         demo GIF and poster
```

## Checks

```bash
pytest
ruff check src tests
```

The tests cover the homography, the floor filter, team clustering, the minimap,
and config validation. They do not download model weights, so they run in about
one second.

To check a folder of games in one pass, run the batch entry point. It processes
each clip, prints one line per clip, and writes `runs/batch/report.json`:

```bash
hoopvision-batch clips/ --max-frames 300
```

Add `-c calibration.json` when every clip comes from the same fixed camera. The
batch then draws the map and dashboard as well as the tracking boxes.

## Limits

- The calibration is per camera and made by hand. A wrong point moves the whole
  map, and even a careful calibration is approximate (about one to two metres).
- Jersey colour clustering splits two kits. Referees in dark shirts often join
  the dark team, and similar kits can swap labels.
- Detection misses happen in crowds and when players overlap. The ball is small,
  so ball detections are intermittent; false positives are filtered by size and
  by distance to the nearest player.
- The map draws the full court. Dots are clamped to its rectangle, so a bad
  calibration pulls them against an edge.
- No pose, jersey OCR, possession, or shot detection yet.

## License and credits

Source code: [Apache License 2.0](LICENSE).

The sample clip is **CC BY-SA 3.0**, by LauraHale, from Wikimedia Commons. It is
trimmed and re-encoded. `assets/demo.gif` and `assets/poster.jpg` are adaptations
of that clip, so they are **CC BY-SA 3.0** as well, not Apache. See
[data/ATTRIBUTION.md](data/ATTRIBUTION.md).

- [RF-DETR](https://github.com/roboflow/rf-detr) — detector and weights (Apache 2.0).
- [ByteTrack](https://github.com/FoundationVision/ByteTrack) — tracking method.
  The runnable implementation comes from the `trackers` package.
- [OpenCV](https://opencv.org/) — geometry and drawing.
