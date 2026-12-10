# HoopVision

**Basketball video → player tracking → tactical court map → live stream → market and play checks.**

HoopVision reads a broadcast clip or a live stream, finds the players and the
ball, gives every player a stable ID, splits the two teams by jersey colour, and
draws a top-down court map with trails. It runs on public COCO weights: no
dataset, no API key, no labels to annotate.

The same project also checks Polymarket and Kalshi prices on NBA markets, and
reads NBA play-by-play to show the shot actions that a team repeats.

![HoopVision demo](assets/demo.gif)

*The GIF shows 6 s of the 1280 × 1020 dashboard, made from the 17 s sample clip
(1280 × 720). The bottom band shows the tactical map and live counts. Still
frame: [assets/poster.jpg](assets/poster.jpg).*

## What it does

- **Detection** — RF-DETR Nano (Apache 2.0) with the public COCO weights. Only
  `person` and `sports ball` detections are kept.
- **Court filter** — a floor calibration removes spectators, the bench, and the
  scorer's table before tracking.
- **Tracking** — ByteTrack via the `trackers` package. Each player keeps an ID
  through short occlusions.
- **Teams** — torso colours in CIELAB, split with 2-means. No uniform labels.
- **Tactical map** — the calibration projects feet into court metres (FIBA
  28 × 15 m). The map shows the full court, player dots, IDs, and short trails.
- **Dashboard** — a 1280 × 1020 MP4 with the clip on top and the map plus live
  counts below. Written with FFmpeg and H.264.
- **Live mode** — a threaded reader keeps only the newest frame, so the model
  never builds a delay. The result goes to a browser (MJPEG), an MP4 or stream,
  and a JSON-lines log of court positions.
- **Market check** — public Polymarket and Kalshi quotes, matched by team,
  market type, and season, then tested for baskets and cross-venue pairs.
- **Play habits** — public ESPN play-by-play shows each team's repeated shot
  actions, its opening shot, and its first shot after a timeout.

## Measured result

Run on the bundled clip (509 frames, 1280×720, 30 fps) on an **NVIDIA RTX 4060
8 GB**:

| Metric | Result |
| --- | --- |
| Frames processed | 509 |
| Time | 6.6–7.5 s |
| End-to-end speed (detect + track + teams + render + encode) | **68–81 fps** (about 75) |
| Speed with `--stride 2` | **138 source frames/s** (measured range 138–160) |
| Detector | RF-DETR Nano, FP16, `torch.compile` |
| Output | 1280 × 1020 H.264 |

That is about **2×** the first version of the pipeline (37 fps) on the same GPU, from
FP16 inference, a batch of four frames per detector pass, a decode thread, a map
drawn at its final size, one reused dashboard canvas, and `x264 ultrafast`.
The detector sets the floor: 3.7 ms per frame at batch 8. A further 100× is not
possible on this hardware; the gain comes from doing less work per frame, not
from a faster model.

That number is processing speed, not detector latency and not accuracy. The
project has no labelled broadcast test set, so it makes no mAP claim. The sample
map is calibrated by hand for this camera.

A batch check ran the pipeline over **30 recordings of high-school games** from
the Internet Archive (Attleboro High School, CC BY-NC-ND 3.0), one 12 s segment
per recording, 300 frames each: **9,000 frames, 30 of 30 clips processed, no
errors, 150 fps mean** (128–201 fps) on 640×360, 854×480, and 640×480 footage.
The earlier pipeline ran the same set at 86 fps mean. The source videos are not
redistributed, and they have no court calibration, so this check exercises
detection, tracking, team colours, and encoding, not the map.

Live mode on the sample clip reached **about 29 fps with 19 ms median latency**
(23 ms p95) while recording a 1280 × 1020 MP4 and logging court positions.

A play-habit scan on 10 December 2026 read the last 10 games of all 30 teams
(2026-27, 300 team-games) and found a named signature action for every team.
The steadiest were the pull-up jumper of Brooklyn (8.5 per game, CV 0.19)
and of Memphis, Sacramento, and Utah (score 0.80). Detroit's driving layup was
the steadiest non-jumper (6.3 per game, 0.21). Boston opened with a jumper in 8
of 10 games, and 35 of its 39 first shots after a timeout were jumpers.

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

## Live game

```bash
hoopvision-live rtsp://camera/stream -c data/sample_calibration.json --jsonl runs/live.jsonl
```

Open `http://127.0.0.1:8090/` in a browser to watch the annotated stream. Use a
camera index (`0`) for a local webcam, or a video file to try it without a camera:

```bash
hoopvision-live data/sample_canberra.mp4 -c data/sample_calibration.json \
  --realtime --seconds 20 --out runs/live.mp4 --jsonl runs/live.jsonl
```

`--jsonl` writes one row every `--every` frames with the court position of each
track in metres, for example:

```json
{"t": 4.2, "frame": 126, "players": 9, "on_court": true,
 "tracks": [{"id": 3, "x": 12.41, "y": 7.05, "team": 0}]}
```

The viewer, the recording, and the log are optional. Without a calibration, live
mode still tracks players and counts them in frame.

## Market check

```bash
hoopvision-markets --min-edge 0.01 --gap 0.02
```

The scan reads public data, so no key is needed. It finds:

- **Baskets** — buy YES on every outcome of one mutually exclusive event for
  less than $1.00 after fees. The event must list every NBA team, or every team
  in one conference when the title says so, and each team may appear once. A
  partial list cannot fake a cheap basket. This check is NBA-only, because only
  there is the full winner list known.
- **Cross-venue pairs** — buy YES on one venue and NO on the other for less than
  $1.00 after fees. Markets are matched by team, market type, and season.
- **Price gaps** — the two venues disagree about the same team. A gap is not
  free money; it shows where the books differ.

Fees are modeled from each venue's published formula: Polymarket takers pay
`shares × rate × p × (1 − p)` (0.05 for sports), and Kalshi pays
`shares × 0.07 × p × (1 − p)`, rounded up to the next cent.

A scan on 10 December 2026 read about 5,200 Polymarket markets in 63 events and 30
Kalshi markets in one event, matched 28 NBA champion pairs, and found **no
arbitrage**: the closest cross-venue pair cost $0.996 before fees, or $1.006
after fees. The best price gaps were about one cent (HOU, NYK, OKC, SAS), all
with Polymarket higher.
The tool reports the closest misses so a quiet scan is visible, not silent.

`--watch 30` rescans every 30 seconds, `--json` writes the full result, and
`--all` scans every open market instead of the NBA tag.

## Play habits

```bash
hoopvision-plays --team BOS --games 10
hoopvision-plays --all --games 8 --json runs/plays.json
```

The scan reads completed regular-season games for the current ESPN season. For
each team it counts:

- **Habits** — every shot action (pull-up jumper, driving layup, step-back
  jumper, and so on) in every game. `per game` is the mean. `CV` is the spread
  between games (standard deviation ÷ mean); lower is steadier. `score` is
  presence × (1 − CV), from 0 to 1.
- **Opening shot** — the team's first shot of each game, by family.
- **After timeout** — the first shot after the team's own timeout, when that
  team takes the first shot. It is a first-shot proxy for an after-timeout
  play, not a recording of the called set.

A named action is the **signature** when it averages at least twice per game
and appears in 80% of the games, and it is not the generic `Jump Shot`,
`Layup Shot`, or `Dunk Shot`. When no named action qualifies, the most stable
generic action is the fallback. The score ranks stability, not quality: a bad
shot can be a steady habit. `3PA%` and `rim%` are shares of shot attempts, not
shooting percentages.

`--games` needs at least 3 games (default 10). `--team` takes an abbreviation,
a name, or an ESPN id. `--all` scans the 30 teams, `--jobs` sets the parallel
teams, `--season 2027` sets the season year, and `--json` writes the full
result. The text output also lists the top habits, the opening-shot mix, and
the after-timeout mix for one team.

The data comes from the public ESPN teams, schedule, and summary endpoints. No
key is needed. The scan reads shot type text, so it cannot see picks, cuts, or
defensive coverages. A 10-game sample is small, and the after-timeout sample is
smaller.

## Flags

```text
-c, --calibration   floor calibration JSON
--confidence        detector threshold (default 0.35)
--max-frames        stop after N frames
--no-minimap        render tracking only
--stride            analyse one frame in N (default 1)
--batch             frames per detector pass (default 4; 1 for lowest latency)
--no-half           run the detector in FP32
--no-compile        skip torch.compile at start-up (about 15 s saved, slower per frame)
--preset            libx264 preset (default: ultrafast)
-o, --output        output path
```

## How it works

```mermaid
flowchart LR
    A[Video frame] --> B[RF-DETR Nano<br/>FP16, batch 4]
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
    I --> J[H.264 MP4 or live stream]
```

1. **Detect.** RF-DETR returns boxes in one pass, without NMS. The wrapper keeps
   people and the ball, and rejects implausible ball boxes. Frames are grouped
   four at a time for one forward pass, and a reader thread decodes ahead.
2. **Filter.** A foot point that falls outside the calibrated floor is dropped.
   A height check removes most people in the stands.
3. **Track.** ByteTrack links boxes into IDs. Unconfirmed tracks are hidden.
4. **Assign teams.** A small grid of torso pixels feeds a two-cluster k-means in
   CIELAB. The model fits after a short warm-up and then labels every frame.
5. **Map.** A homography from four floor landmarks turns feet into court metres.
   Coordinates are clamped to the court, and the map keeps a short trail per ID.
6. **Render.** The clip and the map are composed into one dashboard and streamed
   to FFmpeg. The map and the band are drawn once and reused each frame.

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
  analyzer.py     one frame through detect, track, teams, and render
  app.py          Gradio demo
  batch.py        run a folder of clips, one report
  cli.py          command line entry point
  config.py       pipeline settings
  court.py        calibration, homography, court filter
  detector.py     RF-DETR wrapper, FP16, batch, shared model
  live.py         live reader, MJPEG viewer, recording, JSONL
  minimap.py      court drawing, dots, trails
  net.py          public JSON client
  pipeline.py     frame loop, decode thread, output
  plays/
    cli.py        entry point
    espn.py       teams, schedule, play-by-play
    habits.py     shot parsing, scores, output
  render.py       boxes, ball, HUD, dashboard
  teams.py        jersey colour clustering
  tracker.py      ByteTrack wrapper
  video.py        FFmpeg capture and writer
  markets/
    fees.py       Polymarket and Kalshi taker fees
    kalshi.py     public market data
    polymarket.py public market data
    match.py      team, market type, and season matching
    scanner.py    baskets, cross-venue pairs, price gaps
    cli.py        hoopvision-markets entry point
tests/            unit tests for geometry, teams, map, config, batch, markets, plays
data/             sample clip, calibration, attribution
assets/           demo GIF and poster
```

## Checks

```bash
pytest
ruff check src tests
```

The tests cover the homography, the floor filter, team clustering, the minimap,
config validation, the batch runner, market parsing, fees, matching, the
arbitrage logic, and play parsing and habits. They do not download model
weights or call a live API, so they run in about one second.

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
- Live mode handles one camera and one stream. A dropped connection reconnects,
  but tracks start again from zero.
- The market scan reads top-of-book quotes only. It does not know order size,
  does not place orders, and cannot see a book move between the scan and a
  trade. It assumes both venues resolve a matched question the same way, and it
  does not model void or cancellation rules. Fees are estimates, and a real edge
  needs checks against the live schedule. It is a research tool, not financial
  advice.
- Play habits use shot type text from ESPN. They do not see picks, cuts, or
  defensive coverages. The after-timeout sample is small, and a habit score
  describes past games; it is not a prediction.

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
- [ESPN](https://www.espn.com/nba/) — public scoreboard and play-by-play data
  for the play-habit scan.
