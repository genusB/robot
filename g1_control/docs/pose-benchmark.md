# Body pose benchmark: models and processing for camera teleoperation (2026-11-10)

Follow-up to [pose-models-research.md](pose-models-research.md). That page chose candidates; this one measures them on real video with 3D ground truth, through our own retargeter, and picks the combination to use. Every table is in [pose-benchmark-tables.md](pose-benchmark-tables.md), generated from the raw results.

## Decision

**Use NLF-L asking for its 24 body joints only, with the person detector once a second, then an edge freeze, then a One-Euro filter (minimum cutoff 0.5 Hz, beta 0.3) in place of the deployed stabiliser.** The retargeter and the 2 rad/s speed limit stay as they are.

| Step | Setting | Why |
|---|---|---|
| Model | NLF-L, direct points (not its SMPL fit) | Lowest error on every sequence, including the one no model trained on |
| Speed-up | Ask NLF for the 24 SMPL joints only (`detect_poses_batched` / `estimate_poses_batched` with the SMPL path's last 24 query weights) | Same joints within 1.2 mm; skips the 1048-point SMPL fit: 47 → 30 ms per frame |
| Person box | Detector once a second; in between, the box follows the previous frame's 2D joints (20 % margin) | 25 ms per frame in the live loop, under the 33 ms frame time; no accuracy cost |
| Camera intrinsics | NLF's default 55° field of view | A 28 % focal-length error changed nothing measurable, so the webcam needs no calibration |
| Edge freeze (new) | Hold an arm while the model puts its shoulder, elbow or wrist within 8 px of the image border | Out of the picture NLF guesses, and on unseen data badly; this stops the robot following those guesses |
| Filter | One-Euro on arm directions, 0.5 Hz / 0.3 | Same robot smoothness as the deployed stabiliser at a third of its delay |
| Drop | Deployed stabiliser, hand-size depth cue, DepthFix, temporal fit, validity gate | Each made results worse or did nothing (below) |

Result in a simulation of the live loop on this laptop (model time included), against the app as deployed today (MediaPipe full, visibility hold, stabiliser), at the same robot smoothness:

| Mean of three sequences | Today | Recommended |
|---|---:|---:|
| Robot arm direction error, mean / 95th percentile | 25.6° / 52.0° | **9.9° / 21.3°** |
| Arm direction error, mean / 95th percentile | 20.5° / 49.1° | **7.4° / 18.0°** |
| Arm pointed towards instead of away from the camera, or the reverse | 2.5 % | **0.0 %** |
| Bursts (0.1 s or more over 30° wrong) per minute | 23.6 | **3.3** |
| Delay (model and filter) | 311 ms | **100 ms** |
| Robot shake (segment acceleration, °/frame²) | 0.24 | 0.29 |
| Still-hold spread | 0.00° | 0.28° |
| Frames in which the robot follows an arm that is out of the picture | 59 % | **5 %** |

On the held-out sequence alone: robot p95 21.1° against 50.1°, and 10 % against 63 % following an arm out of the picture. The two rows that look worse are not a concern:

* *Shake 0.29* is below the ground truth's own 0.6–0.86 (real motion plus its measurement noise).
* *Spread 0.28°* is about 1 mm at the hand. The stabiliser reaches zero only by ignoring any change under 10°, which is where its large errors come from.

**If you want a more responsive arm:** One-Euro 2 Hz / 0.3 gives robot p95 18.7° at 67 ms delay, with 1.1 bursts a minute and shake 0.47, still under the ground truth's own.

**Licence.**
* NLF's weights are for non-commercial use only. So are InstantHMR's accurate weights, the runner-up.
* MediaPipe (Apache-2.0) is the only commercially usable model tested. For that case, keep MediaPipe and add the edge freeze and a filter (low-pass 0.3 s), as listed below. That gives robot p95 47° against 52° today, and halves how often it follows an arm out of the picture. It does not close the gap to NLF.

## In the console (2026-11-10)

The decision is built into camera teleoperation (simulator only):
* `tracking/nlf_body.py` runs NLF-L as above in the tracker (`wilor_service`, now `--body nlf` by default; `--body mediapipe` for the old model; it falls back to MediaPipe if NLF cannot load). Joints at the picture's edge are reported as not visible, which `teleop.py` already treats as "hold this arm".
* `teleop.py` has a new default arm filter, One-Euro 0.5 Hz / 0.3 (`OneEuroArms`). An arm out of view feeds the filter its last seen directions, as the benchmark's edge freeze does. The page's **Arm filter** can switch back to the stabiliser, and **Arm response** sets the cutoff (0.2–3 Hz).
* The teleop loop now polls the tracker at 50 Hz instead of 25, so each body result is used within 20 ms.

Checked:
* **Same arm directions as the benchmark.** The saved NLF runs went through the console's own code: tracker output, `arm_directions`, then `OneEuroArms` with hold. Over all three sequences this matches the benchmark's edge freeze and One-Euro to within 0.01° on average and 0.26° at worst. The worst case comes from the tracker rounding its output to 0.01 mm.
* **Same accuracy from the app's own NLF code** (`bench/run_app_body.py`, variant `nlf-l-app`, with the default 55° field of view instead of the calibration). Without delay, robot p95 after edge freeze and filter is 20.1 / 20.4 / 21.5° on the three sequences, against 20.2 / 19.8 / 21.3° for the benchmark's run.
* **End to end without the simulator.** The tracker played a 30 s clip of a benchmark video. The real teleop loop sent arm commands at 50 Hz within the speed limit, held an arm whose joints reached the picture's edge, and handed control back after both arms were out of view for 1.5 s.
* **Page.** Browser check: the filter choice shows its own settings, changes reach the console at once, and the browser remembers them.

**Not yet checked: speed in real use.** These checks ran while the simulator, console and the previous camera tracker were also running. Under that load the laptop throttled: the GPU stayed at 87–89 °C, with its clock down to 315–940 MHz of 3090. NLF then took 70–86 ms per frame instead of 25. Scored in the live-loop simulation with those times, robot p95 was 30.8 / 34.3 / 36.6°: worse than the benchmark's 21°, still better than MediaPipe's 52° today. NLF and WiLoR share the GPU in the tracker, so how fast the whole stack runs on this laptop still has to be measured on a cool machine, ideally in its performance power mode.

The live tracker with NLF, on the webcam later that day with the GPU throttled to 285–940 MHz, ran the body at 4–9 frames per second (130–265 ms) and slowed the hands from about 20 to 3–18 frames per second. NLF is only worth it while its frames stay fast. Live-loop robot p95, mean of the three sequences, with the app's NLF run at fixed frame times:

| NLF-L frame time | 25 ms | 50 ms | 100 ms | 150 ms | 200 ms | 250 ms |
|---|---:|---:|---:|---:|---:|---:|
| Robot p95 | 20.8° | 26.5° | 35.0° | 43.0° | 49.6° | 54.5° |

MediaPipe full (on the CPU, 24 ms) gives 46.6° with the new One-Euro filter and 52.0° with the old stabiliser. So above about 170 ms per frame, `--body mediapipe` is the better choice, and it also leaves the GPU to the hands.

Measured again in the evening on a cooled GPU (68 °C, not throttled), with NLF and WiLoR as the tracker runs them on the 30 s clip at 640 px: NLF alone 19.7 ms, WiLoR alone 56 ms. Together, NLF kept 26 frames per second (38 ms per call, about 24° robot p95 by the table above), but WiLoR fell to 7 frames per second. The GPU went from 68 to 82 °C within the 30 s test. So on this laptop NLF and WiLoR do not yet fit together for sustained use: the hands starve and the GPU heats towards throttling.

## What each question came out as

### Which model

Raw output, held-out sequence (no model trained on it):

| Model | Arm error mean / p95 | Robot error mean / p95 | Bursts/min | ms per frame (live loop) |
|---|---:|---:|---:|---:|
| NLF-L, points only, detector 1/s | 6.2° / 12.5° | 9.0° / 16.6° | 0.5 | 25 |
| NLF-L (as shipped) | 6.2° / 12.8° | 8.9° / 16.0° | 0.7 | 47 |
| NLF-S | 8.2° / 16.1° | 11.5° / 19.3° | 0.4 | 41 |
| InstantHMR, network only | 9.1° / 17.8° | 12.2° / 21.5° | 0.9 | 17–20, no detector |
| InstantHMR, fit on 2 crops | 10.0° / 17.7° | 13.0° / 20.9° | 0.4 | 12, no detector |
| MediaPipe full | 18.2° / 34.8° | 23.6° / 42.4° | 21.2 | 24 (CPU) |
| MediaPipe heavy (other two sequences) | 25.5° / 50.6° | 34.2° / 59.1° | 29.6 | 65 (CPU) |

At equal smoothness in the live loop (each model with its own best filter, chosen on the other sequences), robot error p95, mean of three sequences:
* NLF-L, points only, detector 1/s: 21.3°
* InstantHMR, network only: 24.4°
* NLF-L every frame: 24.5°
* InstantHMR with fit: 25.2°
* NLF-L as shipped: 25.4°
* NLF-S: 25.6°
* MediaPipe full: 47.3°

The ranking holds on the held-out sequence alone and at every smoothness bar tried (0.3, 0.45, 0.6, none).

* **Speed decides between the NLF variants.** NLF as shipped takes 47–51 ms, so the robot gets every second frame, late. That costs about 4° of p95 against the same model under one frame time.
* **Where NLF's time goes.** Its cost is the SMPL body fit, not the detector. Asking for the 24 joints only brings it under one frame time. Following the person's box instead of detecting every frame saves another 12 ms, with no accuracy loss: raw error 6.2° / 12.5° against 6.2° / 12.8°.
* **InstantHMR** is the closest alternative: about 3° worse at p95. It has fewer bursts than NLF before filtering and follows almost no out-of-picture arms (0.4 %). Its measured time excludes a person detector, which was not installed; with a detector once a second its result would barely change.
* **MediaPipe** is 2.5–3 times worse on every accuracy measure. Its heavy model is worse in 3D than the full one, although its 2D is better.

### Which processing

On NLF-L, mean of three sequences, without model delay:

| Processing | Robot error mean / p95 | Delay | Robot shake |
|---|---:|---:|---:|
| None | 8.8° / 16.4° | 0 | 1.28 |
| Deployed stabiliser | 14.5° / 38.1° | 289 ms | 0.21 |
| Median + low-pass 0.1 s | 11.7° / 28.2° | 167 ms | 0.26 |
| Low-pass 0.2 s | 10.6° / 22.8° | 144 ms | 0.24 |
| One-Euro 0.5 Hz / 0.3 | 10.0° / 19.9° | 89 ms | 0.27 |
| Edge freeze + One-Euro 0.5 Hz / 0.3 | 10.1° / 20.1° | 89 ms | 0.27 |

* **The deployed stabiliser** costs more accuracy than any model difference except MediaPipe's. Its 10° interval and 0.25 s smoothing delay the arm by about 0.3 s, which more than doubles the p95 error for every model.
* **One-Euro** reaches the same robot smoothness with a third of the delay, because it smooths hard only when the arm is slow.
* **Validity gate** (score, bone length, jump checks): no gain for NLF or InstantHMR, and it hurts MediaPipe.

### Arms leaving the picture (safety)

In the waist framing an arm often leaves the picture: 4–20 % of arm-frames per sequence.

* **What NLF does then.** On the held-out sequence its guesses there are much worse than in view: p95 52° against 15°. On the two training sequences they stay good, which looks memorised.
* **The model's own 2D joints tell when this happens.** They place the joint at the border for 88–100 % of those frames, and do so for only 0.1–1 % of in-view frames.
* **The edge freeze uses that signal.** Following of out-of-picture arms drops from 97 % to 5–14 % (NLF) and from 87 % to 16 % (MediaPipe). It freezes 0.1–2 % of in-view frames and costs no accuracy.
* **The live app's current rule** (hold below 0.5 MediaPipe visibility) still follows 55–64 %.

### Depth helpers

* **Hand-size depth cue** (WiLoR): no.
  * Its wrist-depth error against the shoulder is 12–18 cm, against 2–8 cm from the body models (2 cm for NLF-L).
  * During reaches it puts the hand behind the shoulder in 10–25 % of frames.
  * Fed into the arm it multiplies robot p95 error by 1.8–4.6 (NLF-L: 16° to 74°; at half weight 47°).
  * At 2.2–2.6 m the hands are small in the picture. At webcam distance it might behave differently, but nothing here suggests it.
* **DepthFix** (our MediaPipe depth correction): slightly worse for both MediaPipe and NLF.
* **Per-frame temporal fit** (VNect-style, bone lengths and smoothness):
  * MediaPipe: a little better (robot p95 45° to 42°), still far behind NLF.
  * NLF: no help (16.6° to 17.6°).
  * InstantHMR: the combination fails, probably a coordinate-convention mismatch in our fit. Not investigated, since the fit does not help the leading model.

### Smaller questions

* **Camera calibration:** not needed for any model tested.
  * NLF-L with its 55° default (true 41°, a 28 % focal-length error) scores the same as with the exact intrinsics: 6.9° / 12.5° against 6.9° / 12.7°.
  * InstantHMR with a 10 % focal error: also unchanged.
* **NLF output:** the direct points are slightly better than the SMPL fit (6.2° against 6.9° mean on the held-out sequence), and they come free with the joints-only query.
* **InstantHMR options:** no option gave a consistent gain.
  * Kinematic fit on 1 or 2 crops: mean error 1–2° worse than the network alone, p95 up to 1° worse.
  * Steady (slow) boxes and keypoint-tracked boxes: no change.
  * Its own One-Euro filter: lowers raw shake (1.93 to 1.28) but ours does the same downstream.
* **Full frame (head to feet):** same ranking. NLF-L 5.1° / 10.8°, MediaPipe 15.4° / 35.3° (raw mean / p95).

## Caveats

* **Contamination.** NLF was trained on two of the three sequences. The decision rests on the third (held out) and on choosing every filter on sequences other than the one scored. NLF's lead over InstantHMR is smaller on the held-out sequence (2.6° robot p95) than on the other two (3.4°).
* **Not a webcam.** The operator stands 2.2–2.6 m from a studio camera, and the picture is a crop of a 1080p frame: about 41° wide, sharp, evenly lit. A real webcam is closer, wider and noisier. Re-check the ranking on a recording from our own webcam before relying on the exact numbers.
* **Ground-truth noise.** The triangulated ground truth has its own shake: 0.6–0.86 °/frame² of robot segment acceleration, and 0.25–0.68° spread on still holds. Differences below about 1° mean little.
* **What was scored.** One person, facing the camera within 35°, arms only (shoulder, elbow, wrist). Hands and fingers are a separate pipeline and were not scored.
* **Speed on this laptop.**
  * Measured with nothing else running. Repeat measurements differed by up to 9 %, and the GPU throttles when hot.
  * With the console and MuJoCo running, expect slower frames. The recommended mode has about 8 ms of headroom per frame; NLF every frame (37 ms in the loop) has none.
  * Measured later with the console, MuJoCo and the previous tracker running, on a thermally throttled GPU: 70–86 ms per frame, robot p95 about 34° in the live loop (see "In the console").
* **The live-loop simulation.**
  * Camera at 30 fps. The model always takes the newest frame, and the robot gets a result at the end of the frame interval in which it is ready.
  * Measured per-frame times were used for the NLF live-mode runs, and median times for the others.
  * Thread hand-offs and the robot link are not included.
* **The edge freeze holds indefinitely.** An arm out of the picture stays where it last was until it comes back; the operator has to bring it back into view. In the console, once neither arm has been in view for 1.5 s, control is handed back to the robot.

## How it was measured

### Benchmark data

No public set matches our setup, and the sets the research page recommends need registration, which is yours to do. The one usable without registration is the [CMU Panoptic Studio](http://domedb.perception.cs.cmu.edu/) dataset: a dome with 31 synchronised HD cameras and 3D body ground truth triangulated from hundreds of views. Its licence allows research use only, with no commercial use and no redistribution. The data stays in `data/panoptic/` and is not committed.

* **Sequences.**
  * 171204_pose3 and 171026_pose3: two subjects moving arms and body freely in "range of motion" clips, 4–5 minutes each.
  * 161021_hands2: one subject making hand and arm gestures in front of the body, first 5 minutes.
* **Camera.** For each clip, the HD camera that sees the person from the front most often: 2.2–2.6 m away, at shoulder height. That is close to a webcam in front of an operator.
* **Two framings**, both 1280×720 at 30 fps with exact intrinsics:
  * *waist*: a fixed 16:9 crop from above the head to just below the hips, like our webcam framing (41° horizontal field of view). Reaching or bending can leave the frame, as in real use. All decisions use this framing.
  * *full*: the whole frame, head to feet (61–69°).
* **Frames scored.** One person, confident ground truth, the person facing the camera within 35°, and the arm's shoulder, elbow and wrist inside the view. Frames where an arm is out of view are scored separately, for whether the pipeline still moves that arm.
* **Contamination.**
  * NLF was trained on 171204_pose3 and 171026_pose3, with all 31 cameras ([its data list](https://github.com/isarandi/posepile/blob/main/src/posepile/ds/panoptic/seq_names)). Only 161021_hands2 is held out for NLF.
  * InstantHMR was not trained on Panoptic. MediaPipe's training data is not published.
* **Alignment check.** Video and ground truth are frame-aligned: NLF's 2D error against the projected ground truth is lowest at zero frame offset.

### Pipeline under test

Each model's joints go through our own code, in this order:
1. `teleop.arm_directions`: upper-arm and forearm directions in a torso frame built from the shoulders and hips.
2. The processing under test.
3. `teleop.ArmRetargeter` and the deployed 2 rad/s speed limit.

The ground truth goes through the same retargeter and limit, so the robot numbers measure where the G1's arm would point, not a benchmark abstraction.

* **Live loop.** The camera delivers a frame every 33 ms. The model, when free, takes the newest frame, and frames that arrive while it works are dropped. Its result reaches the robot at the end of the frame interval in which it is ready. So a model slower than the camera both updates less often and lags, and the delay metric includes the model's time.
* **Edge freeze.** An arm whose model-estimated 2D shoulder, elbow or wrist lies within 8 px of the image border holds its last directions. It follows again as soon as all three are back inside.
* **The deployed baseline** is the live app's rule (`teleop.arm_directions`: hold an arm below 0.5 visibility), then `teleop.Stabilizer` with interval 10° and smoothing 0.25 s.
* **Equal smoothness.**
  * Each model is compared with the filter that gives it the lowest robot p95 error while keeping robot shake at or below the deployed stabiliser's level (0.3 °/frame²).
  * The filter is chosen on the other two sequences and scored on the third.
  * The grid includes One-Euro (minimum cutoff 0.2–2 Hz, beta 0–1), low-pass (0.033–0.3 s), median plus low-pass and the stabiliser.

### Metrics

* **Direction error**: angle between estimated and true upper-arm and forearm directions (mean, 95th percentile).
* **Towards/away wrong**: share of frames where a segment points clearly towards or away from the camera (forward component above 0.5) and the estimate has the opposite sign.
* **Reach error**: forearm direction error while the forearm points towards the camera, the failure seen with MediaPipe.
* **Bursts per minute**: runs of three or more frames (0.1 s) with either segment more than 30° off.
* **Shake**: angular acceleration of the robot arm's segments in degrees per frame², and the still-hold spread (mean deviation while the true arm is still for 0.5 s).
* **Delay**: the shift that best aligns the output with the truth.
* **Robot error**: where the robot's upper arm and forearm point (forward kinematics after retargeting and the speed limit) against the same for the ground truth; the worse of the two segments.
* **Follows arm out of picture**: share of out-of-picture arm-frames in which the pipeline still moves that arm.
* **Speed**: per-frame time on this laptop (RTX 5080 Laptop GPU), one frame at a time, nothing else running. For the NLF live-mode runs, the time of every frame inside the loop.

### Reproducing

The code is in `g1_control/bench/`. Runs and results are written to `data/bench_runs/` (not committed).

1. **Data.** Download the three sequences' calibration, ground truth and videos from the dataset's own server, as the [README](../../README.md#what-to-download) describes. `panoptic.py` reads them and caches the ground truth.
2. **Model runs.**
   * In `.venv-tracker`: `run_nlf.py`, `run_nlf_track.py` (`--points --every 30` for the recommended mode), `run_mediapipe.py` and `run_wilor.py`.
   * In `.venv-bench`: `run_instanthmr.py`.
   * Each takes `SEQ CAM FRAMING`, for example `161021_hands2 00_00 waist`.
3. **Speed.** `timing.py MODEL`, with nothing else running.
4. **Scoring.** In `.venv-bench`, `python -m g1_control.bench.evaluate --jobs 10`. It scores every run with every pipeline into `results.jsonl` and skips lines already done.
5. **Tables.** `python -m g1_control.bench.tables > g1_control/docs/pose-benchmark-tables.md`. For a quick look, `python -m g1_control.bench.report [--prefix live+edge] [--test-views VIEW]`.
