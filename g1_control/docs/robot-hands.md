# Robot + hands: the G1 with two RH56DFTP hands in one simulation

The console's **Robot + hands** page runs one MuJoCo simulation with:
* the G1 29-DoF robot;
* two Inspire RH56DFTP hands on its wrists;
* a table and objects.

The robot takes the same commands as in the Control room, through the same DDS interface. Each hand has its own simulated Modbus TCP interface, as each real hand has its own address on the robot.

This is a simulation. The robot's motion service, balance and walking are this project's stand-ins, not Unitree's firmware (see the [console guide](console-guide.md)).

## Start

Stop the plain G1 simulator first, and the stand-alone hand simulator unless it runs on another port (`python -m g1_control.sim.inspire_hand --port 6002`; the Dexterous hand page fills in that port). Then:

```powershell
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1 --hands
.\.venv\Scripts\python.exe -m g1_control.server
```

Open the **Robot + hands** page.

| Part | Where |
|---|---|
| G1 | DDS domain 1 on 127.0.0.1, as before; the Control room works too |
| Right hand | Modbus TCP 127.0.0.1:6000; the Dexterous hand page's simulator target reaches it, including camera control |
| Left hand | Modbus TCP 127.0.0.1:6001 |
| View | 127.0.0.1:8766, shown in the page and the Control room |

On the real G1 both hands use port 6000, at 192.168.123.210 (left) and .211 (right). `--hand-ports` changes the simulator's ports.

## The page

* **Live view.** Camera presets: Robot, Hands (a close-up), Front and Table. Drag to orbit, scroll to zoom, double-click to reset. **Reset all** puts the robot back in the band in Zero Torque Mode, opens both hands and clears the objects.
* **01 Robot.**
  * **Connect & arm** connects to the simulator and arms this console.
  * Then follow the manual's start-up steps, the same as in the Control room: Damping Mode, Lock Stand, feet on the ground, Main Operation Control, release the band.
  * Hold an arrow to walk; Space with W A S D or Q E also works. Gestures are on the same card.
  * Esc stops and disarms. Leaving the page disarms, as switching pages always does.
* **02 Hands.** Each hand has:
  * **Connect** and **Enable**;
  * six presets (Open, Relaxed, Wrap grip, Fist, Precision pinch, Point);
  * bars showing the actual position, the target marker and the force.

  Hand control is released when you leave the page or the window loses focus. **Stop hands** makes both hands hold where they are.
* **03 Objects.**
  * **Reset scene** removes everything, then puts the 0.74 m table (60 × 80 cm) 0.4 m in front of the robot with a tray, a cup and a grab handle on it. The robot itself is not touched (that is **Reset all**).
  * **Remove all** takes away the table and every object.
  * **Add to the table:** Table, Tray, Cup, Handle, Cube, Can, Ball, Box.
    * Each object has its own place on the table; the table comes too if it is not there yet.
    * Adding something already in the scene puts it back in its place, for example a cup that was knocked over.
    * Adding the table again moves it in front of the robot, with everything standing on it.
    * An object whose place is on the tray's floor or the box's top goes onto it.
    * The tray and the box push what stands in their way straight back, with whatever is on it. What no longer fits on the table is put away, and the message under the list says what moved.
  * **On the floor:** the ball or the box 0.8 m ahead, to push by walking.
  * **Give & grip** holds a can or a bar against a palm. If that hand is enabled, it closes with the Wrap grip.

  The list below the buttons shows where each object is and which hand it touches; each line has a **Remove** button, the table's too.

  The objects:

  | Object | Size | Mass | Made for |
  |---|---|---|---|
  | Tray | 24 × 34 cm, 2.2 cm rim, a handle at each end | 0.4 kg | lifting with both hands; carrying things on it |
  | Cup | 8 cm wide, 10 cm tall, hollow, with a handle | 0.15 kg | grasping around or by the handle (it faces the robot); the cube fits inside |
  | Grab handle | a 2.4 cm bar, 14 cm long, on two posts | 0.25 kg | wrapping the fingers around: the bar is 3.8 cm above the table, room for the fingers |
  | Cube | 5 cm | 0.1 kg | picking up: at the near edge in front of the robot, for either hand. If the tray or the box stands there, the cube goes on it; a tray set down over it lifts it on |
  | Can, ball | 6 × 9 cm; 7 cm | 0.2; 0.06 kg | at the back of the table (on the box if it stands there) |
  | Bar | 3.2 × 12 cm | 0.1 kg | handing to the robot |
  | Box | 30 cm cube | 2 kg | on the table: at the near edge in front of the robot (its front 2 cm from the edge), for both hands. In the scene the tray, with what is on it, moves behind it, and the can and ball are put away. On the floor: pushing by walking. (Called the crate in the code.) |

  **Reach.** At table height the palm gets about 0.42 m ahead of the pelvis, with the arm straight.
  * The tray, cup, handle and cube stand 7–14 cm from the table's near edge, and the box's front is 2 cm from it.
  * The edge is 0.4 m from the pelvis (2026-12-01, when you asked for the table a bit further away; it was 0.3 m). So the robot first steps about 0.1–0.15 m closer to reach them. Its feet fit under the table.
  * At 0.3 m, the objects' handles were 0.4–0.45 m ahead of the pelvis.

  The cube's place (2026-12-01; before, it stood at the back, then 0.66 m ahead and out of reach) was checked on the standing robot model, with the scene set and the table's edge 0.3 m away (now: after one 0.1 m step closer). Arm joints were solved within their limits, collisions ignored:
  * Each hand can put its palm right over the cube, facing down, with the open hand clear of the table.
  * Shoulder and elbow alone, with the wrists straight, bring either palm to the cube and 5 cm above it.
  * At the old place, the palm stayed 20–30 cm short.
  * Not tried yet by grasping it under camera control.
* **04 Camera teleoperation** (under the live view): your arms drive the robot's arms and your hands its hands. See below.

## Camera teleoperation

Start the tracker in a third terminal. It needs the GPU (WiLoR for the hands, NLF-L for the body) and your webcam.

```powershell
.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service                   # camera 0
.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service --camera 1        # another camera
.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service --body mediapipe  # MediaPipe body (CPU)
```

The body model is NLF-L, the combination the [pose benchmark](pose-benchmark.md) chose (since 2026-11-10). Its weights are for non-commercial research only. `--body mediapipe` uses MediaPipe Pose instead (Apache-2.0, on the CPU), and the tracker switches to it by itself if NLF cannot load. The card's top line shows which model runs, its frame rate and its delay.

If the camera stops delivering real frames, the tracker stops using them, says so on the preview and the card, and reopens the camera by itself. This happens, for example, after the PC sleeps: OpenCV then keeps handing back a stale picture about once a second. The rule is under 2 frames per second for 2.5 s; a frame that arrives more than 0.5 s after the previous one is never used.

Then, on the page:
1. Stand or sit back so the camera sees you from head to hips, or at least your elbows and hands with room around them. The card shows what it sees: **BODY**, **LEFT HAND**, **RIGHT HAND**. At a desk close to the webcam (2026-12-01), your elbows sat at the picture's bottom edge (y 449–472 of 480). There the body model only guesses your forearms, and an arm whose elbow or wrist is at the edge holds still.
2. Arm the robot and bring it to Main Operation Control (01). Enable the hands you want to drive (02).
3. Optional: hold both hands open and press **Calibrate open hands**, then make fists and press **Calibrate fists** (this sets the four fingers; the thumbs keep their range).
4. Choose what to drive: **Arms**, **Torso** (your twist turns the robot's waist), **Wrists** (the way your hands are turned turns the robot's wrists), **Left hand**, **Right hand**, and **Walk** (see below). **Mirror** (on by default since 2026-12-01) makes the robot move like your mirror image, as if you faced each other: its left arm and hand follow your right ones, and it sidesteps and turns the way you see yourself move in the preview. Untick it to have the robot copy your sides instead.
   **Fingertip assist** (on by default) makes an OK sign or pinch bring the robot's thumb and index tips together, and a fist fold its thumb across the fingers. Show the palm or side of your hand for an OK sign. See [Fingertip assist](hand.md#fingertip-assist).
5. Press **Start control**. A 3, 2, 1 countdown appears over the live view and the camera preview, so you have time to get into position. Nothing is sent until it ends.

While control is on:
* The robot keeps balancing, and you can walk it with the pad.
* **Ending control** works three ways: show peace signs ✌✌ with both hands for a second, press **End control**, or press <kbd>Esc</kbd>. While you hold the peace signs, the robot freezes, so it does not copy them; drop them within the second and control carries on.
* Leaving the page, the window losing focus, or the camera losing your body for 1.5 s also ends control.
* When control ends, the robot's own controller takes the arms back over 1 s, and the hands hold their last position.
* An arm whose shoulder, elbow or wrist the camera cannot see clearly holds its last position: visibility under 0.3, or its elbow or wrist at the picture's edge (within 1 %). NLF guesses where an arm outside the picture is, and on unseen video it guessed badly. The card then says the arm is out of view. (The visibility rule was 0.5 until 2026-12-01: at a desk, MediaPipe rated a wrist in front of the body around 0.5, which held that arm still for over half the time.)
* A hand the hand tracker does not see holds its wrist. The status line lists the wrists being followed.

### Arm accuracy (2026-12-01)

After you reported that the robot did not bend its elbows as you did, that other arm movements came out wrong, and that the hands did not turn, these were measured and changed:

| What | Before | Now |
|---|---|---|
| Frame your arms are read in | Your torso: shoulders and hips. At a desk your hips are out of the picture, so MediaPipe guesses them. On your webcam that tilted the frame 16–40°, changing every frame, so arms looked raised or lowered. | Upright: the camera's up, and your shoulders' line for turning. The robot's torso stays upright (only its waist turns), so leaning towards the desk no longer moves its arms. Assumes a roughly level camera. |
| Which arms follow | Shoulder, elbow and wrist visibility at least 0.5. Your right arm (the robot's left, mirrored) was held in 77 of 127 results. | At least 0.3, with the elbow and wrist inside the picture. 125 of 125 in a later sample. |
| The robot's arm segments | Lines between link origins. The upper one was 14° off the real arm, because the shoulder pitch link sits 4.7 cm inside the arm's line. A straight arm could not be matched, and every elbow bend was off by up to about 14°. | The joint axes: shoulder yaw for the upper arm, wrist roll for the forearm. Your elbow's bend is now the robot's exactly: elbow joint π/2 is straight, 0 is 90°. The elbow stops at straight (the G1's can bend 30° backwards). |
| Depth (MediaPipe) | MediaPipe's own 3D | Rebuilt from the picture and averaged with MediaPipe's (below); the card's **Rebuild arm depth from the picture (MediaPipe)**, on by default |
| Wrists | Straight | Turned like your hands (**Wrists**, on by default) |

**Elbow bend and arm direction on real video with ground truth.** Three CMU Panoptic clips, at 640×480 and 15 frames per second, through MediaPipe as the tracker runs it, in two framings. Arms with the elbow and wrist inside the picture; degrees, typical / worst 10 %:

| Framing | Estimate | Elbow bend error | Arm direction error | Forearm jitter, still arm |
|---|---|---|---|---|
| Head to hips | MediaPipe's 3D (before) | 16 / 36 | 14 / 29 | 1.2 / 4.5 |
| Head to hips | rebuilt and averaged (now) | **10 / 28** | **11 / 26** | **0.9 / 3.3** |
| Head and shoulders (a desk) | MediaPipe's 3D (before) | 25 / 44 | 20 / 40 | 1.9 / 7.4 |
| Head and shoulders (a desk) | rebuilt and averaged (now) | **15 / 36** | **17 / 36** | **1.4 / 5.1** |

How the depth is rebuilt (`teleop.ArmDepth`):
* Each upper arm and forearm is taken from the picture, scaled to metres. The scale comes from fitting your face and shoulders' 3D shape to the picture, as walking does.
* Its depth comes from its length, |dz| = √(L² − d²), with MediaPipe's sign. L is the longer of MediaPipe's own 3D length and the 95th percentile of the segment's recent picture length. The picture length is longest when the segment lies flat to the camera.
* The segment's direction is the average of that and MediaPipe's own.

Other variants did worse:
* The rebuilt direction alone gave the same typical errors but a worse worst 10 % (wrong signs).
* Holding the sign until MediaPipe is sure, and assuming forearms point towards the camera, changed little.
* The old experiment (the 90th percentile of MediaPipe's own picture-plane length, `DepthFix`) was no better than nothing.

**The rest of the accuracy is the body model.** NLF-L is better still: robot error 21° against 47° at the 95th percentile in the pose benchmark. But on this laptop the GPU was at 86 °C and throttled (1.1 of 3.1 GHz) with WiLoR alone, and the benchmark found that NLF and WiLoR do not fit together here. So MediaPipe stays the body model at the desk.

**Wrists.** WiLoR's 3D hand keypoints give how each hand is turned: from the wrist to the middle knuckle, and along the knuckle line (`tracking/retarget.hand_axes`, in the tracker's status as `axes`). They are read in the same upright frame, mirrored with the arms, and One-Euro filtered like them. The robot's wrist roll, pitch and yaw are then solved so that its Inspire hand lines up: on the hand model, the fingers run along the wrist yaw link's x and the knuckle line along −z.

Checked:
* Solving returns known wrist poses exactly on random arm poses.
* A palm turned down is a wrist roll of 90°.
* Test stack, page to simulator, with the fake tracker playing known wrist angles: the simulated wrists followed within 3° typically and 5° at worst, lag included, with Mirror off and on. The browser walking check passed with the new arm code.
* Your desk, live numbers only (2026-12-01):
  * both arms followed in 125 of 125 results;
  * MediaPipe read both elbows at about 88° of bend, the rebuild 100–108°, and the robot's elbows matched the rebuilt bend;
  * both hands' axes came through.

Not yet tried: a real person driving the robot with these changes.

### Walking with your body, and the torso

Since 2026-12-01 this works from your **head and shoulders**, sitting at a desk or standing; your hips and knees are used when the camera sees them. (Until then it needed the camera to see you down to your knees. At a desk, the webcam saw only head and shoulders, with hips and knees at visibility 0, so nothing moved.)

**Torso** (on by default, goes with **Arms**): the robot's waist turns as your shoulders turn, measured from your spot, up to 0.6 rad (34°) either way. While your body is walking the robot, the waist turns at most 0.25 rad (14°), and the status line then says `limited while walking` (why: see below). Your arms are read in your torso's frame, so they stay right when you twist. The waist does not lean: leaning is for walking.

**Walk** (needs Main Operation Control): where you are in the last second of the countdown is your **spot**; keep still then. Everything is measured against it.

| You | The robot |
|---|---|
| Lean or move towards the camera and stay there | Walks forward once you are 12% closer than your spot for 0.4 s: 0.1 m/s, rising to 0.3 m/s at 25% closer. Sitting about 0.6 m from the camera, 12% is about 7 cm of lean; standing 2.5 m away, a 30 cm step. |
| Lean back or move away | Walks backward, 0.08–0.15 m/s, the same way. |
| Back on your spot | Stops (within 7%). |
| Lean or move to your left or right | Sidesteps that way, from 6% of the picture's width (0.08 m/s) to 14% (0.15 m/s). |
| Turn your shoulders left or right | Turns that way: from 20°, at full speed (0.4 rad/s) from 40°. With Torso on, the waist turns at once. |
| March on the spot, if the camera sees your knees | Walks forward too: 0.27 m/s at 1.8 steps/s. |

With **Mirror** on, sideways moves, turns and the twist are reflected, like the arms. The status line under the buttons says what it sees, for example `waist 14° (limited while walking) · walk: 20% closer → forward 0.23 m/s`.

Safety, as for the drive pad:
* Speeds stay within the console's limits (0.3 m/s, 0.4 rad/s). Pressing the drive pad overrides your body while you press it.
* Simulator only.
* The robot stands still when:
  * your shoulders are not clear;
  * the camera loses your body;
  * you hold the end gesture.

  When control ends, it stops.
* If the browser stops renewing control, the robot is stopped and disarmed as always; camera walking does not keep it alive.

How it works (`leg_steering.py`):
* **Distance from the camera.** The tracker gives each body point twice: in 3D (MediaPipe's world landmarks, in metres, aligned with the camera) and in the picture (pixels).
  * Your face and shoulders (and hips, when seen) are fitted from 3D to the picture with a single scale. Metres per pixel grows in proportion to your distance.
  * Turning does not change it: the 3D points and the picture shrink together.
  * Divided by its value at your spot, it is your distance as a share of the spot's.
* **Sideways.** Your shoulders' centre in the picture, as a share of its width, corrected for your distance.
* **Turn and twist.** From the depth difference between your left and right shoulder (and hips, when seen). The waist gets a One-Euro filtered twist; turning uses a median of the last few results.
* **Marching.** The difference between your two knees' heights below their hips, in torso lengths. A knee counts as lifted at 0.15 and as back down under 0.07; holding one knee up is one step, not walking.

**Measured on real video with ground truth (2026-12-01).** Three Panoptic benchmark clips (people 2.2–2.6 m away; two moving their whole body freely, one mostly their arms and hands), at 640×480 and 15 frames/s through MediaPipe as the tracker runs it. Each clip was used in two framings: head to hips, and head and shoulders only (like a desk webcam). The real steering code was calibrated on 1 s and then run for 3 s, in windows every 1.5 s through each clip, and its commands were compared with the true movement from the spot:

| Move | Command when the truth barely moved | Never the wrong way? |
|---|---|---|
| Walk forward / back | 0.6–1.6% of results (head to hips); 2.8–3.6% (head and shoulders) | yes (0 wrong) |
| Sidestep | 0.7–1.6% | 0–0.9% wrong |
| Turn | 0.3–2.7% (head to hips); 1.1–4.6% (head and shoulders) | 0–1.4% wrong |

* The waist's twist was within 3–6° of the true twist (median), 12–18° at the 90th percentile.
* **Other ways of measuring the distance:**
  * The picture alone (how big the shoulders or head look) did not follow the true distance at all: correlation about 0. Arm raises, bends and turns change it more than distance does.
  * Single body parts, compared one by one, were 2–4 times noisier than the fit.
* **Why the thresholds:**
  * With a 7% threshold and no hold, 10–22% of still results walked.
  * 12% with the 0.4 s hold gives the rates above.
  * Short or small moves are missed on purpose: about 30–60% of the frames where the truth moved more than 15%. These clips are full of brief bends.
* **Your desk (live tracker):** sitting still for 20 s, the distance varied within −7% to +4% (5th–95th percentile) and sideways within 1% of the width. Nothing was commanded.

Twisting the waist does not move a standing robot (under 5 mm). But Unitree's walking policy in this simulator was trained without waist motion. With the waist at 30°, a 4 s turn on the spot drifted 0.2–0.4 m, against 0.06–0.19 m without the torso. With the waist limited to 14° while walking it drifted 0.02–0.15 m.

Not yet tried by a real person in front of the webcam.

### Stability: the arm filter

The camera's pose estimate jitters, and without filtering the robot shook. **Arm filter** on the card chooses how the arms are smoothed. The settings apply at once, even while you drive, and this browser remembers them.
* **One-Euro (recommended, the default).** A One-Euro filter on each arm's directions: steady while you are still, quicker while you move. **Arm response** (default 0.5 Hz) sets how quickly the robot's arms follow yours: lower is steadier, higher is quicker with more shake. In the pose benchmark, NLF-L with this filter at 0.5 Hz gave the most accurate robot arm at a smoothness like real arm motion: 95th-percentile error 21° against 52° for the earlier MediaPipe pipeline, and 100 ms delay against 311 ms. 2 Hz cuts the delay to 67 ms with a little more shake.
* **Interval and median (previous).** The filter used before the benchmark, described below. It holds the robot very still, but it lags 0.3 s or more, which more than doubled the arm error in the benchmark.
* **Hand interval** (default 4%): a finger must move this much (of its range) before the robot's finger moves.

#### The previous filter: interval and smoothing

Measured on a still, rendered person with webcam-like noise, MediaPipe's arm directions are typically 4–9° off, but one frame in ten is 26–33° off and some flip by up to 80°. This filter's two sliders:
* **Arm interval** (default 10°): how far your upper arm or forearm must turn before the robot's arm moves. Smaller changes count as camera noise, and the robot holds its pose. Once you move more, it follows smoothly; after you have been still for 0.3 s (within half the interval), it holds again.
* **Smoothing** (default 0.25 s): a median over the last 7 samples drops single bad frames, then a low-pass filter with this time constant smooths the rest. Lower is quicker but shakier. 0 turns both off.

Measured with the real tracker, the console and the simulator, on a still image with camera noise. The figure is how much the robot's shoulders and elbows moved per 0.1 s although the person did not move:

| Setting | Movement | Spread |
|---|---|---|
| Off (interval 0°, smoothing 0 s) | 0.073–0.076 rad | 0.09 rad |
| 8°, 0.2 s | 0.009 rad | 0.03 rad |
| Default: 10°, 0.25 s | 0.003–0.011 rad | 0.02–0.04 rad |
| 12°, 0.3 s | 0.001 rad | 0.007 rad |

Moving arms are still followed. On the rendered moving sequence, shoulder roll followed the truth better than without filtering: correlation 0.95 and 0.98, against 0.90 and 0.83. The cost is about 0.4–0.5 s of lag. If the robot feels slow, lower Smoothing; if it shakes, raise the interval.

### Depth: what was tried (2026-11-08)

Depth is MediaPipe's weak axis. To compare approaches, its raw 3D points were recorded on rendered arm motion with known angles: 304 samples, through the real tracker. Each approach was then run offline through the same stabiliser and retargeting.

| Approach | Typical / worst-10% direction error | Mean joint error | Jitter |
|---|---|---|---|
| Plain smoothing (kept) | 22° / 68° | 0.200 rad | 0.025 rad per sample |
| Smoothing that adapts to speed | 22° / 86° | 0.210 rad | 0.031 |
| Depth rebuilt from bone lengths (Leuthold et al. 2025) | 21° / 53° | 0.228 rad | 0.064 |
| Depth filtered harder than sideways motion | 22° / 91–105° | 0.23–0.26 rad | 0.034–0.037 |

Notes:
* **Speed-adaptive smoothing** (like a One-Euro filter) was worse: MediaPipe's depth glitches look like fast moves, so it let them through.
* **Depth from bone lengths** cut the worst errors and made an arm reaching towards the camera follow much better (shoulder pitch correlation 0.37 → 0.91), but doubled the jitter. Sign flips, and segments lying almost flat to the camera, make the rebuilt depth jumpy. It was on the card as an experiment, off by default. Since 2026-12-01 a different rebuild is on by default; see [Arm accuracy](#arm-accuracy-2026-12-01).
* **Filtering depth harder** did not help.

The errors left are MediaPipe misreading depth for several frames at a time, not random flicker, so no filter can recover them. A better 3D estimator can:
* **Flow matching.** FMPose3D (EPFL, 2026) and FMPose (2026) lift 2D keypoints to 3D with a flow-matching model. Both work one frame at a time, so they give more plausible depth but no temporal smoothness. Their samples are random, so several must be averaged. They are trained on Human3.6M lab data. FMPose3D's weights are licensed CC BY-NC-ND, and it pins PyTorch below 2.5, which does not support this PC's RTX 5080.
* **Stronger single-frame 3D:** NLF (fast, good depth, non-commercial weights) or Fast SAM 3D Body.
* **Temporal lifting:** a model that lifts a window of 2D keypoints to 3D with a learned motion prior, where temporal smoothness comes from the model.

The follow-up research (2026-11-09) on body pose models, the processing around them, datasets and an experiment plan is in [pose-models-research.md](pose-models-research.md).

How it works:
* **Body.** NLF-L (`models/nlf/nlf_l_multi_0.3.2.patch6.torchscript`, `tracking/nlf_body.py`) on the GPU beside WiLoR. It is asked for its 24 body joints only, its person detector runs once a second, and in between the person's box follows the joints. Joints at the picture's edge are marked not visible, so that arm holds. With `--body mediapipe`, MediaPipe Pose Landmarker (`models/mediapipe/pose_landmarker_full.task`, SHA-256-checked, Apache-2.0) gives 33 body points in metres at about 13 frames per second on the CPU. The tracker follows both hands at once, each with its own calibration.
* **Arms** (`teleop.py`).
  * Your upper arm and forearm directions are measured in an upright frame: the camera's up, and your shoulders' line for turning. Until 2026-12-01 the frame came from your torso (shoulders and hips); see [Arm accuracy](#arm-accuracy-2026-12-01).
  * The G1's shoulder pitch, roll and yaw and its elbow are solved so that its upper arm and forearm axes point the same way. This is damped least squares on the G1 model, within the joint limits less 0.05 rad, with the elbow stopping at straight.
  * Directions are matched, not positions, so your arm length and distance to the camera do not matter.
  * With **Wrists**, its wrist roll, pitch and yaw turn its hand like yours.
* **Streaming.** The console sends the angles on `rt/arm_sdk` at 50 Hz, the interface Unitree's `g1_arm7_sdk_dds_example` uses on the real robot:
  * targets and gains for waist and arms (slots 12–28);
  * a weight in `motor_cmd[29].q` that blends them with the robot's own controller;
  * a CRC.

  The weight ramps from 0 to 1 over 1 s when you start and back to 0 when you stop. No joint target moves faster than 2 rad/s.
* **Rules** (console, not browser):
  * simulator only;
  * only the browser that armed the robot;
  * only in Lock Stand or Main Operation Control;
  * values checked;
  * after control ends, the console may only lower the weight.
* **Simulator.** It emulates `rt/arm_sdk` the same way. If messages stop, its weight decays to 0 at 1 per second. What the real firmware does then is not documented, so the console always ramps out itself.
* **Hands** follow your matching hand through the same streaming as the Dexterous hand page, with its gates (fresh, confident tracking; the hand's own lease).

Measured:
* **Retargeting**, on 60 random G1 arm poses turned into body points: within 2° of the true directions (95th percentile) from a cold start, and within 0.5° while following a moving arm; under 1 ms per arm.
* **Browser check** `tests/teleop_browser_check.py`, with `tests/fake_tracker.py` playing a person whose arms move through known angles:
  * the robot's arms followed within 0.12–0.15 rad, lag included;
  * both hands streamed;
  * nothing was sent during the countdown;
  * End control ramped the weight to 0;
  * during the end gesture the arms and hands froze, then control was handed back;
  * Esc also ended control;
  * for a still person with MediaPipe-like jitter (the fake tracker's noisy mode), set with the sliders: the arms moved 0.072 rad per 0.1 s with stabilisation off and 0.0023 at the default;
  * the robot kept its balance throughout.
* **Real tracker on rendered frames.** Frames of the simulated G1 moving its arms were fed to the real tracker as its camera: MediaPipe, WiLoR, the console and the simulator all in the loop. MediaPipe found the body in 100% of samples.
  * Sideways arm motion was followed well: shoulder roll correlated 0.90 and 0.83 with the truth.
  * Motion towards the camera was followed poorly: right shoulder pitch correlated 0.54. Elbow and shoulder yaw were noisy, up to 0.4 rad off on average.

  A rendered robot is harder for MediaPipe than a person, but motion towards the camera is a webcam's weak axis either way. Fast SAM 3D Body or a second camera would be the upgrades.

Not tested: a real person in front of the camera, and the real robot. On the robot, `rt/arm_sdk` is refused by the console for now.

## What was tested

Browser check `tests/full_browser_check.py` (Edge, against the running simulator):
* start-up from the page;
* both hands enabled and posed;
* a can and a handle handed over and gripped;
* the can carried 0.46 m while walking, and dropped on opening the hand;
* objects (2026-11-30): Reset scene, add the cube, remove it from the list, walk on and add the table again (the tray, cup and handle come along and stay on it), Remove all, remove the table;
* both hands released on leaving the page;
* phone-width layout;
* no JavaScript errors.

Browser check `tests/legs_browser_check.py` (its own test stack; the fake tracker's scripted whole person, arms driven at the same time) for walking with your body and the torso:
* refused in Lock Stand;
* the spot taken in the countdown; standing on it sent nothing and the robot stayed put;
* 2026-12-01, with Torso on:
  * coming 20% closer sent 0.23 m/s and walked it 0.82–0.86 m forward in 5 s;
  * marching walked it 1.07–1.11 m in 5 s;
  * a 30° twist set the waist to 14.5° while walking (30.0° with Walk off) and turned it 44–46° in 4 s;
  * stepping back (24% further) sent −0.15 m/s and walked it 0.73–0.74 m back in 5 s;
  * stepping 0.35 m left sent 0.12 m/s and sidestepped it 0.48–0.49 m;
* earlier (2026-11-30, legs only): marching 0.94–0.96 m in 5 s, turning 64–65° in 4 s at 0.3 rad/s, stepping back 0.73–0.79 m, stepping left 0.54–0.56 m;
* End control stopped it while the person kept marching;
* no fall, no JavaScript errors.

The drive pad sends the same command, so it behaves the same. Unit tests: `tests/test_leg_steering.py`.

**Walking accuracy.** Unitree's walking policy on its own follows commands only roughly in this simulator, and differently for each command and arm pose. So the motion service corrects the command it feeds the policy in closed loop (`sim/balance.py`, `VelocityTracker`), from the pelvis velocity measured over one gait period:
* a proportional term;
* an integral, remembered per kind of command (forward, backward, sideways, turning). A stop therefore drops the walking correction, and a move made before starts from what was learnt;
* at zero command, a pull back towards where the stop was commanded.

It also stops stepping only once the robot is at rest with its feet apart. The still stand balances only fore and aft, and sideways drift or a narrow stance tipped it over.

Scripted check `tests/walk_tracking_check.py` (2026-11-30):
* **Setup:** the hands model, commands sent as the drive pad sends them, 7 s walk then 4 s stop.
* **Cases:** 15, namely forward, backward, sideways and turning at 0.1–0.3 m/s and 0.4 rad/s, two combined moves, and two reversals.
* **Arm poses:** the hands' rest pose, and arms hanging straight down over `rt/arm_sdk` as the camera teleoperation sends them.

| | Arms at rest, before | Arms at rest, now | Arms hanging down, before | Arms hanging down, now |
|---|---|---|---|---|
| Speed vs command | 0.1 m/s back ran at 0.25; 0.15 sideways at 0.09 | within 5% | 0.1 m/s back at 0.05; 0.15 sideways at 0.08; 0.4 rad/s right turn at 0.31 | within 4% |
| Drift on the other axes | up to 0.10 m/s | ≤ 0.007 m/s, ≤ 0.012 rad/s | up to 0.07 m/s and 0.08 rad/s | ≤ 0.005 m/s, ≤ 0.002 rad/s |
| Slide after a stop | up to 0.75 m | ≤ 0.11 m | up to 0.17 m | ≤ 0.07 m |
| Turn after a stop | up to 9° | ≤ 8° | up to 6° | ≤ 7° |
| Falls | none | none | none | none |

"Before" is the same check with the correction turned off. Run in eight other orders (`--shuffle`), nothing fell and arms hanging down passed every case. With arms at rest, the stop from 0.3 m/s backward took 0.100–0.114 m; this policy brakes slowly when walking backward. The still stand can still turn the robot as it settles after a stop: up to 15°, once in those 16 runs. With the arms also raised 0.3 rad forward and back every 8 s (`--arms swing`):
* the speeds stayed within 8%, except one combined move at 23% under;
* stops took up to 0.13 m;
* without the correction: up to 36% off, and stops up to 0.59 m.

Raising them 0.6 rad every 5 s makes the simulated robot fall, with or without the correction.

Scripted checks with the same simulator code:
* the full start-up sequence, band release, walking and turning, without falls;
* a can and a handle kept in hand while walking at 0.3 and 0.45 m/s;
* the crate pushed 27 cm by walking into it.

Unit tests are in `tests/test_robot_hands.py`. They check:
* the robot model still matches what Unitree's DDS bridge expects (29 motors, same sensors, legs first);
* the hand mount and mass;
* the arm rest pose;
* grip and drop;
* the table and requests;
* camera presets;
* the console's left/right routing.

## How the simulation is built

* **Model** (`sim/g1_hands.py`):
  * Starts from unitree_mujoco's G1 scene and replaces each rubber hand with the xr_teleoperate Inspire hand, the same model as the stand-alone hand simulator.
  * The mount was found by fitting that hand onto Unitree's own G1 + Inspire FTP model (unitree_ros) by its eight finger joints, which agree within 1–4 mm.
  * The robot keeps its 29 motors and its sensors. Unitree's DDS bridge, the motion service and the walking policy are unchanged.
* **Hand motors** are emulated by the same `HandEmulator` as the stand-alone simulator (registers, speed, force limit, tactile). They act as joint torques, not as extra MuJoCo motors.
* **Hand mass.** Each hand weighs 0.5 kg. Unitree's FTP model lists 0.878 kg. With that mass, this simulator's own Lock Stand tips forward once the band is lowered: its centre of mass moves ahead of the feet and the ankles saturate. Lock Stand here holds a fixed posture and does not balance. 0.55 kg still stands; 0.65 kg does not.
* **Arm rest pose.** Unitree's walking policy was trained without arm joints. It walks as commanded only when the upper body's centre of mass is where its training model had it. The heavier hands moved that point from 17.7 mm to 31 mm ahead of the pelvis, and the robot then walked up to twice as fast as commanded. With hands, the arms rest slightly back (shoulders 0.30 rad, elbows 0.25 rad), which restores 17.5 mm. Walking at 0.3 m/s then covers 1.13 m in the test, against 1.31 m for the robot without hands.
* **Grip physics.** Each fix below was needed before a hand could hold anything while the robot walked:
  * The palm collides through a flat box. The palm mesh's convex hull includes the wrist flange and thumb motor, and pushed held objects out sideways.
  * The finger pads have friction 1.5, as rubber pads do. With 1.0, a can slipped out when the robot started walking.
  * The no-slip solver is on (5 iterations). Without it, a held handle crept out at about 1 cm/s.
* **Handing over.** A soft spring holds the object weightless against the palm, like a person handing it over. It lets go once two digits press it (150 g each for 0.3 s), or after 4 s. If the fingers have not closed by then, the object falls.
* **What stays in hand.** The can and the handle stay in hand while walking. The 5 cm cube slips out when walking starts, and the 7 cm ball rolls out of a palm grip, so both are table and floor objects.
* **Objects** (`sim/objects.py`) are compiled into the model once, because the bridge keeps the model. An object that is not in use is parked: hidden, far away, without contacts and floating. The tray, cup and grab handle are each made of several simple shapes (the cup's wall is 16 thin boxes), so they are hollow or open where a real one is. Checked in `tests/test_robot_hands.py` at the simulator's own time step: the scene settles within 2 mm, upright; the cube dropped into the cup ends up on its base; adding the table again carries everything on it within 5 mm.

## Research: tracking body and hands with a camera

Goal: drive the robot from your own body and hands in front of a webcam. Hand tracking already runs (WiLoR, see the [hand guide](hand.md)). Body tracking would add the arms, waist and gestures. Research done 2026-11-08 from primary sources. Most strong trackers are licensed for non-commercial use only.

| Model | What it gives | Hands | Speed | Licence | Fit here |
|---|---|---|---|---|---|
| MediaPipe Pose + Hand Landmarker | 33 body points (rough 3D) + 21 per hand | Yes | Real time on the CPU | Apache-2.0 | Quick start beside WiLoR, which keeps the GPU; weakest depth |
| RTMW / RTMW3D (rtmlib, ONNX) | 133 whole-body points (2D; 3D relative to a root point in RTMW3D) | Yes | RTMW-l about 35 ms on a CPU | Code Apache-2.0; weights' commercial use unclear | Good 2D, light |
| NLF (Neural Localizer Fields) | 3D body points in the camera frame, SMPL/SMPL-X fits | Coarse | NLF-S 79 fps on an RTX 3090 | Code MIT, weights non-commercial | Best real-time 3D body to pair with WiLoR |
| Fast SAM 3D Body (2026) | Meta's SAM 3D Body made faster, with a converter to SMPL | Not confirmed | About 65 ms per frame on an RTX 5090 | MIT code, SAM weights (access request) | Already drives a Unitree G1 from one RGB camera |
| GEM-X → NVIDIA SONIC | Whole body for SONIC, NVIDIA's G1 whole-body controller | No: wrists and fingers are streamed as zeros | About 12 fps in NVIDIA's example log | Apache-2.0 code; NVIDIA Open Model License weights | Live whole-body imitation; Linux; no walking from your own steps |
| GVHMR, WHAM, TRAM, PromptHMR | SMPL/SMPL-X in the world frame | No | Offline or slow | Mostly non-commercial; need SMPL | For recording motions, not live control |
| SMPLer-X / SMPLest-X, Multi-HMR | SMPL-X | Yes (coarse) | Large models, slow | Non-commercial | Not for live control here |

Turning tracking into robot actions:
1. **Upper-body teleoperation (recommended first).**
   * Estimate shoulder, elbow and wrist in 3D, and the wrist orientation from WiLoR.
   * Solve arm inverse kinematics, as Unitree's xr_teleoperate does for Vision Pro / PICO / Quest input (Pinocchio IK on 7-DoF arms).
   * Stream the result to the robot over `rt/arm_sdk`. Unitree's example: kp 60, kd 1.5, 50 Hz, blend weight in `motor_cmd[29].q`. Unitree's own controller keeps the legs balanced.
   * Hands stay on WiLoR.
   * Walking stays on the pad, or comes from gestures.
2. **Gestures to commands.** Classify hand or body gestures (for example a palm push for "walk", a fist for "stop") and map them to the console's existing actions. Use a hold-to-confirm time and a dead-man gesture.
3. **Whole-body imitation.**
   * Needs a trained tracking policy: NVIDIA SONIC (live, via GEM-X), or TWIST / GMR for recorded motion.
   * Linux tooling; tests start on a gantry.
   * Webcam depth is weak, so it is noisy for fast moves. NVIDIA notes that reaching forward can make the robot step.

**Recommendation.**
* Start with MediaPipe or NLF for the body, plus WiLoR for the hands, then IK and `rt/arm_sdk` with ramping, speed caps and the same safety leases as the hand. **Built (2026-11-08) with MediaPipe, and with NLF-L since 2026-11-10 (see [pose-benchmark.md](pose-benchmark.md)): see Camera teleoperation above.**
* Upgrade to Fast SAM 3D Body if the depth is not good enough.
* Leave whole-body imitation (SONIC) for a Linux machine.

Not verified: MediaPipe's GPU support on Windows in Python; how fast Fast SAM 3D Body runs on the RTX 5080 Laptop; whether these build on Blackwell GPUs under Windows.

## Research: objects the robot can interact with

What works now in MuJoCo, on this page:
* objects compiled into the scene, placed and removed at run time;
* pushing them by walking;
* handing them to a hand, which grips, holds and drops them;
* tactile and force readings from the contacts (Dexterous hand page).

Picking things up from the table under your control:
1. **Arm control.** Done for the simulator: it emulates `rt/arm_sdk`, and camera teleoperation drives it (see above). Still missing: an arm panel without the camera (hand position jogging or a reach target), and enabling the path on the real robot after tests on a gantry.
2. **Wrists.** Done (2026-12-01): camera control turns the robot's wrists like your hands, from WiLoR's hand orientation.
3. **Stand controller.** Make the simulator's stand balance heavier arm loads, so the hands can weigh their real 0.878 kg.
4. **Isaac Lab.** Unitree's own `unitree_sim_isaaclab` already has G1 + Inspire tasks with objects: pick-and-place of a cylinder and a red block, block stacking, and a whole-body move task. It speaks the robot's DDS topics and works with xr_teleoperate. It needs Ubuntu, an RTX GPU and Isaac Sim 5.0 or later for RTX 50-series cards. It is not tested here.
