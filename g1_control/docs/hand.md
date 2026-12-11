# Inspire RH56DFTP dexterous hand

The console's **Dexterous hand** page controls one Inspire RH56DFTP hand over its own Modbus TCP interface, against a real hand or the simulator in this repository.

## Start

```powershell
.\.venv\Scripts\python.exe -m g1_control.sim.inspire_hand        # simulated right hand on 127.0.0.1:6000
.\start-control.ps1                                              # console; open the "Dexterous hand" page
```

For a left hand add `--side left`; for two hands run a second simulator with `--port 6001 --view-port 8768`. If the robot + hands simulator (`mujoco_g1 --hands`) is running too, it already holds ports 6000 and 6001: give this one another port, e.g. `--port 6002`. The page fills in the port of the simulator it shows, and warns if the console is connected to a different one. The simulator needs Unitree's hand model once:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/xr_teleoperate
git -C xr_teleoperate sparse-checkout set assets/inspire_hand
```

A real hand needs the console started with `.\start-control.ps1 -Robot`, and this PC on the hand's subnet:

| Hand | Address |
| --- | --- |
| Fitted to a G1, left / right | 192.168.123.210 / 192.168.123.211, port 6000 (Unitree) |
| Out of the box | 192.168.11.210, port 6000 (Inspire manual) |

Don't run Unitree's hand driver (`inspire_hand_sdk` `Headless_driver.py`) at the same time: two Modbus masters would fight over the hand.

## Using the page

1. **Connect.** Connecting only reads (`ANGLE_ACT`).
2. **Enable hand control.** One browser holds control and renews a 1.5 s lease. It is released when the window loses focus, the tab is hidden, or you leave the hand page; playback then stops and the hand holds its position.
3. **Predefined movements** (03). The **Speed** and **Force limit** sliders apply to every step that doesn't set its own values. **Loop** repeats a movement.
   * **Poses:** open, relaxed, fist, point, victory, three, rock, call me, thumbs up, OK.
   * **Grasps:** precision pinch, cylinder pre-grasp, key (lateral) grip.
   * **Sequences:** count 1–5, finger wave, grasp and release, pinch and release.
4. **Custom pose & movement** (04):
   * Six sliders set ANGLE_SET in 0–1000, with the manual's degrees beside each. **Keep** sends −1, so that DOF does not move.
   * **Send pose** writes speed, force limit, then angles. **Live** sends while you drag. **Copy actual** loads the measured angles.
   * **Add as step** appends the pose to the step list. Each step has a hold and a timeout, and can be loaded back, reordered or deleted.
   * **Save** stores the movement (in `g1_control/hand/user_movements.json`), and it appears under *Custom* in 03. **Play steps** runs it without saving. **Export / Import** use JSON files.
   * **Edit** on any movement copies its steps into the builder.
5. **Stop (hold)** or <kbd>Esc</kbd> stops playback and writes the measured angles back as targets, so the hand stays where it is. It is not an emergency stop: use the hand's power for that.

The state table shows per DOF: target, actual (bar with a target marker), angle in degrees, force (g), current (mA), status, errors and temperature. Tactile pads show as 17 heat maps, read every 0.5 s.

## Camera control (WiLoR on the GPU)

Card **04 Camera control** makes the hand follow your own hand in front of a webcam. Tracking uses [WiLoR](https://github.com/rolpotamias/WiLoR) (CVPR 2025): it detects the hand, then reconstructs it in 3D (21 keypoints, from the MANO hand model) on your GPU. The console turns those keypoints into the six Inspire values.

**Licences:**
* WiLoR models: CC BY-NC-ND.
* MANO: non-commercial, with registration.
* Ultralytics detector: AGPL-3.0.

This is fine for research and personal use, but not for a commercial product.

The tracker follows both of your hands at once, each with its own calibration, and your body with NLF-L (or MediaPipe Pose with `--body mediapipe`). This page uses the hand chosen under **Your hand**. The Robot + hands page uses both hands and the body to drive the whole robot: see [Robot + hands](robot-hands.md#camera-teleoperation). `--no-body` turns body tracking off.

### One-time setup

Already done on this PC:
* `.venv-tracker`, a separate environment: PyTorch 2.11 with CUDA 12.8 (needed for the RTX 5080), Ultralytics, smplx, and WiLoR-mini's model code at a pinned commit.
* `models/wilor/`: the authors' `detector.pt` and `wilor_final.ckpt`, checked against their SHA-256, plus `wilor_final.safetensors` extracted from the checkpoint (the tracker loads only this).

You need to add MANO, which requires your own account:

1. Sign up at <https://mano.is.tue.mpg.de> and accept its licence.
2. Download **Models & Code** and unzip it.
3. Copy `mano_v1_2/models/MANO_RIGHT.pkl` to `models/wilor/`.
4. Run `.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.setup_wilor`. This writes a plain-NumPy copy, `MANO_RIGHT_numpy.pkl`, because the original file needs the unmaintained `chumpy` library. The conversion loads only the data types a MANO file contains (arrays, a sparse matrix, chumpy arrays and the chumpy selection that holds the 10 shape components), so it cannot run code hidden in a pickle.

Done on this PC on 2026-11-08 with your `MANO_RIGHT.pkl`. WiLoR-mini can download MANO from a third-party mirror; this setup never does.

### Run

```powershell
.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service             # camera 0
.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service --camera 1  # another camera, e.g. the C270
```

Measured on this PC's RTX 5080 Laptop GPU:
* hand detector: 8 ms per frame;
* WiLoR: 23 ms per frame;
* total: about 32 frames per second, using 1.6 GB of GPU memory.

The camera is often the limit: the integrated one delivered 15 frames per second. Without MANO the tracker runs the detector only, so you can check the camera and GPU while waiting.

Accuracy, measured by rendering the MANO hand itself in known poses and comparing WiLoR's keypoints with the true ones (after aligning the wrist and rotation):

| Pose | Keypoint error | Detector confidence |
|---|---|---|
| Open hand | 3–5 mm | 0.70–0.89 |
| Half closed | 8–10 mm | 0.72–0.83 |
| Fist | about 19 mm | about 0.6; not detected when seen straight from the palm side |

Fists are the hard case because the fingers hide each other. The console holds the hand when confidence drops below 0.5, so if streaming pauses on a fist, turn your hand slightly so the camera sees the curled fingers from the side.

### Flow on the page

1. **Tracker:** shows the GPU, frame rate and time per frame, and whether a hand is in view.
2. **Camera & hand:** choose the camera and which of your hands to follow. **Mirror** flips the preview only.
3. **Calibrate:** hold your hand open and press **Open hand**, then make a fist and press **Fist**. **Open hand** sets all six ranges; **Fist** sets the four fingers only, and the thumb keeps its range (see [Fingertip assist](#fingertip-assist)). Until you do, typical human ranges are used.
4. **Preview:** the bars show the values your hand would send (orange), next to the robot hand's actual position (blue marker). **Fingertip assist** (on by default) shows when it is acting: OK/PINCH or THUMB ACROSS with its strength. Nothing is sent yet.
5. **Control the hand:** connect and enable hand control (card 01), then press **Start control**. A 3, 2, 1 countdown appears on the camera preview, and nothing is sent until it ends. Then the hand follows yours until you end control. Speed and force limit come from card 03. For a live hand, the console asks you to confirm first.

   **Ending control** works three ways: show peace signs ✌✌ with both hands for a second, press **End control**, or press <kbd>Esc</kbd>. While you hold the peace signs, the robot freezes, so it does not copy them; drop them within the second and control carries on.
6. **Record:** adds a step in card 05 whenever your hand pose changes clearly (at most every 0.4 s). You can then save and replay it like any custom movement.

### Retargeting

`tracking/retarget.py` converts the 3D keypoints into the six hand values. It uses only angles, so the result is the same wherever your hand is and however it faces the camera.
* **Fingers:** the bend at the knuckle, middle and end joints is added up. At the knuckle, only bending in the palm's plane counts, so spreading your fingers sideways has no effect.
* **Thumb bend:** the bend at the thumb's middle and end joints.
* **Thumb rotation:** the angle between the thumb's base bone and the line across your knuckles.

Calibration maps each of these linearly from your open hand (1000) to your fist (0). A One-Euro filter then smooths jitter while still following quick moves.

### Fingertip assist

The plain angle mapping above has no idea where the fingertips end up, and the RH56DFTP's thumb is built differently from yours. Measured by posing the MANO hand exactly and driving the simulator's hand model with the result:
* **OK sign:** after calibration, the robot's thumb stopped 15.7 mm from its index (with the default ranges they touched only by luck). The robot's thumb meets its index tip only in a small region: index 450–500, thumb bend 450–550, thumb rotation 0–150.
* **Fist:** your thumb, a little bent and lying across your fingers, mapped to thumb bend 603 and rotation 464. The robot's thumb stayed half out instead of folding across; its own fist preset is 300 / 0.
* **Calibration made it worse:** a fist used to set the thumb's closed end too, which narrowed the thumb's range. **Fist** now calibrates the four fingers only.

It was not a coordinate or left/right mix-up: every joint mapped as intended. So `tracking/contact_assist.py` adds two corrections after the angle mapping and before smoothing.
* **OK sign and pinch:** as your thumb tip nears your index tip (from 0.5 to 0.25 hand lengths, a hand length being wrist to middle knuckle), the robot's index, thumb bend and thumb rotation blend into the nearest of its own poses where those two tips meet within 12 mm. Those poses come from `tracking/inspire_contacts.json`, which `tracking/make_contacts.py` computes from the simulator's hand model.
* **Fist:** when your little, ring and middle fingers are curled and your thumb lies over your fingers (its tip near their middle joints), the robot's thumb blends to its own fist thumb (300 / 0). A thumbs-up, with the thumb away from the fist, is left alone.
* **Not a pinch in a fist:** with the other three fingers curled, the contact only applies while your index is clearly open (as when picking up something small). Seen from the back, WiLoR places a fist's thumb near the index tip, and without this the robot's index opened to meet it.

Distances are in hand lengths, so hand size, distance from the camera and which hand you use do not matter. The robot's thumb cannot reach its middle fingertip (19.6 mm at best in the model), so only thumb–index contact is assisted. Untick **Fingertip assist** (here, or in the Hands row on the Robot + hands page) for the plain mapping.

**Show the palm or the side of your hand for an OK sign or pinch.** Seen from the back, your index hides behind the thumb and WiLoR misreads it, so there is no contact to assist.

Results:

| Pose | Without assist | With assist |
|---|---|---|
| Exact MANO OK sign, pinch | tips 15.7 mm apart after calibration | thumb and index touching: tips 11–12 mm apart, surfaces within 0.6 mm |
| Exact MANO fist, point | thumb half out | thumb across (300 / 0) |
| Exact MANO thumbs-up, open, relaxed | — | unchanged |
| End to end: WiLoR on rendered palm-side OK and pinch → console → hand simulator | simulated tips 56 mm apart, never touching | touching in 85% of samples (the rest are the moves in and out), tips 12 mm apart |
| End to end: rendered fist seen from the back | thumb straight out (bend 1, rotation 988) | thumb folded against the index (205 / 332), index still curled |

The end-to-end runs played a rendered clip through the tracker (`--video`) into the hand simulator, 60 s each. It has not yet been tried with a real hand in front of the camera.

### Safety while streaming

The console, not the tracker, decides what reaches the hand. It writes `ANGLE_SET` only when all of these hold:
* control is on and the countdown is over; while control is on, the browser renews a 0.4 s lease every 0.1 s;
* you are not making the end gesture (peace signs with both hands, `tracking/gestures.py`);
* hand control is still enabled for your browser;
* the tracker's data is under 0.3 s old and the detection confidence is at least 0.5.

It writes at most 25 times a second, and only when a value changes. Values go through the same range checks as everything else.

The end gesture, **End control**, <kbd>Esc</kbd>, Stop, or losing window focus ends control. Your hand leaving the camera's view pauses the writes. Either way, the hand holds its last target. Camera control of a live hand asks for confirmation first.

The end gesture is the same on both pages: index and middle finger straight, ring and little finger bent, on both hands at once, for 1 s. A short tracking dropout (under 0.25 s) does not restart the second. No grasp, pinch, point or open hand looks like it, and needing both hands makes it hard to make by accident.

Tests:
* `tests/test_tracking.py`: the retargeting maths, the MANO conversion, and every streaming gate.
* `tests/test_contact_assist.py`: the fingertip assist on MANO hand poses (`tests/data/mano_hand_poses.json`), checked against the simulator's hand model.
* `tests/camera_browser_check.py`: the page flow, using `tests/fake_tracker.py` in place of the GPU tracker.

With the real MANO model, the WiLoR tracker was run on rendered MANO hands closing and opening, through the console's camera streaming, into the hand simulator. Over 10 s it detected the hand in every sample and the console wrote 84 poses. The simulated index finger followed the tracker with a correlation of 0.99, about 0.2 s behind. Release stopped the stream. It has not yet been tried with a real hand in front of the camera, or with the real RH56DFTP.

## Allowed ranges (enforced before sending)

From the RH56DFTP user manual V1.0.0, section 2.6. DOF order: little, ring, middle, index, thumb bend, thumb rotation.

| Register | Address | Range | Meaning |
| --- | --- | --- | --- |
| ANGLE_SET | 1486 | −1, 0–1000 | 1000 open (thumb rotated out beside the palm), 0 bent (thumb across the palm); −1 = no action |
| SPEED_SET | 1522 | 0–1000 | 1000 = full stroke in 0.6 s with no load |
| FORCE_SET | 1498 | 0–3000 | fingertip force limit in grams; the finger stops when FORCE_ACT reaches it |
| ANGLE_ACT / FORCE_ACT / CURRENT | 1546 / 1582 / 1594 | 0–1000 / −4000–4000 g / 0–2000 mA | read only |
| ERROR / STATUS / TEMP | 1606 / 1612 / 1618 | bytes | errors: locked rotor, over-temperature, overcurrent, motor abnormal, communication |
| CLEAR_ERROR | 1004 | 1 | the console's **Clear errors** |
| Tactile | 3000–5123 | 0–4095 per cell | 17 pads, 1062 cells |

The manual gives these angle ranges: fingers 20°–176°, thumb bend −13°–70°, thumb rotation 90°–165°.

The console writes no other registers: no IP, ID or baud changes, no flash saves, no factory reset, no force calibration.

## Protocol details and their sources

* **Modbus addressing**, from Unitree's `inspire_hand_sdk`: a group is written at its start address, one 16-bit register per value (`write_registers(1486, 6 values)`). One-byte values come two per register, high byte first. The manual itself does not state that byte order.
* **STATUS meanings** come from Inspire's SDK, not the DFTP manual: 0 releasing, 1 grasping, 2 at position, 3 force limit reached, 5 current protection, 6 stalled, 7 actuator fault.
* **Firmware quirks**, reported by the hardware-tested `inspire_rh56dftp` driver: replies carry transaction ID + 1, so the console does not check it. Every write's acknowledgement must be read, or the hand stops answering. The console waits 300 ms before reconnecting.
* **Thumb rotation direction.** This follows the manual (1000 is the larger 165° angle) and Unitree's teleoperation code (1000 maps to joint −0.1 rad, rotated out). That driver's README says the opposite (1000 = across the palm). Check this on your hand with a slow, small move before relying on it.

## Simulators

| Simulator | What it gives you | Use here |
| --- | --- | --- |
| **`g1_control.sim.inspire_hand`** (this repository) | MuJoCo model built from Unitree's Inspire URDF, with the six coupled joints as joint equalities. Emulates the manual's registers over Modbus TCP, including the transaction-ID quirk, and refuses out-of-range writes (exception 3). Fingers move at the manual's speeds and stop at FORCE_SET. A fixed ball or bar gives contact forces and approximate tactile readings. Live view in the console. | **Yes: the console talks to it exactly as to the real hand.** |
| [unitree_sim_isaaclab](https://github.com/unitreerobotics/unitree_sim_isaaclab) | G1 with Inspire hands in Isaac Sim (pick-and-place tasks). Ubuntu with an RTX GPU. Hands over DDS `rt/inspire/cmd` / `rt/inspire/state` with normalized 0–1 values (the DFX-style interface), using the same joint ranges as here. | Not Modbus, so the console can't drive it directly; it would need a DDS bridge. |
| [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) | Unitree's teleoperation stack, with the Inspire URDFs and meshes used above (Apache-2.0). It drives real FTP hands over DDS `rt/inspire_hand/ctrl/l|r`. | Model source. |
| [dex-urdf](https://github.com/dexsuite/dex-urdf) | Inspire hand URDFs for retargeting (SAPIEN / Isaac / PyBullet). | Alternative model. |
| Correll Lab RH56DFX model ([correlllab.github.io/rh56dfx](https://correlllab.github.io/rh56dfx.html)) | A sim-to-real validated MuJoCo model of the RH56DFX, from a 2026 paper on force control. | Worth comparing for force behaviour; not checked here. |
| Inspire CAD (`NaCl-1374/inspire_hand_ws`, folder `inspire_R1`) | STEP models and dimension drawings of the RH56DFTP left and right hands. | Exact geometry for your own model. |

**What the simulator does not show:**
* Real actuator dynamics: linear actuators with backlash; here, position-controlled joints.
* Real force sensing: here, contact forces converted to grams.
* Real tactile maps: here, a blob scaled by contact force.
* Temperatures and currents, which are placeholders.
* Self-collision: the fingers pass through each other in the simulator.

The presets were therefore checked separately. Every step's whole path, with all DOFs moving at one speed, keeps the thumb at least 0.5 mm from the fingers on the model's convex hulls. Gestures always park the thumb, move the fingers, then bring the thumb in.

Changes made for the hands on the simulated G1 (2026-11-08). They apply to the stand-alone simulator too:
* The six motors act as joint torques (position servo, kp 3, kv 0.08, torque capped by the force limit) instead of MuJoCo actuators. This is the same physics, and the robot keeps its 29 motors.
* The palm collides through a flat box at the palm surface. The palm mesh's convex hull, which includes the wrist flange and thumb motor, pushed held objects out sideways.
* The fingers have friction 1.5, as rubber pads do.
* Each mesh is loaded once; the URDF lists it as both visual and collision geometry.

The hand page checks passed after these changes. The **Wrap grip** preset closes the fingers with the thumb parked, for objects held against the palm. See [Robot + hands](robot-hands.md).

## Code

| File | Contents |
| --- | --- |
| `hand/protocol.py` | Register map, ranges, conversions |
| `hand/modbus.py` | Standard-library Modbus TCP client (FC 03/06/16) |
| `hand/presets.py` | Built-in movements and the movement format |
| `hand/controller.py` | Connection, polling, lease, player, movement store |
| `sim/inspire_hand.py` | Simulator: model, register emulation, Modbus server, view |
| `tracking/retarget.py` | Your hand's angles to the six values, calibration |
| `tracking/contact_assist.py` | Fingertip assist: OK/pinch contact, thumb across a fist |
| `tracking/make_contacts.py` | Builds `inspire_contacts.json` from the hand model (run with `.venv`) |
| `tests/test_hand.py` | Protocol, client (with the firmware quirk), controller, preset clearance, simulator over TCP |
| `tests/hand_browser_check.py` | Browser QA of the page |

Not yet verified on a real RH56DFTP: everything above was run against the simulator only.
