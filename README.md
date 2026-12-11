# G1 EDU local operator console

A browser UI and a local Python bridge to the installed `unitree_sdk2_python` checkout. It supports the verified high-level G1 SDK actions, a DDS simulator mode, and a low-level connector for your own controllers. The app stays on this Windows PC and binds its HTTP service to `127.0.0.1` only.

The G1 has no TCP command interface: everything is DDS (RTPS over UDP). See [connectors and simulators](g1_control/docs/connectors-and-simulators.md) for the protocol, the `g1_control/connectors` package and a comparison of simulators.

## What to download

The repository holds this project's code and documents only. The Python environments, other projects' repositories, model files and data are left out (see `.gitignore`). They are large, and several licences forbid passing them on. Fetch only what you need; nothing below is needed in `data/`, which the app does not read. Versions and commits are the ones used and tested here, on Windows 11 with an RTX 5080 Laptop GPU.

| For | What | Where it goes |
|---|---|---|
| Console (always) | Python 3.10 environment, Unitree's Python SDK | `.venv/`, `unitree_sdk2_python/` |
| Simulator | Unitree's MuJoCo simulator, G1 walking policy | `unitree_mujoco/`, `unitree_rl_gym/` |
| Simulated hands | Inspire hand model | `xr_teleoperate/` |
| Camera tracking | GPU environment; WiLoR, MANO, MediaPipe and NLF model files | `.venv-tracker/`, `models/` |
| Pose benchmark only | Benchmark environment, InstantHMR, CMU Panoptic videos | `.venv-bench/`, `third_party/`, `models/`, `data/panoptic/` |

**Console** (PowerShell, in the repository folder):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements\console.txt
git clone https://github.com/unitreerobotics/unitree_sdk2_python
git -C unitree_sdk2_python checkout 814556d
.\.venv\Scripts\python.exe -m pip install --no-deps -e .\unitree_sdk2_python
```

**Simulator and simulated hands:**

```powershell
git clone https://github.com/unitreerobotics/unitree_mujoco                      # tested at 1eb6642
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym
git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco # tested at 276801e
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/xr_teleoperate
git -C xr_teleoperate sparse-checkout set assets/inspire_hand                     # tested at 817fb00
```

**Camera tracking** (NVIDIA GPU with CUDA 12.8; PyTorch comes from PyTorch's own package index, named in the file):

```powershell
py -3.10 -m venv .venv-tracker
.\.venv-tracker\Scripts\python.exe -m pip install --no-deps -r requirements\tracker.txt
```

Then put these model files in `models/` (the code checks the WiLoR and MediaPipe files' SHA-256):

| File | Source | Licence |
|---|---|---|
| `models/wilor/detector.pt`, `models/wilor/wilor_final.ckpt` | [WiLoR's release](https://huggingface.co/spaces/rolpotamias/WiLoR/tree/main/pretrained_models) | Non-commercial (WiLoR, MANO) |
| `models/wilor/mano_mean_params.npz` | [WiLoR repository](https://github.com/rolpotamias/WiLoR), `mano_data/` | as WiLoR |
| `models/wilor/MANO_RIGHT.pkl` | Your own download from <https://mano.is.tue.mpg.de> (free account; **Models & Code**, `mano_v1_2/models/`). Never from a third-party mirror. | MANO licence, non-commercial |
| `models/mediapipe/pose_landmarker_full.task` | [Google's MediaPipe models](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task) | Apache-2.0 |
| `models/nlf/nlf_l_multi_0.3.2.patch6.torchscript` | [NLF releases](https://github.com/isarandi/nlf/releases) | Non-commercial |

Then run `.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.setup_wilor` once: it checks the WiLoR files and writes `wilor_final.safetensors` and a plain-NumPy `MANO_RIGHT_numpy.pkl`. Without the NLF file the tracker uses MediaPipe for the body by itself; `--body mediapipe` chooses it outright. Details: [hand guide](g1_control/docs/hand.md#one-time-setup).

**Pose benchmark only** ([pose-benchmark.md](g1_control/docs/pose-benchmark.md)):
* `.venv-bench`: Python 3.14, `pip install -r requirements\bench.txt`.
* `third_party/InstantHMR`: `git clone https://github.com/Naturalpad-studio/InstantHMR third_party/InstantHMR` (tested at eac9ca7), and its ONNX weights from <https://huggingface.co/momolesang/InstantHMR> into `models/instanthmr/`.
* `models/nlf/nlf_s_multi_0.2.2.patch2.torchscript` from the [NLF releases](https://github.com/isarandi/nlf/releases), and `models/mediapipe/pose_landmarker_heavy.task` from Google's MediaPipe models.
* `data/panoptic/<sequence>/`: for 161021_hands2, 171204_pose3 and 171026_pose3, the files `calibration_<sequence>.json`, `hdPose3d_stage1_coco19.tar` (unpacked beside it) and `hdVideos/hd_00_00.mp4` (`hd_00_25.mp4` for 171026_pose3). Fetch them with the [Panoptic toolbox](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox)'s `scripts/getData.sh`. Research use only; no commercial use, no redistribution.

## Start

Open PowerShell in the repository folder:

```powershell
.\start-control.ps1
```

This opens <http://127.0.0.1:8765>. Without a robot, use the simulator (below). Runtime uses Python's standard library and the SDK already installed in `.venv`; the simulator adds MuJoCo. No Node.js, cloud service, or extra runtime package is needed. Playwright is installed only for browser QA.

To allow a live connection, stop the server with Ctrl+C and run:

```powershell
.\start-control.ps1 -Robot
```

If PowerShell blocks scripts, run the Python entry point directly:

```powershell
.\.venv\Scripts\python.exe -m g1_control.server --enable-robot --open
```

Neither startup nor Connect sends motion commands. The live Connect operation reads the current FSM and the arm action list. Commands require explicit arming in the UI.

## Simulator

**How to use the console, step by step: [console guide](g1_control/docs/console-guide.md).**

Unitree's MuJoCo simulator is installed in `unitree_mujoco/` with a Windows launcher. Start it, then the console:

```powershell
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1
.\start-control.ps1
```

Main Operation Control in the simulator balances and walks with Unitree's pre-trained G1 policy. Fetch it once into `unitree_rl_gym/` (about 0.5 MB):

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym
git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco
```

The live view of the simulated G1 appears in the Locomotion card. Connect, arm (no physical checks in the simulator), then follow the **Start-up sequence** card, as in Unitree's manual: **Damping Mode → Lock Stand → Lower to floor → Main Operation Control → Release band**. The robot then stands on its own and walks, and posture, gesture and arm-library buttons play in the view. **Reset robot** in the view's toolbar puts it back in the band after a fall.

The buttons go to a simulated motion service that answers the robot's own `LocoClient` and arm requests, so the console uses the same code path as in Live mode. Walking is Unitree's policy from `unitree_rl_gym` (run in numpy; PyTorch is not needed); standing still is a stiff stand with an ankle strategy written for this simulator; postures and gestures are scripted. None of it is Unitree's firmware. Use **Pop out** to keep the view visible while you scroll. Pass `--window` to the launcher to also open MuJoCo's own window.

Simulator mode needs no `-Robot` flag and uses DDS domain 1 (`--sim-domain` on the console, `--domain` on the launcher). With another simulator, such as unitree_sim_isaaclab on an Ubuntu machine, enter this PC's address on that network (never `192.168.123.x`). Drive commands then go to `rt/run_command/cmd`, and posture and gesture buttons stay disabled.

For low-level work, run the Python port of Unitree's Basic Motion Routine while the simulator runs. Low-level commands take over the motors from the simulated service:

```powershell
.\.venv\Scripts\python.exe -m g1_control.lowlevel_routine
```

## Dexterous hand (Inspire RH56DFTP)

The **Dexterous hand** page controls an RH56DFTP over its own Modbus TCP interface. It offers predefined gestures, grasps and sequences, a custom pose panel with a step builder (save, play, loop, export), live state, and tactile heat maps. Values are checked against the manual's ranges before sending. Try it with the bundled simulator:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/xr_teleoperate
git -C xr_teleoperate sparse-checkout set assets/inspire_hand
.\.venv\Scripts\python.exe -m g1_control.sim.inspire_hand
```

The **Robot + hands** page runs the G1 and both hands in one simulation, with a table, a tray, a cup, a grab handle and other objects to push, hand over and carry (**Reset scene** sets the table with them; **Remove all** clears it): start `.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1 --hands` (right hand on Modbus 127.0.0.1:6000, left on 6001). To also have the **Dexterous hand** page's own simulator, start it on a free port, `.\.venv\Scripts\python.exe -m g1_control.sim.inspire_hand --port 6002`; the hand page fills in that port. Both pages share the console's right-hand connection, so reconnect when you switch pages. With the tracker running (`.\.venv-tracker\Scripts\python.exe -m g1_control.tracking.wilor_service`), its **Camera teleoperation** card lets your arms drive the robot's arms (NLF-L body tracking, chosen by the [pose benchmark](g1_control/docs/pose-benchmark.md); `rt/arm_sdk`), your hands its hands and, turning, its wrists (WiLoR; **Wrists**), your torso's twist its waist (**Torso**), and, with **Walk**, your body steers its walking from your head and shoulders (lean or move towards the camera to walk, away to walk back, aside to sidestep, turn your shoulders to turn; marching on the spot works too). Simulator only. Details and the research behind it: [Robot + hands](g1_control/docs/robot-hands.md).

Real hands (G1: 192.168.123.210 left, .211 right; out of the box 192.168.11.210; port 6000) need `-Robot`. The page's **Camera control** card makes the hand follow your own hand in front of a webcam, with WiLoR 3D hand reconstruction on the GPU (separate `.venv-tracker` environment; needs your MANO download; non-commercial licences). **Fingertip assist** makes your OK sign or pinch close the robot's thumb onto its index, and your fist fold its thumb across. Details, sources, ranges and the simulator comparison: [hand guide](g1_control/docs/hand.md).

## Ethernet setup for this PC

On review, Windows reported:

| Adapter | IPv4 | Link |
| --- | --- | --- |
| Ethernet — Intel I226-V | `192.168.123.200/24` | Disconnected |
| Ethernet 2 — ASIX USB Ethernet | `169.254.225.240/16` | Disconnected |

The built-in Ethernet adapter already has a suitable address. Connect the G1 to that port and verify the link changes to **Up**. In the UI, choose Live and enter **`192.168.123.200`**, the PC address. Refreshing adapters in Ethernet setup also selects a detected address in the robot subnet.

If using the USB Ethernet adapter instead, configure an unused static IPv4 in `192.168.123.0/24`, for example `192.168.123.222`, with subnet mask `255.255.255.0`. Leave its gateway and DNS blank. Avoid duplicate IPs. Wi-Fi can continue providing Internet access.

The usual G1 internal addresses are `192.168.123.161` (motion computer) and `192.168.123.164` (development computer). **Do not enter either as the PC interface address.** SDK commands use DDS discovery on the selected local adapter rather than an HTTP request to a robot IP. Use a direct cable / isolated robot network with one target G1 on DDS domain 0.

Read-only network checks:

```powershell
Get-NetAdapter
Get-NetIPAddress -AddressFamily IPv4
ping 192.168.123.161
```

Ping proves only IP reachability. A successful **Connect → GetFsmId** response is the app's check that the high-level motion service responds. If it fails, check the selected NIC, link, subnet, Windows Firewall, DDS discovery, and robot mode. Allow `.venv\Scripts\python.exe` to exchange UDP on the trusted robot network; do not disable Windows Firewall globally. No network settings or firewall rules are changed by this app.

**Keep the built-in high-level motion service running.** Debug mode / user control takeover is for low-level joint or policy controllers and can stop the service this app calls. Do not apply instructions from the low-level examples to this high-level panel. No software upload, SSH session, or Python installation on the robot is necessary for this design.

## Operation

1. Power on with the robot on its gantry, following Unitree's procedure. Keep the physical controller available.
2. Start with `-Robot`, choose Live, enter the PC Ethernet IPv4, and Connect.
3. Check the reported mode and the physical setup checks. Arm this console.
4. Follow the Start-up sequence card: Damping Mode, Lock Stand, lower the gantry until both feet are flat, Main Operation Control, then slacken the gantry. Buttons stay disabled outside the modes Unitree's mode diagram allows them from.
5. Use press-and-hold direction buttons. With keyboard focus in the locomotion panel, hold Space plus W/A/S/D for translation or Q/E for rotation.
6. Release the control to request zero velocity. Escape or Stop & disarm requests zero velocity and revokes this browser's control.
7. Use mode and gesture buttons deliberately. Caution dialogs identify transitions that need physical support. Held arm poses may need **Release arm**.

Translation is limited by the server to a total vector magnitude of **0.3 m/s**, rotation to **0.4 rad/s**. These are conservative console limits, not the robot's maximum capabilities. The defaults are 0.15 m/s and 0.20 rad/s.

Commands use a 350 ms `SetVelocity` duration, renewed while held. The server disarms on browser heartbeat loss after 650 ms, and the SDK process has an additional drive watchdog. Browser blur, tab switching, and page closure request stop and disarm. A fresh arm generation and monotonically increasing request sequence reject delayed movement commands. Only one browser can own control at a time. Physical confirmation checkboxes are operator declarations, not sensor checks.

**Stop & disarm is a best-effort zero walking-velocity request, not a hardware emergency stop.** It does not guarantee cancellation of an ongoing posture transition, gesture, or firmware routine, or successful delivery after cable loss. Damping and zero torque are separate modes that can remove balance and cause a fall. Finite command durations and watchdogs require the robot firmware to honor the commands as documented; live behavior still needs commissioning with support and the physical controller.

RPC return code 0 means the service acknowledged a request; it does not prove the movement completed. The event log preserves this distinction. Missing replies and transport errors cause disarming; an explicit refusal by the service (3203–3205) is reported and keeps control. Telemetry is read from G1's `unitree_hg` `rt/lowstate` where available.

## Supported actions and limits

Commands are named as in Unitree's *G1 Remote Control User Manual* (v1.3, June 2025); see the [console guide](g1_control/docs/console-guide.md#names), the UI's Action reference and the [documentation review](g1_control/docs/documentation-review.md). Implemented: Damping Mode, Zero Torque Mode, Lock Stand, Main Operation Control, Squat Mode, Seated Mode, Squat Switch, Lying And Standing, Standing / Keep Stepping, High / Low Stand, Wave Hand, Turn Around And Waves Hand, Handshake, the SDK arm library, movement, turning and stop.

Arm-library actions are enabled only when their numeric IDs appear in `GetActionList()`. Unknown response formats leave the library disabled; the SDK's locomotion gestures remain separately available. A firmware-advertised ID still does not imply every pose allows it.

Run Control, speed modes, offset compensation, the 3-DoF-waist mode and dance packages are listed as unavailable. The app does not guess their command IDs. Firmware version was not provided; robot communication and physical motion have **not** been verified because the Ethernet link was disconnected during development.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s g1_control\tests -t . -v
.\.venv\Scripts\python.exe -m g1_control.tests.dds_smoke
```

The first command covers control ownership, request ordering, finite velocities, heartbeat loss, speed limits, failed acknowledgements, confirmation requirements, advertised arm actions, HTTP origin/token/host checks, the manual's mode order, the connector guards, and simulator mode. It also runs:
* `test_dds_integration`: real DDS between processes on loopback, against a fake simulator peer;
* `test_sim_service`: the simulated motion service on the G1 model: start-up order, standing without the band, walking, gestures, Squat Switch, the policy loader;
* `test_mujoco_sim`: Unitree's MuJoCo G1, including console → start-up sequence → simulated service → relayed live view;
* `test_hand`: the RH56DFTP protocol and ranges, the Modbus client against the firmware's transaction-ID quirk, the hand controller (gating, lease, range refusal, hold, movement store), thumb clearance along every preset's path, and the console driving the hand simulator over TCP.

All three avoid domain 1 and port 8766, so they can run while your simulator is up. The whole suite takes about 50 s; set `$env:G1_SKIP_DDS = '1'` to skip the DDS parts. The smoke test initializes the real SDK process bound exclusively to loopback and makes a read-only FSM query; without a matching service, RPC 3102 is expected.

With the simulator and the console running (robot access disabled), browser QA uses installed Microsoft Edge:

```powershell
.\.venv\Scripts\python.exe -m g1_control.tests.browser_check
```

`python -m g1_control.tests.hand_browser_check` does the same for the hand page against the hand simulator. Both scripts refuse servers with live control enabled. The G1 script resets the simulated robot, walks the start-up sequence through the UI, releases the band, and checks hold-to-walk, the keyboard deadman, release-to-stop, Escape, confirmation cancellation, a gesture, focus loss, heartbeat loss, navigation, mobile overflow, and JavaScript errors. Screenshots are written under `g1_control/docs/`.
