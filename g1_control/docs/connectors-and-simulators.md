# Connectors and simulators

Reviewed 2026-11-07 against Unitree's G1 developer pages (Basic Motion Routine, Quick Development, DDS Services Interface, Sport Services Interface, Debugging Specification) and the official simulator repositories. The support site renders its articles with JavaScript, which is why earlier plain-HTTP fetches came back empty. This review read them in a real browser.

## The G1 has no TCP command API

`unitree_sdk2` (C++ and Python) wraps **DDS**, which carries RTPS over **UDP** using Cyclone DDS 0.10.x. TCP plays no part in robot control. Two layers run on that transport:

| Layer | Topics / service | Who answers | Notes |
| --- | --- | --- | --- |
| High level | RPC over DDS topics to the built-in motion service (`LocoClient`, `G1ArmActionClient`) | Robot firmware only | Stops working in debug mode. `rt/sportmodestate` (unitree_hg `SportModeState_`: `fsm_id`, `fsm_mode`, `task_id`, `task_time`) after firmware 1.5.1. |
| Upper-limb overlay | `rt/arm_sdk` (`LowCmd_`, slot 29 `q` = blend weight 0–1, slots 12–28 = waist/arms) | Built-in controller | Valid only in locked stance or movement modes. |
| Low level | `rt/lowcmd` → robot, `rt/lowstate` ← robot (unitree_hg, 35 slots, 29 used, CRC32), 500 Hz in official examples | Motor control board | Requires debug mode, or `SwitchToUserCtrl()` + `rt/user_lowcmd` on newer firmware. Bypasses balance. |

Network: the PC uses `192.168.123.x/24` on the robot Ethernet. The motion computer is `.161` and the development computer `.164`. The robot uses DDS domain 0. Unitree states that development on Windows is "currently not supported". The connectors below work on Windows with the workarounds listed.

Documented RPC error codes (now shown in the console log): 3102 request not sent (no matching service), 3103 API not registered, 3104 timeout, 3203 API not implemented, 3204 parameter error, 3205 rejected, among others.

## Connectors in this repository

All connectors live in `g1_control/connectors/` and bind DDS to one explicit local IPv4 address chosen by a **profile**:

| Profile | Domain | Address | Guard |
| --- | --- | --- | --- |
| `robot_profile(pc_ip)` | 0 | This PC's `192.168.123.x` address, which must be assigned, Up, and /24 | Robot `.161`/`.164` addresses are refused. |
| `sim_profile(addr="127.0.0.1", domain=1)` | Any (default 1) | Loopback, or a non-robot network address on this PC | Refuses the `192.168.123.0/24` subnet, and refuses domain 0 on any network interface. |

| Module | Purpose |
| --- | --- |
| `dds.py` | Windows-safe Cyclone config (binds by address, no `/tmp` trace file). One profile per process. `Writer` reports matched readers, so "delivered" is never assumed. |
| `lowlevel.py` | `LowLevelConnector`: `rt/lowstate` in, `rt/lowcmd` out. Publishes nothing until the first command. Echoes `mode_machine`. If commands go stale (default 100 ms) it falls back to damping (kp=0, kd=2), and on close it damps briefly. Rejects non-finite values or gains above conservative limits (kp ≤ 200, kd ≤ 10, \|τ\| ≤ 40). A robot profile needs `allow_robot=True` and a *released* motion service (checked with MotionSwitcher, never released automatically). |
| `crc.py` | Table-driven Unitree CRC32. The SDK's Windows fallback is bit-serial, measured at 0.74 ms (LowCmd) and 1.5 ms (LowState) per message, too slow for 500 Hz. This version measures 0.09 / 0.18 ms and is tested equal to the SDK on random messages. |
| `isaaclab.py` | Velocity for unitree_sim_isaaclab Wholebody tasks: `String_` `"[vx, vy, vyaw, height]"` on `rt/run_command/cmd`. |

Measured on this PC: `rt/lowcmd` holds about 480–490 Hz on Windows. Python 3.10 otherwise sleeps in 15.5 ms steps, which caps a naive loop near 64 Hz. Raising the timer resolution with `timeBeginPeriod(1)` is not enough on Windows 11: for a process without a visible window, the OS stops honouring it after about 2 s. That dropped a background client back to 64 Hz and a background simulator to 0.64× real time. `connectors/timing.py` therefore also opts the process out of power throttling (`SetProcessInformation`), and the simulator loop catches up on missed steps. Unitree's examples run at 500 Hz. For hard-real-time work on hardware, run the controller on Linux or the robot's development computer.

### Browser console: Simulator mode

The console has two environments (the former Demo mode was removed on 2026-11-08):

* **Simulator**: DDS domain 1 (`--sim-domain` to change), loopback by default. Connect succeeds only if `rt/lowstate` arrives within 3 s. The physical checklist is not required. The worker then probes, read-only, for a motion service:
  * **Our MuJoCo launcher answers.** Every control uses the robot's own `LocoClient` / arm RPC path, and the motions play in the live view embedded in the Locomotion card (see [console guide](console-guide.md)).
  * **No service.** Drive commands go to `rt/run_command/cmd`, acknowledged only while a simulator reader is matched, and posture and gesture actions are disabled.
  Either way, velocity returns to zero after 350 ms, like the robot path.
* **Live**: unchanged high-level `LocoClient` path on domain 0.

### Low-level routine (Unitree's Basic Motion Routine)

```powershell
.\.venv\Scripts\python.exe -m g1_control.lowlevel_routine                 # simulator on this PC, domain 1
.\.venv\Scripts\python.exe -m g1_control.lowlevel_routine --domain 0      # e.g. unitree_rl_lab / LeRobot sim2sim
```

The routine ramps every joint to zero, then swings the ankles in PR mode, then in AB mode, then damps. On a real robot it additionally needs `--robot <pc-ip> --i-understand-low-level`, typing `SUSPENDED`, and an inactive built-in motion mode.

## Simulators you can connect to

None of them emulates the built-in high-level motion service. That service is firmware on the robot. The launcher in this repository adds a stand-in for it (below) that walks with Unitree's pre-trained `unitree_rl_gym` policy; it is still not the firmware. What each one offers:

| Simulator | Engine and platform | Interface | Use with this repo |
| --- | --- | --- | --- |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (official) | MuJoCo; C++ (recommended) or Python; Ubuntu install docs | Domain 1 on `lo`. Publishes `rt/lowstate` (unitree_hg when `ROBOT="g1"`), `rt/sportmodestate` (unitree_go type), `rt/wirelesscontroller`, `rt/secondary_imu`. Subscribes `rt/lowcmd`. Elastic band for humanoids (keys 9/8/7). Gamepad emulates the Unitree remote. "Only supports low-level development." | `lowlevel_routine` and your own controllers through `LowLevelConnector`. Console Simulator mode connects and shows telemetry, but nothing consumes velocity. |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (official) | Isaac Lab 2.3 / Isaac Sim 5.1 for training; sim2sim in unitree_mujoco with the C++ `g1_ctrl` | Sim2sim uses domain 0 on loopback. Walk with a gamepad (L2+Up stand, R1+X run policy). | Watch a trained walking policy in MuJoCo, then hand the same controller to the real robot (`g1_ctrl --network eth0`). Training needs Linux and an NVIDIA GPU. |
| [unitree_sim_isaaclab](https://github.com/unitreerobotics/unitree_sim_isaaclab) (official) | Isaac Sim 4.5 / 5.0 / 5.1; Ubuntu 20.04/22.04 or Docker; RTX 3080/3090/4090 tested | "Same DDS topics as the real robot" for G1-29 with Dex1, Dex3 or Inspire hands. Wholebody tasks take velocity on `rt/run_command/cmd`, domain 1. | **Console Simulator mode drives this directly.** Run the sim on an Ubuntu GPU machine and connect from this PC with its LAN address. |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (official) | Isaac Gym training; MuJoCo sim2sim | Sim2sim calls MuJoCo directly with no DDS. `deploy_real` uses DDS low level. | Policy development; not a DDS target. |
| [LeRobot unitree-g1-mujoco](https://huggingface.co/docs/lerobot/en/unitree_g1) (Hugging Face) | MuJoCo; GR00T or Holosoma locomotion controllers | Body over DDS (tested with unitree_sdk2py 1.0.1 and cyclonedds 0.10.2, the versions in `.venv`). Cameras over ZMQ `tcp://127.0.0.1:5555`. | Teleoperation and learning pipelines with a walking G1 in sim. |

**Recommended path:** `unitree_mujoco` for low-level work first, because it is the lightest and nearest to Unitree's own examples. Add `unitree_rl_lab` when you need a walking robot. Use `unitree_sim_isaaclab` to exercise this console's drive controls and hands.

### unitree_mujoco on this Windows PC (installed and verified)

Installed on 2026-11-07: `mujoco==3.17.0` in `.venv`, and `unitree_mujoco` cloned to `unitree_mujoco/` (commit `1eb6642`, 414 MB). Upstream `simulate_python` does not start on Windows, for three reasons:

| Blocker | Cause | Fix in `g1_control/sim/` |
| --- | --- | --- |
| `import unitree_sdk2py.utils.thread` raises `TypeError` | `RecurrentThread` uses Linux `timerfd` through `ctypes.CDLL(None)`. Unitree's own `example/g1/low_level/g1_low_level_example.py` has the same problem on Windows. | `windows_compat.py` provides a deadline-scheduled `RecurrentThread`, used only when the import fails. |
| Cyclone binds to interface `lo` and traces to `/tmp/cdds.LOG` | Linux interface name and path | The launcher initializes DDS through `connectors/dds.py`, which binds by address. |
| `import pygame` at module level | Needed only for a gamepad | Stubbed unless `--joystick` is passed. |

The launcher `g1_control.sim.mujoco_g1` loads Unitree's `config.py` and `unitree_sdk2py_bridge.py` and runs them unchanged, adding a lock around applying `rt/lowcmd` and a rate readout. By default it also starts two additions, each of which can be turned off:

* **Simulated motion service** (`sim/motion_service.py`, `--no-service` disables it). It serves the `sport` and `arm` RPC services with the robot's API ids, so `LocoClient` and `G1ArmActionClient` work unchanged on domain 1. It powers on in Zero Torque Mode (FSM 0), hanging in the band, as the manual describes for the robot.
  * Mode switches follow the G1 manual's diagram (`catalog.ENTRY`): Damping Mode from anywhere, Zero Torque from Damping, Lock Stand (FSM 4) from Damping/Squat/Seated, Main Operation Control (500) from Lock Stand. Others return 3205 with the reason in the status event.
  * Supported: `SetFsmId` 0/1/2/3/4/500/501/706/801/802, `SetStandHeight` low/high, `SetBalanceMode`, `SetVelocity`, `SetTaskId` 0–3, `ExecuteAction` for the 16 SDK catalog ids, and `GetActionList`. Lying And Standing (702) and Squat Switch from Damping are refused as not simulated. 3204 for bad parameters.
  * Lock Stand, Squat Mode and Seated Mode move the joints in 4 s with stiff PD and no balance.
  * Main Operation Control drives the legs with `sim/balance.py`: Unitree's pre-trained G1 policy (`unitree_rl_gym/deploy/pre_train/g1/motion.pt`) for stepping, and a still stand (inverse kinematics for an upright pelvis over the feet, stiff PD, ankle strategy on the centre of mass) when idle, switching as the manual's Standing mode describes. It balances without the band.
  * Gestures are scripted arm trajectories (`sim/motions.py`); they start once the robot stands still. Squat Switch lowers the pelvis to 0.66 m and back.
  * Any `rt/lowcmd` takes over the motors for 0.25 s.
* **Unitree's walking policy, without PyTorch** (`sim/policy.py`). The TorchScript archive holds an LSTM (47 → 64) and an MLP (64 → 32 → 12). A whitelisting unpickler reads only its tensor and module records, so the file cannot run code, and numpy evaluates it (about 50 µs per step). Observation and action conventions are those of `deploy_mujoco.py`. Measured on the 29-DoF model:
  * The policy was trained on a 12-DoF model whose upper body is rigid. With the arms at their zero pose, the 29-DoF model's upper-body centre of mass sits 21 mm ahead of the pelvis (training model: 14.5 mm) and the robot creeps forward at 0.13 m/s at zero command. With the console's rest pose (shoulder pitch 0.05, roll ±0.15, elbow 0.6) it is 14.2 mm: drift 0.008 m/s; 0.3 m/s forward tracks as 0.34, −0.2 as −0.25, 0.2 sideways as 0.12, ±0.4 rad/s yaw as 0.32/−0.38. A fixed yaw offset of 0.085 rad/s cancels the remaining −0.075 rad/s drift.
  * The still stand recovers from shoves of 60–100 N for 0.3 s (up to about 0.85 m/s) by stepping; 120 N knocks it over. The whole controller uses about 1 % of real time.
  * Fetch: `git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym`, then `git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco` (BSD-3-Clause).
* **Live view** (`sim/view_server.py`, `--no-view` disables it). It renders 960×540 JPEG frames at 20 fps off-screen and serves MJPEG plus status and controls on `127.0.0.1:8766`. The console relays these under its own origin, so its content-security policy is unchanged. Control requests need an `X-G1-Sim` header (which forces a CORS preflight the server never approves) and a matching Host header. The real-time factor stays at 1.00 while streaming.

```powershell
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1                     # service + view for the console
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1 --window            # also MuJoCo's own window
.\.venv\Scripts\python.exe -m g1_control.lowlevel_routine                  # second terminal, low level
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1 --no-view --seconds 30 --snapshot sim.png
```

The support band starts at 0.42 m, so the robot's feet are just above the floor. `FLOOR_BAND` (1.3 m) puts both feet flat on the floor with about half the weight still on the band. In MuJoCo's window, key 9 toggles the band, 8 lowers the robot and 7 raises it; the console view has the same controls plus **Lower to floor** and **Reset robot** (back to power-on). Re-attaching the band hangs it from above the robot's current position.

Measured against the G1 29-DoF model, hanging from the band, using the official example gains:

| Check | Result |
| --- | --- |
| Real-time factor | 1.00 (5 ms physics step) |
| `rt/lowcmd` applied by the simulator | ~485–490 messages/s; the routine's 4,655 of 4,655 were applied |
| Ramp to zero posture | Legs within 0.003 rad, arms within 0.046 rad (gravity sag at kp 40) |
| Ankle pitch sine, 0.4 rad at 0.5 Hz | 0.034 rad RMS tracking error |
| Commands stopped | Damping took over: a raised arm went from −1.08 to 0.15 rad within 2 s |
| Console Simulator mode | Connects to the simulated motion service; stand, hands up, wave, heart, walking, turning, squat, low stand, sit and damping all play in the embedded view |
| Same, with `--no-service` | Live telemetry; drive pad disabled ("NO VELOCITY INPUT") because nothing reads `rt/run_command/cmd` |

Quirks of the upstream bridge that a controller must not rely on in simulation:
* `LowState_.tick` stays 0, and `LowState_.crc` is not set.
* `imu_state.rpy` is left empty. The connectors derive roll, pitch and yaw from the quaternion when `rpy` is all zeros.
* `mode_pr` is ignored, so the ankle and waist are always simulated as pitch/roll joints, and AB-mode commands land on the PR joints.
* `mode_machine` reads 0.
* Each motor torque is `tau + kp·(q − q_meas) + kd·(dq − dq_meas)`, recomputed only when an `rt/lowcmd` arrives.

### Other ways to run a simulator from this PC

* **Separate Ubuntu machine** (required for Isaac Sim): keep it off the robot network, keep the sim on domain 1, and in Simulator mode enter this PC's address on that network. Allow the venv's `python.exe` through Windows Firewall for UDP on that network. Not tested here.
* **WSL2**: DDS discovery between Windows and a NAT-mode WSL2 VM generally fails. Run the sim and its client in the same OS, or try WSL mirrored networking. Not tested here.

## Test coverage

| Check | What it proves |
| --- | --- |
| `tests/test_connectors.py` | CRC equals the SDK. Profile guards. Command validation. Stale command becomes damping. Isaac Lab encoding. Simulator mode in the controller: capabilities, no checklist, robot-only actions refused, lost state disconnects. |
| `tests/test_dds_integration.py` | Real Cyclone DDS between processes on Windows loopback, against `fake_sim_peer.py`, which publishes `rt/lowstate` like a simulator: the simulator backend reads state and sends velocity, then zero. Another domain is not found. `LowLevelConnector` echoes `mode_machine`, sends valid CRCs, holds over 120 Hz in the test, and ends in damping. |
| `tests/test_sim_service.py` | The simulated motion service on the G1 model, in-process: powers on in Zero Torque Mode and refuses out-of-order switches (3205) and bad parameters (3204); after Damping → Lock Stand → floor → Main Operation Control it stands with the band released, walks over 0.6 m in 3 s at 0.3 m/s and comes back to a still stand; hands-up reaches −2.5 rad; Squat Switch goes down and back up; Damping on the floor collapses; `rt/lowcmd` takes over. The policy loader refuses a pickle that names a non-whitelisted global. Skipped without `unitree_rl_gym`. |
| `tests/test_mujoco_sim.py` | The real `unitree_mujoco` G1 launcher, on domain 13. A commanded knee angle of 0.8 rad is reached within 0.05 rad and damping releases it. End to end: the console controller finds the simulated service in Zero Torque Mode, is refused Main Operation Control out of order, walks the start-up sequence (with the band lowered and released through the view's control API), runs hands-up and walks while renewing its lease. The console relays a JPEG stream and status, forwards camera and band control, and refuses a direct control request without its header (403). Skipped if `mujoco` or the checkout is missing. |

Not verified: unitree_sim_isaaclab (needs Ubuntu and an RTX GPU), real hardware, `rt/sportmodestate` on the robot, and the Isaac Lab velocity sign convention, which is inferred from its keyboard script. Confirm direction in that sim before relying on it.
