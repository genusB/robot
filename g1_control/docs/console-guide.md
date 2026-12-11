# Using the G1 console

## Start

Simulator (first terminal), then the console (second terminal):

```powershell
.\.venv\Scripts\python.exe -m g1_control.sim.mujoco_g1
.\start-control.ps1            # or: .\.venv\Scripts\python.exe -m g1_control.server --open
```

The console opens at <http://127.0.0.1:8765>. Use `.\start-control.ps1 -Robot` only when you mean to connect to the real G1. If you restart the console, reload the browser tab: each start issues a new control token.

Main Operation Control in the simulator needs Unitree's pre-trained walking policy. Fetch it once (about 0.5 MB):

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym
git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco
```

## Names

Commands use the names and remote buttons of Unitree's *G1 Remote Control User Manual* (v1.3, June 2025). FSM ids are from Unitree's Sport Services page.

| Console button | Remote | SDK call | Allowed from (manual's mode diagram) |
| --- | --- | --- | --- |
| Damping Mode | L2 + B | `SetFsmId(1)` | any mode |
| Zero Torque Mode | L2 + Y | `SetFsmId(0)` | Damping Mode |
| Lock Stand (ready mode) | L2 + ↑ | `SetFsmId(4)` | Damping, Squat or Seated Mode |
| Main Operation Control | R1 + X | `SetFsmId(500)` | Lock Stand |
| Squat Mode / Seated Mode | L2 + ↓ / L2 + ← | `SetFsmId(2)` / `SetFsmId(3)` | Damping, Lock Stand, the other one, Main Operation Control |
| Squat Switch | L2 + A | `SetFsmId(706)` | Main Operation Control (down), Squat Switch (up), Damping (squatting boot) |
| Lying And Standing | L2 + X | `SetFsmId(702)` | Main Operation Control, Damping (lying boot) |
| Standing / Keep Stepping | START / START ×2 | `SetBalanceMode(0/1)` | Main Operation Control |
| Wave Hand / Turn Around And Waves Hand / Handshake | SELECT + Y / X / A | `SetTaskId(0/1/2, 3)` | Main Operation Control |

High Stand / Low Stand (`SetStandHeight`) and the arm library (`ExecuteAction`) have no remote button; they also need Main Operation Control. Buttons are disabled outside their allowed modes and say why on hover; the console also refuses them before sending anything.

## Layout

| Area | What it does |
| --- | --- |
| Top bar | Mode badge (OFFLINE / SIMULATOR / LIVE ROBOT), connection status, **Stop & disarm** (also <kbd>Esc</kbd>) |
| Overview row | Service status, the robot's mode by name (and FSM id), which browser owns control, commanded velocity |
| Start-up sequence | The manual's power-on order as six steps, with the current one highlighted |
| 01 Connection | Environment and address, Connect / Disconnect |
| 02 Enable control | Physical checks (robot only) and **Arm / Disarm** |
| 03 Locomotion | Live simulator view (Simulator mode) or schematic; drive pad; speed sliders |
| 04 Modes & gait | Position modes and recoveries; Standing / Keep Stepping and stand height |
| Gestures & arm actions | The remote's interactive functions and the SDK arm-action library |
| Protection modes | Damping Mode and Zero Torque Mode |
| Command log | Every request with its acknowledgement; acknowledged ≠ completed |
| Ethernet setup / Action reference | Network checklist; every button with its SDK call and allowed modes |
| Dexterous hand (page) | Inspire RH56DFTP: connection, presets, custom poses and movements, state, tactile. See the [hand guide](hand.md) |
| Robot + hands (page) | One simulation of the G1 with both hands and objects: start-up, walking, both hands' presets, handing objects over. Needs `mujoco_g1 --hands`. See [Robot + hands](robot-hands.md) |

## Start-up sequence (the happy path)

As on the robot: it powers on in **Zero Torque Mode**, hanging from the gantry. In the simulator the gantry is the support band.

1. **Connect to simulator**, then **Arm this console** (no physical checks in the simulator). Robot mode shows *Zero Torque Mode*.
2. **Damping Mode** (L2 + B). Motors resist motion; the robot still hangs.
3. **Lock Stand** (L2 + ↑). The legs move into the standing posture within about 4 s. There is no balance yet.
4. **Lower to floor.** The band lowers until both feet are flat on the floor; it still carries about half the weight. On the real robot: lower the gantry.
5. **Main Operation Control** (R1 + X). The robot starts balancing.
6. **Release band.** It now stands on its own. On the real robot: slacken the gantry.
7. **Walk & gestures.** Press and hold an arrow, or focus the drive pad and hold <kbd>Space</kbd> + <kbd>W</kbd>/<kbd>A</kbd>/<kbd>S</kbd>/<kbd>D</kbd> (move) or <kbd>Q</kbd>/<kbd>E</kbd> (turn). Releasing stops. Speeds cap at 0.3 m/s and 0.4 rad/s.

The drive pad shows **NEEDS MAIN OPERATION CONTROL** until step 5. In Main Operation Control:

* **Standing** (default): the robot stops stepping at zero command and stands still, and steps if pushed. **Keep Stepping** keeps it stepping in place.
* **High Stand / Low Stand** change the standing height.
* **Squat Switch** squats down; press it again to stand back up into Main Operation Control.
* **Gestures** start once the robot stands still (it stops walking first). Held poses stay until **Release arm**.

To finish: **Damping Mode**. A standing robot then collapses, as the real one would without the gantry, so attach the band first. **Esc** or **Stop & disarm** sends zero velocity and revokes control at any time. Damping and Zero Torque no longer disarm the console: Damping is the first step of the sequence.

## The simulator view

| Control | Effect |
| --- | --- |
| Drag on the image | Orbit the camera |
| Mouse wheel | Zoom |
| Double-click / **Reset view** | Default camera |
| **Follow** | Keep the camera on the robot (on by default) |
| **▲ Raise / ▼ Lower** | Shorten or lengthen the support band (0.1 m per click) |
| **Lower to floor** | Band length that puts both feet flat on the floor |
| **Release band / Attach band** | Removes the support; re-attaching hangs it from above the robot's current position |
| **Reset robot** | Back to power-on: hanging in the band, Zero Torque Mode. Use it after a fall |
| **Pop out / Dock** | Float the view in the corner so it stays visible while you scroll |

The line under the view shows the real-time factor, the mode, whether the robot is standing still or stepping, the share of its weight on its feet, the band, and the last event. The event also explains refused requests, for example "Main Operation Control cannot be entered from Damping Mode".

## What the simulator does and does not show

The simulator runs Unitree's G1 model in MuJoCo. A *simulated* motion service answers the same requests (`LocoClient`, arm actions) as the robot, so the console uses the same code path as in Live mode. It is not Unitree's firmware:

* **Walking** uses Unitree's pre-trained G1 policy from `unitree_rl_gym`. It was trained on a 12-DoF model; with the arms at the console's rest pose it tracks 0.3 m/s as about 0.34 m/s, and sideways steps come out at about 60 % of the command.
* **Standing** uses a stiff joint stand with an ankle strategy written for this simulator. It handles gestures and pushes of about 0.85 m/s; harder shoves knock it over.
* **Lock Stand, Squat Mode and Seated Mode** move the joints with no balance control, as the manual describes. There is no chair, so Seated Mode needs the band.
* **Postures and gestures** are scripted joint trajectories, not Unitree's motions. Lying And Standing, and Squat Switch from Damping Mode, are not simulated.

Use it to rehearse the start-up order, check what your controller sends and how the console reacts. Don't use it to judge the real robot's gait or stability. Low-level programs (`g1_control.lowlevel_routine`, your own `LowLevelConnector` code) take over the motors whenever they send `rt/lowcmd`; the service resumes 0.25 s after they stop.

## Safety behaviour (all modes)

* Connecting only reads; commands need arming.
* Commands outside the manual's allowed modes are refused before anything is sent.
* Velocity commands last 350 ms and are renewed while you hold a control. Releasing, losing focus, switching tabs or closing the page stops and disarms.
* Missing browser heartbeats (650 ms), failed replies or lost connections disarm the console. A request the robot's service explicitly refuses (codes 3203–3205) is reported and keeps control.
* Stop & disarm requests zero velocity. It is **not** a hardware emergency stop. On the real robot, keep the physical remote at hand.
