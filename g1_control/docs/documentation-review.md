# Documentation review: G1 EDU high-level control over Ethernet

Reviewed for the user's G1 EDU and the existing Windows/Python 3.10 environment. Firmware version is unknown. SDK checkout: `814556d15970dd2ecf1c9984e845ca02ab07e206`.

## Command path

```text
Browser on this PC
    → HTTP on 127.0.0.1:8765 (local service only)
    → local Python SDK worker process
    → Cyclone DDS, domain 0, bound to this PC's robot Ethernet IPv4
    → robot's built-in "sport" service (G1 LocoClient)
    → firmware validates and executes the high-level request
```

The app runs on the PC. The G1's existing motion service receives SDK commands. SSH and deployment to the development computer are unnecessary for this approach. The PC and robot need a working link on the same robot subnet and DDS UDP discovery/data exchange. The app binds DDS explicitly rather than allowing Wi-Fi to be selected automatically.

Unitree's official [CycloneDDS and Unitree SDK networking guide](https://github.com/unitreerobotics/xr_teleoperate/wiki/CycloneDDS-and-UnitreeSDK-%28en%29) describes the G1 network and identifies the usual motion/development computer addresses as `192.168.123.161/24` and `192.168.123.164/24`. An external PC uses an unused address in that subnet.

This PC already had `192.168.123.200/24` on the Intel Ethernet adapter when inspected. Both wired adapters reported Disconnected. The ASIX USB adapter had a link-local address. Correct the link first; retain `.200` if using the Intel adapter. Network settings are read only in this app.

## Source availability and evidence

The requested [basic_motion_routine article](https://support.unitree.com/home/en/G1_developer/basic_motion_routine) returned no readable body to the web tool, and direct requests returned HTTP 567. Consequently, this implementation does **not** claim that the entire linked article was verified or that every controller operation has been reproduced.

**Update 2026-11-07:** The support site renders articles with JavaScript. Read in a browser, the Basic Motion Routine is a *low-level* example (`rt/lowcmd` / `rt/lowstate`, ankle PR/AB modes), now ported as `g1_control.lowlevel_routine`. The Sport Services page now documents FSM 4 (Lock Standing), 1001, 501, 801/802, `SetSpeedMode` values, Mimic dances (`SetFsmId(550…)`), User Development Mode (`rt/user_lowcmd`) and `rt/sportmodestate`. See [connectors and simulators](connectors-and-simulators.md); the unavailable-function notes were updated to match.

**Update 2026-11-08:** The [G1 Remote Control User Manual](https://marketing.unitree.com/article/en/G1/Remote_Control.html) (v1.3, June 6, 2025) was read from its page images. It defines Zero Torque Mode, Damping Mode, Ready Mode (Lock Stand, L2 + ↑), Squat / Seated Mode, Main Operation Control (R1 + X) with Standing / Keep Stepping, Squat Switch (L2 + A), Lying And Standing (L2 + X), and the boot order Damping → Lock Stand → Main Operation Control. Console commands now use these names, FSM 4 (Lock Standing on the Sport Services page) is wired as Lock Stand, and the console refuses mode switches the manual's diagram does not show. See the [console guide](console-guide.md#names).

Official sources that were accessible:

- [Python SDK repository](https://github.com/unitreerobotics/unitree_sdk2_python), read directly from the installed checkout.
- [G1 locomotion client](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/loco/g1_loco_client.py) and [G1 high-level example](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/example/g1/high_level/g1_loco_client_example.py).
- [G1 arm action client](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/arm/g1_arm_action_client.py) and its example.
- [Official controller manual](https://marketing.unitree.com/article/en/G1/Remote_Control.html), linked from Unitree's [G1 app/manual page](https://www.unitree.com/mobile/app/g1/). The web version consists of images; those image pages were not readable through the text tool.
- [Official controller quick guide, English on page 2](https://oss-global-cdn.unitree.com/static/5014b2b84df94951b1e2197081e02822.pdf), whose text identifies posture, locomotion, gestures, and firmware action-package categories. Its shortcut graphics were not extracted, so no keyboard/button-combination equivalence is claimed.
- [Official C++ locomotion client](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/loco/g1_loco_client.hpp) clarifies balanced standing (`SetBalanceMode(0)`) versus continuous gait (`SetBalanceMode(1)`). It is a different source/version from the installed Python package and was not used to invent missing Python FSM mappings.

## Verified mapping implemented

| UI intent | Checked SDK primitive / value | Important detail |
| --- | --- | --- |
| Forward/back, strafe, rotate | `SetVelocity(vx, vy, omega, 0.35)` | +vx forward, +vy left, +omega left yaw; console limits apply |
| Stop walking | `SetVelocity(0, 0, 0, 0.35)` | Does not guarantee aborting a firmware action |
| Main Operation Control (R1 + X) | `SetFsmId(500)` | Python `Start()`; entered from Lock Stand |
| Lock Stand (L2 + ↑) | `SetFsmId(4)` | Ready mode, no balance; from Damping / Squat / Seated Mode |
| Squat Switch (L2 + A) | `SetFsmId(706)` | Both Python transition methods send 706; state dependent |
| Lying And Standing (L2 + X) | `SetFsmId(702)` | Example requires face-up robot and hard, flat, rough ground |
| Squat Mode / Seated Mode (L2 + ↓ / ←) | `SetFsmId(2)` / `SetFsmId(3)` | No balance; support required |
| Damping Mode (L2 + B) | `SetFsmId(1)` | Removes balance; confirms (except from Zero Torque), keeps control armed |
| Zero Torque Mode (L2 + Y) | `SetFsmId(0)` | From Damping Mode only; confirms |
| High stand | `SetStandHeight(4294967295)` | SDK high-stand sentinel, not a height in meters |
| Low stand | `SetStandHeight(0)` | SDK low-stand sentinel |
| Balanced standing | `SetBalanceMode(0)` | Distinct from locked standing/ready pose |
| Continuous stepping | `SetBalanceMode(1)` | Verified in official C++ wrapper |
| Wave without turning / with turn | `SetTaskId(0)` / `SetTaskId(1)` | SDK locomotion gestures |
| Offer / finish handshake | `SetTaskId(2)` / `SetTaskId(3)` | Explicit stages; no hidden delayed command |
| Arm library | `G1ArmActionClient.ExecuteAction(id)` | Requires ID from `GetActionList()` |

The SDK convenience wrappers often discard the return values from their primitive calls. The adapter calls the checked primitives above so a Python `None` return is never mistaken for a successful robot acknowledgement.

The arm library includes release arm (99), two-hand/left/right kiss (11/12/13), hands up (15), clap (17), high five (18), hug (19), heart/right heart (20/21), reject (22), right hand up (23), x-ray (24), face wave (25), high wave (26), and shake hand (27). These are SDK catalog entries, not a claim that the user's firmware currently advertises each one.

## Functions intentionally unavailable pending firmware documentation

- Dance, kung fu, dance 1–3, roll-up, Jeet Kune Do, and twist are firmware/action-package dependent. No verified mapping exists in the installed Python client.
- Climb, waist-mode switching, lean, and trim have no verified API mapping in this checkout.
- `SetSpeedMode(int)` exists, but its numeric meanings are not explained here. Velocity limits in the UI are app limits, not a claim to switch the controller's high/low speed mode.
- Debug/user control takeover belongs to low-level control. This UI uses the running built-in motion service and does not publish motor commands.
- Newer guide entries such as flex-left/right/both lack verified matching IDs in this Python catalog.

Read-only `GetFsmId()` and arm discovery establish service reachability, not mechanical readiness or completion. Initial live commissioning still needs the robot's firmware version, a physically prepared robot, an active Ethernet link, and observation of the result.
