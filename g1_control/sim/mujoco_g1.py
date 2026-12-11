"""Run Unitree's unitree_mujoco Python simulator for the G1 on Windows.

Upstream simulate_python assumes Linux: the SDK's RecurrentThread needs timerfd, the stock Cyclone
config binds by interface name "lo" and traces to /tmp, and the bridge imports pygame even without
a gamepad. This launcher supplies Windows stand-ins (sim/windows_compat.py) and runs the upstream
bridge unchanged: rt/lowstate (unitree_hg) and rt/sportmodestate out, rt/lowcmd in.

On top of that it adds, both optional:
* a simulated motion service (motion_service.py) answering the robot's LocoClient and arm RPCs, so
  the console's mode, gesture and drive buttons work in the simulator. Main Operation Control
  balances and walks with Unitree's pre-trained G1 policy from unitree_rl_gym (balance.py):
      git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym
      git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco
* a live view for the browser console (view_server.py, MJPEG on 127.0.0.1:8766).

The robot starts as after power-on: Zero Torque Mode, hanging in the support band like a gantry.
Start-up as in Unitree's manual: Damping Mode, Lock Stand, lower until the feet are on the floor
(band length FLOOR_BAND), Main Operation Control, then release the band.

    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1              # view in the console
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --hands      # with two RH56DFTP hands + objects
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --window     # also MuJoCo's own window
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --no-view --seconds 30

--hands (g1_hands.py, objects.py) replaces the rubber hands with two Inspire RH56DFTP hands, each
with its own simulated Modbus TCP interface (right 127.0.0.1:6000, left 127.0.0.1:6001), and adds a
table and objects. The console's Robot + hands page drives all of it.

The elastic band holds the G1 by the torso like a suspension frame. In MuJoCo's window: 9 toggles
it, 8 lowers the robot, 7 raises it; the console has the same controls plus Reset robot. The upstream bridge applies
tau + kp*(q - q_meas) + kd*(dq - dq_meas) per motor; it ignores mode_pr and the CRC, and fills the
IMU quaternion but not rpy.
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..connectors import dds, sim_profile
from ..connectors.profiles import SIM_DOMAIN
from . import windows_compat

PROJECT = Path(__file__).resolve().parents[2]
KEY_7, KEY_8, KEY_9 = 55, 56, 57  # GLFW key codes for the digit keys
VIEW_PORT = 8766
HOVER_BAND = 0.42  # band length that holds the standing G1 with its feet just above the floor
FLOOR_BAND = 1.3   # feet flat on the floor, about half the weight still on the band


VIEWS = {  # camera presets of the browser view
    "robot": {"body": "pelvis", "azimuth": 150, "elevation": -10, "distance": 2.6, "min_z": 0.5},
    "hands": {"body": "torso_link", "azimuth": 160, "elevation": -22, "distance": 1.1, "min_z": 0.3},
    "front": {"body": "pelvis", "azimuth": 180, "elevation": -8, "distance": 2.2, "min_z": 0.5},
    "table": {"body": "table", "azimuth": 205, "elevation": -32, "distance": 1.9, "min_z": 0.5},
}


def physics_step(mujoco, model, data, band, torso, service, dt, extras=()):
    """One simulation step: motion service targets, support band force, hands and objects, then MuJoCo."""
    if service is not None:
        service.step(dt)
    data.xfrc_applied[torso, :3] = band.Advance(data.qpos[:3], data.qvel[:3]) if band.enable else 0.0
    for step in extras:
        step(dt)
    mujoco.mj_step(model, data)


def start_hands(model, data, drivers, host="127.0.0.1", ports=None):
    """Hand emulators and their Modbus servers, plus the objects. Returns (hands, objects)."""
    from . import g1_hands
    from .inspire_hand import HandEmulator, serve_modbus
    from .objects import Objects
    ports = ports or g1_hands.HAND_PORTS
    hands = {side: HandEmulator(model, data, drivers[side], side) for side in g1_hands.SIDES}
    for side, emulator in hands.items():
        try:
            serve_modbus(emulator, host, ports[side])
        except OSError as exc:
            raise SystemExit(f"Cannot serve the {side} hand on {host}:{ports[side]} ({exc}). "
                             "Is the stand-alone hand simulator (g1_control.sim.inspire_hand) still running?")
    objects = Objects(model, data, hands=tuple(hands), grips={side: (lambda h=h: h.forces) for side, h in hands.items()})
    return hands, objects


def load_upstream(repo, scene, domain, address, joystick, band, dt):
    simulate_python = repo / "simulate_python"
    scene_path = repo / "unitree_robots" / "g1" / scene
    if not scene_path.is_file():
        raise SystemExit(f"Scene not found: {scene_path}. Clone https://github.com/unitreerobotics/unitree_mujoco into {repo}.")
    replaced = windows_compat.install(need_pygame=joystick)
    sys.path.insert(0, str(simulate_python))
    import config  # upstream simulate_python/config.py; the bridge reads it at import time
    config.ROBOT, config.ROBOT_SCENE, config.DOMAIN_ID, config.INTERFACE = "g1", str(scene_path), domain, address
    config.USE_JOYSTICK, config.ENABLE_ELASTIC_BAND, config.PRINT_SCENE_INFORMATION, config.SIMULATE_DT = int(joystick), band, False, dt
    import unitree_sdk2py_bridge
    return config, unitree_sdk2py_bridge, replaced


def main(argv=None):
    parser = argparse.ArgumentParser(description="unitree_mujoco G1 simulator, Windows launcher")
    parser.add_argument("--repo", type=Path, default=PROJECT / "unitree_mujoco", help="unitree_mujoco checkout")
    parser.add_argument("--scene", default="scene_29dof.xml", help="Scene in unitree_robots/g1 (scene_29dof.xml or scene_23dof.xml)")
    parser.add_argument("--domain", type=int, default=SIM_DOMAIN)
    parser.add_argument("--address", default="127.0.0.1", help="DDS bind address (loopback by default)")
    parser.add_argument("--window", action="store_true", help="Also open MuJoCo's own viewer window")
    parser.add_argument("--no-view", action="store_true", help="Do not serve the live view to the browser console")
    parser.add_argument("--view-port", type=int, default=VIEW_PORT, help="Port of the live view on 127.0.0.1")
    parser.add_argument("--no-service", action="store_true", help="Do not run the simulated motion service (low-level only, like upstream)")
    parser.add_argument("--band-length", type=float, default=HOVER_BAND, help="Initial support band length (0 = hang high)")
    parser.add_argument("--policy", type=Path, default=None, help="unitree_rl_gym G1 policy (deploy/pre_train/g1/motion.pt)")
    parser.add_argument("--seconds", type=float, default=0, help="Stop after this many seconds (0 = run until stopped)")
    parser.add_argument("--no-band", action="store_true", help="Start with the elastic band released (robot falls)")
    parser.add_argument("--joystick", action="store_true", help="Emulate the Unitree remote with a gamepad (needs pygame)")
    parser.add_argument("--dt", type=float, default=0.005, help="Physics step in seconds (upstream default 0.005)")
    parser.add_argument("--snapshot", type=Path, help="Save a PNG of the final frame (offscreen render)")
    parser.add_argument("--hands", action="store_true",
                        help="Two Inspire RH56DFTP hands (Modbus TCP right 6000, left 6001) and objects; needs xr_teleoperate/assets/inspire_hand")
    parser.add_argument("--hand-ports", default="6000,6001", help="Modbus TCP ports of the right and left hand with --hands")
    args = parser.parse_args(argv)

    windows_compat.raise_timer_resolution()
    profile = sim_profile(args.address, args.domain)
    config, upstream, replaced = load_upstream(args.repo, args.scene, args.domain, args.address,
                                               args.joystick, not args.no_band, args.dt)
    import mujoco

    hands, objects = {}, None
    if args.hands:
        if "29" not in args.scene:
            raise SystemExit("--hands needs the 29-DoF scene (the hands mount on the wrist yaw links).")
        from . import g1_hands
        model, drivers = g1_hands.build(config.ROBOT_SCENE)
    else:
        model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
    data = mujoco.MjData(model)
    model.opt.timestep = args.dt
    if args.hands:
        right, left = (int(p) for p in args.hand_ports.split(","))
        hands, objects = start_hands(model, data, drivers, ports={"right": right, "left": left})
    extras = [hand.step for hand in hands.values()] + ([lambda dt: objects.step()] if objects else [])
    band = upstream.ElasticBand()
    band.enable, band.length = not args.no_band, args.band_length
    torso = model.body("torso_link").id
    lock = threading.Lock()
    stats = {"lowcmd": 0}

    dds.initialize(profile)  # Windows-safe Cyclone config; the bridge's channels reuse it
    bridge = upstream.UnitreeSdk2Bridge(model, data)
    service = None
    if not args.no_service:
        from .motion_service import SimMotionService
        balance = None
        if args.policy:
            from .balance import Balance
            balance = Balance(model, data, policy_path=args.policy)
        rest = None
        if args.hands:
            from . import g1_hands
            rest = g1_hands.arms_rest()
        service = SimMotionService(model, data, band, balance=balance, arms_rest=rest, physics_lock=lock)
        service.start_servers()
        if service.balance_error:
            print("Main Operation Control is unavailable: Unitree's walking policy was not found "
                  f"({service.balance_error}). Fetch it with:\n"
                  "  git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_rl_gym\n"
                  "  git -C unitree_rl_gym sparse-checkout set deploy/pre_train/g1 deploy/deploy_mujoco", flush=True)
    initial = (data.qpos.copy(), data.qvel.copy(), band.point.copy(), band.length)

    def reset_robot():
        """Back to power-on: hanging in the band, Zero Torque Mode."""
        with lock:
            mujoco.mj_resetData(model, data)
            data.qpos[:], data.qvel[:] = initial[0], initial[1]
            band.point, band.length, band.enable = initial[2].copy(), initial[3], True
            for hand in hands.values():
                hand.reset()
            if objects is not None:
                objects.reset()
            mujoco.mj_forward(model, data)
            if service is not None:
                service.reset()
    original_handler = bridge.LowCmdHandler

    def on_lowcmd(msg):
        stats["lowcmd"] += 1
        if service is not None:
            service.note_lowcmd()
        with lock:
            original_handler(msg)

    bridge.low_cmd_suber.Close()
    bridge.low_cmd_suber = dds.subscribe(upstream.TOPIC_LOWCMD, upstream.LowCmd_, on_lowcmd, 10)
    if service is not None:  # rt/arm_sdk: upper-body targets blended into the motion service (motion_service.py)
        from .motion_service import ARM_SDK_TOPIC
        bridge.arm_sdk_suber = dds.subscribe(ARM_SDK_TOPIC, upstream.LowCmd_, service.note_arm_sdk, 1)
    if args.joystick:
        bridge.SetupJoystick(device_id=config.JOYSTICK_DEVICE, js_type=config.JOYSTICK_TYPE)

    view = None
    if not args.no_view:
        from .view_server import SimView
        extra = {}
        if args.hands:
            def place_objects(request):
                with lock:
                    objects.control(request)
                if not objects.table_on and view.preset == "table":
                    view.use_preset("robot")         # the table was put away: look at the robot again

            def hands_status():
                ports = {"right": right, "left": left}
                with lock:
                    return {"hands": {side: dict(hand.status(), port=ports[side]) for side, hand in hands.items()},
                            "objects": objects.status()}
            extra = {"controls": {"objects": place_objects}, "presets": VIEWS, "extra_status": hands_status}
        view = SimView(model, data, lock, band, service, reset=reset_robot, floor_band=FLOOR_BAND, **extra)
        if args.hands:
            choose = view.use_preset

            def use_preset(name):
                if name == "table" and not objects.table_on:
                    raise ValueError("Set the table first.")
                choose(name)
            view.use_preset = use_preset
            plain_reset = view.reset

            def reset_all():
                plain_reset()
                view.use_preset("robot")
            view.reset = reset_all
        view.serve(args.view_port)

    def on_key(key):
        if key == KEY_7:
            band.length -= 0.1
        elif key == KEY_8:
            band.length += 0.1
        elif key == KEY_9:
            if not band.enable:  # hang it from above where the robot is now
                band.point = np.array([data.qpos[0], data.qpos[1], band.point[2]])
            band.enable = not band.enable

    viewer = None
    if args.window:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data, key_callback=on_key)

    info = [f"band {'on' if band.enable else 'off'} {band.length:.2f} m",
            "motion service on" if service else "low-level only",
            f"view http://127.0.0.1:{args.view_port}" if view else "no browser view"]
    if hands:
        info.append(f"RH56DFTP hands: right Modbus 127.0.0.1:{right}, left 127.0.0.1:{left}; objects")
    if replaced:
        info.append("stand-ins: " + ", ".join(replaced))
    print(f"G1 MuJoCo simulator on {profile.describe()} · scene {args.scene} · " + " · ".join(info), flush=True)
    start = last_report = last_sync = time.perf_counter()
    last_count, last_time, next_step = 0, 0.0, start
    try:
        while viewer is None or viewer.is_running():
            now = time.perf_counter()
            if args.seconds and now - start >= args.seconds:
                break
            # Fixed time step with catch-up: an oversleep is made up with extra steps (at most
            # 10 per pass), so simulated time keeps pace with real time.
            for _ in range(min(10, max(1, int((now - next_step) / args.dt) + 1))):
                with lock:
                    physics_step(mujoco, model, data, band, torso, service, args.dt, extras)
                next_step += args.dt
            if now - next_step > 0.1:  # Hopelessly behind (e.g. machine suspended): resynchronise.
                next_step = now
            if viewer is not None and now - last_sync >= 0.02:
                with lock:
                    viewer.sync()
                last_sync = now
            if now - last_report >= 2.0:
                rate = (stats["lowcmd"] - last_count) / (now - last_report)
                realtime = (data.time - last_time) / (now - last_report)
                if view is not None:
                    view.realtime, view.stats["lowcmd_rate"] = realtime, round(rate)
                state = f" FSM {service.fsm}" if service else ""
                print(f"t={data.time:6.1f}s sim/real={realtime:.2f} pelvis z={data.qpos[2]:.2f} m "
                      f"rt/lowcmd {rate:.0f}/s band {'on' if band.enable else 'off'}{state}", flush=True)
                last_report, last_count, last_time = now, stats["lowcmd"], data.time
            time.sleep(max(0.0, next_step - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        if args.snapshot:
            renderer = mujoco.Renderer(model, 480, 640)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = data.qpos[:3]
            camera.distance, camera.azimuth, camera.elevation = 2.6, 150, -12
            renderer.update_scene(data, camera)
            import cv2
            cv2.imwrite(str(args.snapshot), renderer.render()[:, :, ::-1])  # RGB -> BGR
            print(f"Saved {args.snapshot}")
        if viewer is not None:
            viewer.close()
        print(f"Simulator stopped after {data.time:.1f} s of simulated time; {stats['lowcmd']} rt/lowcmd messages applied.", flush=True)
        os._exit(0)  # The bridge's publisher threads are daemon loops without a stop hook.


if __name__ == "__main__":
    main()
