"""Test peer that stands in for a simulator on DDS: publishes rt/lowstate, records commands.

It speaks the same topics as unitree_mujoco / unitree_sim_isaaclab, without physics. Runs in its
own process because DDS is a per-process singleton.
"""
import threading

MODE_MACHINE = 5


def run_peer(pipe, profile, rate_hz=200.0):
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from g1_control.connectors import dds
    from g1_control.connectors.crc import lowcmd_crc, lowstate_crc
    from g1_control.connectors.profiles import DdsProfile

    dds.initialize(DdsProfile(**profile))
    lock = threading.Lock()
    record = {"lowcmd_count": 0, "lowcmd_bad_crc": 0, "first_kp": None, "last_kp": None, "last_kd": None,
              "last_q": None, "mode_machines": set(), "run_commands": []}

    def on_lowcmd(msg):
        with lock:
            record["lowcmd_count"] += 1
            record["lowcmd_bad_crc"] += lowcmd_crc(msg) != msg.crc
            kp = [m.kp for m in msg.motor_cmd[:29]]
            record["first_kp"] = record["first_kp"] or kp
            record["last_kp"], record["last_kd"] = kp, [m.kd for m in msg.motor_cmd[:29]]
            record["last_q"] = [m.q for m in msg.motor_cmd[:29]]
            record["mode_machines"].add(msg.mode_machine)

    def on_run_command(msg):
        with lock:
            record["run_commands"].append(msg.data)

    subscribers = [dds.subscribe("rt/lowcmd", LowCmd_, on_lowcmd, 10),
                   dds.subscribe("rt/run_command/cmd", String_, on_run_command, 50)]
    publisher = ChannelPublisher("rt/lowstate", LowState_)
    publisher.Init()
    state = unitree_hg_msg_dds__LowState_()
    state.mode_machine = MODE_MACHINE
    for i, motor in enumerate(state.motor_state[:29]):
        motor.q = 0.01 * i
    pipe.send("ready")
    period = 1.0 / rate_hz
    while True:
        if pipe.poll(period):
            request = pipe.recv()
            if request == "stop":
                break
            with lock:
                summary = dict(record, mode_machines=sorted(record["mode_machines"]))
            pipe.send(summary)
            continue
        state.tick += 1
        state.crc = lowstate_crc(state)
        publisher.Write(state)
    for subscriber in subscribers:
        subscriber.Close()
    pipe.close()
