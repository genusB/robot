"""Unitree CRC32 for unitree_hg LowCmd_ / LowState_, table driven.

The SDK uses a C library on Linux. On Windows it falls back to a bit-serial loop, measured on this
PC at ~0.74 ms per LowCmd_ and ~1.5 ms per LowState_; that cannot keep up with 500 Hz in each
direction. The algorithm is CRC-32/MPEG-2 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, no
final XOR) over the little-endian 32-bit words of the packed message, each word fed MSB first,
excluding the trailing crc word. tests/test_connectors.py checks equality with the SDK.
"""
import struct

_POLY = 0x04C11DB7
_MASK = 0xFFFFFFFF

# Same layouts as unitree_sdk2py.utils.crc (4-byte aligned, little-endian).
_LOWCMD = struct.Struct("<2B2x" + "B3x5fI" * 35 + "5I")              # 1004 bytes
_LOWSTATE = struct.Struct("<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * 35 + "40B5I")  # 2092 bytes


def _table():
    table = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ _POLY) & _MASK if c & 0x80000000 else (c << 1) & _MASK
        table.append(c)
    return table


_TABLE = _table()


def crc32(packed):
    words = len(packed) // 4 - 1
    data = struct.pack(f">{words}I", *struct.unpack_from(f"<{words}I", packed))
    crc, table = _MASK, _TABLE
    for byte in data:
        crc = ((crc << 8) & _MASK) ^ table[(crc >> 24) ^ byte]
    return crc


def lowcmd_crc(cmd):
    values = [cmd.mode_pr, cmd.mode_machine]
    for m in cmd.motor_cmd:
        values += (m.mode, m.q, m.dq, m.tau, m.kp, m.kd, m.reserve)
    values += cmd.reserve
    values.append(cmd.crc)
    return crc32(_LOWCMD.pack(*values))


def lowstate_crc(state):
    imu = state.imu_state
    values = [*state.version, state.mode_pr, state.mode_machine, state.tick,
              *imu.quaternion, *imu.gyroscope, *imu.accelerometer, *imu.rpy, imu.temperature]
    for m in state.motor_state:
        values += (m.mode, m.q, m.dq, m.ddq, m.tau_est, *m.temperature, m.vol, *m.sensor, m.motorstate, *m.reserve)
    values += state.wireless_remote
    values += state.reserve
    values.append(state.crc)
    return crc32(_LOWSTATE.pack(*values))
