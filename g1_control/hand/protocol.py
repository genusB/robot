"""Inspire RH56DFTP dexterous hand: register map, allowed ranges and unit conversions.

Source: Inspire-Robots "RH56DFTP Dexterous Hand User Manual" V1.0.0 (Dec 2024), section 2.6, plus
Unitree's G1 "Inspire FTP dexterous hand" page and the inspire_hand_sdk it links to for how the
registers are addressed over Modbus TCP:

* A register group is read or written at the manual's start address, one 16-bit Modbus register per
  2-byte value (e.g. write 6 registers at 1486 for ANGLE_SET(0..5)).
* One-byte values (ERROR, STATUS, TEMP) come two per register, high byte first, as the SDK unpacks
  them. This byte order is not stated in the manual.
* Tactile cells are 16-bit registers, 0..4095 (big-endian on the wire, as Modbus registers are).

Defaults: Modbus TCP port 6000; IP 192.168.11.210 out of the box, 192.168.123.210 (left) and
192.168.123.211 (right) when fitted to a Unitree G1.
"""
from dataclasses import dataclass

PORT = 6000
FACTORY_IP = "192.168.11.210"
G1_IPS = {"left": "192.168.123.210", "right": "192.168.123.211"}

# Degree-of-freedom order used by every 6-value register group (manual 2.6.11, Unitree IDL).
DOFS = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotation")
DOF_LABELS = ("Little", "Ring", "Middle", "Index", "Thumb bend", "Thumb rotation")
# Physical angle range for ANGLE 0..1000 (manual 2.6.11). 1000 is the large angle: fingers straight,
# thumb straight, thumb rotated out beside the palm. 0 bends the finger / turns the thumb across.
ANGLE_DEGREES = ((20, 176), (20, 176), (20, 176), (20, 176), (-13, 70), (90, 165))

# Holding-register start addresses (manual 2.6 table).
HAND_ID, REDU_RATIO, CLEAR_ERROR, SAVE, RESET_PARA, GESTURE_FORCE_CLB = 1000, 1002, 1004, 1005, 1006, 1009
DEFAULT_SPEED_SET, DEFAULT_FORCE_SET = 1032, 1044
POS_SET, ANGLE_SET, FORCE_SET, SPEED_SET = 1474, 1486, 1498, 1522
POS_ACT, ANGLE_ACT, FORCE_ACT, CURRENT = 1534, 1546, 1582, 1594
ERROR, STATUS, TEMP = 1606, 1612, 1618
IP_PART1 = 1700


@dataclass(frozen=True)
class Group:
    name: str
    address: int
    count: int          # values
    low: int
    high: int
    writable: bool
    unit: str = ""
    allow_skip: bool = False   # -1 = "this DOF takes no action" (ANGLE_SET, POS_SET)
    byte_values: bool = False  # one byte per value, two values per register

    @property
    def registers(self):
        return (self.count + 1) // 2 if self.byte_values else self.count

    def check(self, values):
        """Validate a full 6-value command. Returns a list of ints or raises ValueError."""
        if not isinstance(values, (list, tuple)) or len(values) != self.count:
            raise ValueError(f"{self.name} needs {self.count} values.")
        checked = []
        for dof, value in zip(DOF_LABELS, values):
            if type(value) is not int:
                raise ValueError(f"{self.name} {dof}: {value!r} is not an integer.")
            if not (self.low <= value <= self.high or (self.allow_skip and value == -1)):
                allowed = f"{self.low}..{self.high}" + (" or -1 (no action)" if self.allow_skip else "")
                raise ValueError(f"{self.name} {dof}: {value} is outside {allowed}.")
            checked.append(value)
        return checked


GROUPS = {g.name: g for g in (
    Group("ANGLE_SET", ANGLE_SET, 6, 0, 1000, True, "0 bent .. 1000 open", allow_skip=True),
    Group("FORCE_SET", FORCE_SET, 6, 0, 3000, True, "g at the fingertip"),
    Group("SPEED_SET", SPEED_SET, 6, 0, 1000, True, "1000 = full stroke in 0.6 s"),
    Group("POS_SET", POS_SET, 6, 0, 2000, True, "actuator stroke, 0 open .. 2000 bent", allow_skip=True),
    Group("DEFAULT_SPEED_SET", DEFAULT_SPEED_SET, 6, 0, 1000, True),
    Group("DEFAULT_FORCE_SET", DEFAULT_FORCE_SET, 6, 0, 3000, True, "g"),
    Group("POS_ACT", POS_ACT, 6, 0, 2000, False),
    Group("ANGLE_ACT", ANGLE_ACT, 6, 0, 1000, False),
    Group("FORCE_ACT", FORCE_ACT, 6, -4000, 4000, False, "g"),
    Group("CURRENT", CURRENT, 6, 0, 2000, False, "mA"),
    Group("ERROR", ERROR, 6, 0, 255, False, byte_values=True),
    Group("STATUS", STATUS, 6, 0, 255, False, byte_values=True),
    Group("TEMP", TEMP, 6, 0, 100, False, "°C", byte_values=True),
)}

ERROR_BITS = ("locked rotor", "over temperature", "overcurrent", "motor abnormal", "communication")
# STATUS meanings are not in the DFTP manual; these come from Inspire's SDK (inspire_hand_defaut.py).
STATUS_TEXT = {0: "releasing", 1: "grasping", 2: "at position", 3: "force limit reached",
               5: "current protection", 6: "actuator stalled", 7: "actuator fault", 255: "error"}

# Tactile pads (manual 2.6.20): (name, start address, rows, columns). 2 bytes per cell.
TACTILE = (
    ("little_tip", 3000, 3, 3), ("little_nail", 3018, 12, 8), ("little_pad", 3210, 10, 8),
    ("ring_tip", 3370, 3, 3), ("ring_nail", 3388, 12, 8), ("ring_pad", 3580, 10, 8),
    ("middle_tip", 3740, 3, 3), ("middle_nail", 3758, 12, 8), ("middle_pad", 3950, 10, 8),
    ("index_tip", 4110, 3, 3), ("index_nail", 4128, 12, 8), ("index_pad", 4320, 10, 8),
    ("thumb_tip", 4480, 3, 3), ("thumb_nail", 4498, 12, 8), ("thumb_middle", 4690, 3, 3),
    ("thumb_pad", 4708, 12, 8), ("palm", 4900, 14, 8),
)
TACTILE_MAX = 4095


def to_degrees(dof, value):
    low, high = ANGLE_DEGREES[dof]
    return low + (high - low) * value / 1000.0


def errors_text(code):
    return [text for bit, text in enumerate(ERROR_BITS) if code & (1 << bit)]


def pack_bytes(values):
    """Byte values -> registers, two per register, first value in the high byte (SDK order)."""
    padded = list(values) + [0] * (len(values) % 2)
    return [(padded[i] & 0xFF) << 8 | (padded[i + 1] & 0xFF) for i in range(0, len(padded), 2)]


def unpack_bytes(registers, count):
    out = []
    for register in registers:
        out += [(register >> 8) & 0xFF, register & 0xFF]
    return out[:count]


def to_signed(registers):
    return [r - 0x10000 if r & 0x8000 else r for r in registers]


def to_unsigned(values):
    return [v & 0xFFFF for v in values]
