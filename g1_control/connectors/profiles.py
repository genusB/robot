"""Which DDS domain and local interface a connector uses.

Real G1: domain 0 on the PC's 192.168.123.x Ethernet address.
Simulators (unitree_mujoco, unitree_sim_isaaclab): domain 1 on loopback by default. Some sim2sim
setups (unitree_rl_lab, LeRobot) use domain 0 on loopback; that is still isolated from the robot.
"""
import ipaddress
from dataclasses import asdict, dataclass

ROBOT_SUBNET = ipaddress.IPv4Network("192.168.123.0/24")
ROBOT_DOMAIN = 0
SIM_DOMAIN = 1
MAX_DOMAIN = 232  # Highest domain id that fits the default RTPS port mapping.


@dataclass(frozen=True)
class DdsProfile:
    kind: str       # "robot" or "sim"
    domain_id: int
    address: str    # Local IPv4 address that DDS binds to

    @property
    def loopback(self):
        return ipaddress.IPv4Address(self.address).is_loopback

    def describe(self):
        where = "loopback" if self.loopback else self.address
        return f"{self.kind} · DDS domain {self.domain_id} · {where}"

    def as_dict(self):
        return asdict(self)


def robot_profile(address):
    """The PC's own robot-Ethernet address; checked against Windows adapters."""
    from ..transport import validate_interface
    validate_interface(address)
    return DdsProfile("robot", ROBOT_DOMAIN, address)


def sim_profile(address="127.0.0.1", domain_id=SIM_DOMAIN):
    """A profile that cannot reach a real G1.

    Loopback is always isolated. A network address is accepted only outside the robot subnet and
    off domain 0, so a simulator on another machine (e.g. an Ubuntu GPU box running Isaac Sim) works
    without risking a robot that happens to share the network.
    """
    if type(domain_id) is not int or not 0 <= domain_id <= MAX_DOMAIN:
        raise ValueError(f"DDS domain must be an integer from 0 to {MAX_DOMAIN}.")
    try:
        parsed = ipaddress.IPv4Address(address)
    except ValueError:
        raise ValueError("Enter this PC's IPv4 address for the simulator network, or 127.0.0.1.") from None
    if not parsed.is_loopback:
        if parsed in ROBOT_SUBNET:
            raise ValueError("Simulator mode does not bind to the robot subnet 192.168.123.0/24. Use 127.0.0.1 or another network.")
        if domain_id == ROBOT_DOMAIN:
            raise ValueError("DDS domain 0 is the robot's domain. Over a network interface use the simulator's domain (default 1), or bind to 127.0.0.1.")
        _require_local_address(address)
    return DdsProfile("sim", domain_id, address)


def _require_local_address(address):
    from ..transport import interfaces
    for adapter in interfaces():
        for item in adapter["addresses"]:
            if item["address"] == address:
                if adapter["status"] != "Up":
                    raise ValueError("The adapter with that address is disconnected.")
                return
    raise ValueError("That IPv4 address is not assigned to this PC.")
