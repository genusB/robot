"""Network connectors for the Unitree G1.

The G1 exposes no TCP command API. unitree_sdk2 talks DDS (RTPS over UDP, Cyclone DDS 0.10.x):

* high level: RPC requests to the robot's built-in motion service (``LocoClient``),
* low level: ``rt/lowcmd`` / ``rt/lowstate`` (``unitree_hg`` IDL, CRC32, 500 Hz),
* simulators reuse the same topics on another DDS domain (default 1) and usually on loopback.

Every connector here binds DDS to one explicit local IPv4 address chosen through a profile.
DDS is a per-process singleton in the SDK, so use one profile per process.
"""
from .profiles import DdsProfile, ROBOT_DOMAIN, SIM_DOMAIN, robot_profile, sim_profile

__all__ = ["DdsProfile", "ROBOT_DOMAIN", "SIM_DOMAIN", "robot_profile", "sim_profile"]
