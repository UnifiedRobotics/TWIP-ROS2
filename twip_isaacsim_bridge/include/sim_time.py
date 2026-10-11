# SPDX-License-Identifier: BSD-3-Clause

"""Builds a ROS 2 message timestamp from Isaac Sim's own simulation clock, not wall-clock time.

Every ROS node runs with use_sim_time:=true against /clock, and the OmniGraph bridges
(clock_bridge.py, joint_state_bridge.py) and the RTX lidar writer stamp their messages with
Isaac Sim's simulation time, which starts near 0 each run. Messages published from Python
(imu_bridge.py) must use the same time base, or tf2 lookups and the state estimator's
stamp-based dt break.

Reads the simulation manager's C++ interface directly -- the same value
isaacsim.core.nodes.IsaacReadSimulationTime feeds to /clock (verified equal) -- instead of
round-tripping through a /clock subscription, which lags the sim inside the same process and
returned the previous step's time on about half the calls.

Must only be imported after a SimulationApp has been constructed.
"""

from builtin_interfaces.msg import Time
from isaacsim.core.simulation_manager.bindings import _simulation_manager

_interface = _simulation_manager.acquire_simulation_manager_interface()


def now() -> float:
    """Current simulation time [s], identical to what /clock publishes."""
    return float(_interface.get_simulation_time())


def stamp_now() -> Time:
    """Returns the current simulation time as a builtin_interfaces/Time stamp."""
    sim_time = now()
    sec = int(sim_time)
    nanosec = int(round((sim_time - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec, nanosec = sec + 1, nanosec - 1_000_000_000
    return Time(sec=sec, nanosec=nanosec)
