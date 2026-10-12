# SPDX-License-Identifier: BSD-3-Clause

"""Respawn sequencing between Isaac Sim and the ROS 2 stack.

A respawn starts automatically when robot_respawn.RobotRespawner reports a real fall (if
``auto`` is set), or on demand via the ``std_srvs/Trigger`` service ``service`` (default
/twip_sim/reset). Then, while the robot is held upright at its spawn pose:

    1. call the state estimator's reset (/state_estimator/reset): tilt re-initialises from the
       next (clean, held) accelerometer sample and /odom goes back to the origin;
    2. wait ``settle_s`` so the policy only sees post-reset /body_states;
    3. call the policy's enable service (/twip_policy/enable, data=true), which disabled itself
       when the robot fell;
    4. release the robot once the policy has answered (or after ``rearm_timeout_s``).

The robot is never released before the policy is running again, so it doesn't fall straight
back over. If a service isn't available (e.g. the policy isn't launched), that step is skipped
with a warning.

Must be constructed after the isaacsim.ros2.bridge extension has been enabled (Omniverse rclpy).
Spun by its own executor, like joint_command_bridge.JointCommandSubscriber.
"""


class ResetBridge:
    IDLE, ESTIMATOR, SETTLE, POLICY = "idle", "estimator", "settle", "policy"

    def __init__(
        self,
        respawner,
        physics_dt: float,
        *,
        auto: bool = True,
        service: str = "/twip_sim/reset",
        estimator_reset_service: str = "/state_estimator/reset",
        policy_enable_service: str = "/twip_policy/enable",
        settle_s: float = 0.2,
        rearm_timeout_s: float = 1.0,
    ):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_srvs.srv import SetBool, Trigger

        self._SetBool, self._Trigger = SetBool, Trigger
        self._respawner = respawner
        self._dt = physics_dt
        self._auto = auto
        self._settle_s = settle_s
        self._timeout_s = rearm_timeout_s
        self._phase = self.IDLE
        self._timer = 0.0
        self._future = None
        self._requested = None  # reason string of a pending respawn request

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_isaacsim_reset_bridge")
        self._node.create_service(Trigger, service, self._on_reset_request)
        self._estimator = self._node.create_client(Trigger, estimator_reset_service)
        self._policy = self._node.create_client(SetBool, policy_enable_service)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._log = self._node.get_logger()

    # ------------------------------------------------------------------ ROS side

    def _on_reset_request(self, request, response):
        self._requested = "requested via service"
        response.success = True
        response.message = "Respawning the robot upright at its spawn pose."
        return response

    def _call(self, client, request, name):
        if not client.service_is_ready():
            self._log.warn(f"{name} is not available; skipping it")
            return None
        return client.call_async(request)

    # ------------------------------------------------------------------ per-step state machine

    def step(self) -> bool:
        """Call once per physics step, before stepping. Returns True while the robot is held
        (the caller must not apply wheel commands then)."""
        for _ in range(4):  # a few callbacks per step: requests + responses
            self._executor.spin_once(timeout_sec=0.0)

        if self._phase == self.IDLE:
            if self._requested is None and self._auto and self._respawner.fallen():
                self._requested = f"fall detected (true tilt {self._respawner.true_tilt_deg():.0f} deg)"
            if self._requested is None:
                return False
            self._log.info(f"Respawning upright at the spawn pose: {self._requested}")
            self._requested = None
            self._respawner.hold()
            self._future = self._call(self._estimator, self._Trigger.Request(), "state estimator reset")
            self._phase, self._timer = self.ESTIMATOR, self._timeout_s
            return True

        self._respawner.hold()
        self._timer -= self._dt

        if self._phase == self.ESTIMATOR and (self._future is None or self._future.done() or self._timer <= 0):
            self._phase, self._timer = self.SETTLE, self._settle_s
        elif self._phase == self.SETTLE and self._timer <= 0:
            self._future = self._call(self._policy, self._SetBool.Request(data=True), "policy enable")
            self._phase, self._timer = self.POLICY, self._timeout_s
        elif self._phase == self.POLICY and (self._future is None or self._future.done() or self._timer <= 0):
            if self._future is not None and self._future.done():
                result = self._future.result()
                if not result.success:
                    self._log.warn(f"Policy enable refused: {result.message}")
            elif self._future is not None:
                self._log.warn("Policy enable timed out; releasing the robot anyway")
            self._respawner.release()
            self._phase, self._future = self.IDLE, None
            self._log.info("Robot released")
            return False
        return True

    def close(self) -> None:
        self._executor.remove_node(self._node)
        self._node.destroy_node()
