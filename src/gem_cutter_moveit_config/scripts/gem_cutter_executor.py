#!/usr/bin/env python3
"""
Gem Cutter Demo Executor — 5-DOF Arm
=====================================
Provides a service /execute_cut that moves the arm through a fixed sequence
of joint-space poses near the cutting wheel cylinder, cycling for a requested
number of passes.  No cartesian planning, no toolpath generator — just clean
joint goals sent one at a time with proper async waiting.

Service
-------
  /execute_cut  (ExecuteCut)
    request:  string cut_type
                Pass the number of cycles as "demo:N", e.g. "demo:3".
                Any other string (e.g. "pear") defaults to 1 cycle.
    response: bool   success
              string message

Joint names (from SRDF)
-----------------------
  joint1_base_yaw
  joint2_shoulder_pitch
  joint3_elbow_pitch
  joint4_wrist_pitch
  joint5_wrist_roll

Lap position (from spawn_scene.py)
-----------------------------------
  cylinder at  x=0.24, y=0.0, z=0.02   r=0.05, h=0.06
  top surface  z = 0.02 + 0.06/2 = 0.05 m

Fix for "Executor is already spinning"
---------------------------------------
  MultiThreadedExecutor (4 threads) + ReentrantCallbackGroup.
  All future-waits use _spin_until_done() which calls rclpy.spin_once()
  in a tight loop — never rclpy.spin_until_future_complete() which
  tries to re-enter the executor and raises RuntimeError.
"""

import time
import math

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    MotionPlanRequest,
    MoveItErrorCodes,
    Constraints,
    JointConstraint,
)

# ---------------------------------------------------------------------------
# Joint names
# ---------------------------------------------------------------------------

JOINTS = [
    "joint1_base_yaw",
    "joint2_shoulder_pitch",
    "joint3_elbow_pitch",
    "joint4_wrist_pitch",
    "joint5_wrist_roll",
]

# ---------------------------------------------------------------------------
# Fixed pose sequence (joint values in radians)
# Each entry: (name, [j1, j2, j3, j4, j5])
#
# Derived from SRDF named states + small variations to sweep around the lap.
# The cylinder top is at z≈0.05; pose1 from the SRDF already reaches it.
# We add rotational variations of joint1 and joint5 to simulate facet passes.
# ---------------------------------------------------------------------------

DEMO_POSES = [
    # ---- home ----
    ("home",
     [0.0,  0.0,     0.0,      0.0,     0.0]),

    # ---- approach above lap (based on SRDF pose1) ----
    ("approach",
     [0.0,  1.25,   -1.2182,  -0.7232,  0.0]),

    # ---- lap contact passes — sweep joint1 (yaw) left / right ----
    # each step rotates the gem ~22.5 deg to simulate index rotation
    ("facet_0deg",
     [0.0,       1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_22deg",
     [0.3927,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_45deg",
     [0.7854,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_67deg",
     [1.1781,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_90deg",
     [1.5708,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_112deg",
     [1.9635,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_135deg",
     [2.3562,    1.25,   -1.2182,  -0.7232,  0.0]),

    ("facet_157deg",
     [2.7489,    1.25,   -1.2182,  -0.7232,  0.0]),

    # ---- roll variations (joint5) to tilt gem angle ----
    ("crown_tilt_pos",
     [0.0,       1.25,   -1.2182,  -0.7232,  0.5236]),   # +30 deg roll

    ("crown_tilt_neg",
     [0.0,       1.25,   -1.2182,  -0.7232, -0.5236]),   # -30 deg roll

    # ---- SRDF pose2 (side approach, uses joint2=0 so arm is more upright) ----
    ("side_approach",
     [-1.6489,   0.0,    -0.2320,  -0.0376,  1.5794]),

    # ---- lift / retract above lap ----
    ("retract",
     [0.0,       1.05,   -1.0,     -0.5,     0.0]),

    # ---- back to home ----
    ("home",
     [0.0,  0.0,     0.0,      0.0,     0.0]),
]


# ---------------------------------------------------------------------------
# Helper — wait for a future without re-entering the executor
# ---------------------------------------------------------------------------

def _spin_until_done(node: Node, future, timeout_sec: float = 30.0) -> bool:
    """Poll *future* by calling rclpy.spin_once() in a loop.

    This is safe to call from inside a callback because spin_once() does
    not try to acquire the executor's spin-lock — unlike
    rclpy.spin_until_future_complete() which raises
    'RuntimeError: Executor is already spinning'.
    """
    deadline = time.monotonic() + timeout_sec
    while not future.done():
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.monotonic() > deadline:
            return False
    return True


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class GemCutterExecutor(Node):

    def __init__(self) -> None:
        super().__init__("gem_cutter_executor")
        self._cbg = ReentrantCallbackGroup()

        # Single MoveGroup action client — created once, reused everywhere
        self._mg = ActionClient(
            self, MoveGroup, "/move_action",
            callback_group=self._cbg,
        )

        # Service
        try:
            from gem_cutter_moveit_config.srv import ExecuteCut
            self._srv = self.create_service(
                ExecuteCut,
                "/execute_cut",
                self._on_execute_cut,
                callback_group=self._cbg,
            )
            self.get_logger().info("Service /execute_cut ready  (ExecuteCut)")
        except ImportError:
            from std_srvs.srv import Trigger
            self._srv = self.create_service(
                Trigger,
                "/execute_cut",
                self._on_trigger,
                callback_group=self._cbg,
            )
            self.get_logger().info("Service /execute_cut ready  (Trigger fallback)")

        self.get_logger().info("GemCutterExecutor started — waiting for requests.")

    # ------------------------------------------------------------------
    # Service handlers
    # ------------------------------------------------------------------

    def _on_execute_cut(self, req, res):
        # Parse cycles from cut_type string: "demo:3" → 3 cycles, anything
        # else (e.g. "pear", "demo") → 1 cycle.
        raw = str(req.cut_type).strip()
        cycles = 1
        if ":" in raw:
            try:
                cycles = max(1, int(raw.split(":", 1)[1]))
            except ValueError:
                self.get_logger().warn(
                    f"Could not parse cycle count from '{raw}' — defaulting to 1")
        self.get_logger().info(
            f"execute_cut requested — cut_type='{raw}'  cycles={cycles}")
        ok = self._run_demo(cycles)
        res.success = ok
        res.message = f"completed {cycles} cycle(s)" if ok else "failed"
        return res

    def _on_trigger(self, req, res):
        self.get_logger().info("execute_cut trigger received — running 1 cycle")
        ok = self._run_demo(1)
        res.success = ok
        res.message = "completed" if ok else "failed"
        return res

    # ------------------------------------------------------------------
    # Demo loop
    # ------------------------------------------------------------------

    def _run_demo(self, num_cycles: int) -> bool:
        total   = len(DEMO_POSES) * num_cycles
        done    = 0
        failed  = 0

        self.get_logger().info(
            f"Starting demo: {len(DEMO_POSES)} poses × {num_cycles} cycle(s) "
            f"= {total} moves"
        )

        for cycle in range(num_cycles):
            self.get_logger().info(f"  ── Cycle {cycle + 1} / {num_cycles} ──")
            for pose_name, joint_values in DEMO_POSES:
                self.get_logger().info(
                    f"    [{done + 1}/{total}]  →  {pose_name}"
                )
                ok = self._move_to_joints(pose_name, joint_values)
                if ok:
                    done += 1
                    self.get_logger().info(f"    ✓  {pose_name}")
                else:
                    failed += 1
                    self.get_logger().warn(f"    ✗  {pose_name}  — skipping")

        rate = done / max(1, total)
        self.get_logger().info(
            f"Demo done: {done}/{total} moves succeeded "
            f"({rate * 100:.1f}%)  {failed} failed"
        )
        return rate > 0.5

    # ------------------------------------------------------------------
    # Motion primitive — joint-space goal
    # ------------------------------------------------------------------

    def _move_to_joints(
        self,
        label: str,
        values: list,
        planning_time: float = 5.0,
        tolerance: float = 0.01,
    ) -> bool:
        """Send a joint-space goal to MoveGroup and wait for the result."""

        if not self._mg.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("MoveGroup action server not available")
            return False

        # Build joint constraints
        constraints = Constraints()
        for name, value in zip(JOINTS, values):
            jc = JointConstraint()
            jc.joint_name      = name
            jc.position        = float(value)
            jc.tolerance_above = tolerance
            jc.tolerance_below = tolerance
            jc.weight          = 1.0
            constraints.joint_constraints.append(jc)

        goal = MoveGroup.Goal()
        goal.request                        = MotionPlanRequest()
        goal.request.group_name             = "gem_cutter"
        goal.request.num_planning_attempts  = 5
        goal.request.allowed_planning_time  = planning_time
        goal.request.max_velocity_scaling_factor     = 0.4
        goal.request.max_acceleration_scaling_factor = 0.3
        goal.request.start_state.is_diff    = True
        goal.request.goal_constraints       = [constraints]

        # Send goal
        future_goal = self._mg.send_goal_async(goal)
        if not _spin_until_done(self, future_goal, timeout_sec=10.0):
            self.get_logger().error(f"  '{label}': goal send timed out")
            return False

        gh = future_goal.result()
        if not gh.accepted:
            self.get_logger().error(f"  '{label}': goal rejected")
            return False

        # Wait for execution
        future_result = gh.get_result_async()
        if not _spin_until_done(self, future_result, timeout_sec=30.0):
            self.get_logger().error(f"  '{label}': execution timed out")
            return False

        ec = future_result.result().result.error_code.val
        if ec == MoveItErrorCodes.SUCCESS:
            return True

        self.get_logger().error(f"  '{label}': MoveIt error {ec}")
        return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None) -> None:
    rclpy.init(args=args)
    try:
        node = GemCutterExecutor()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        try:
            executor.spin()
        finally:
            executor.shutdown()
            node.destroy_node()
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()