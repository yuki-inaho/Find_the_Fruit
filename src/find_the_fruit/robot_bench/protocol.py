"""Validate tools at the boundary and make motion requests safe to retry."""

from dataclasses import asdict, dataclass
import math
from typing import Any, Protocol

MAX_TICKS = 15
DOF = 6


def goal_reached(outcome: str | None) -> bool:
    return outcome == "visible"


@dataclass(frozen=True)
class Motion:
    mode: str
    values: tuple[float, ...]
    ticks: int


class Robot(Protocol):
    tick: int
    outcome: str | None

    def describe(self) -> dict[str, Any]: ...
    def observe(self) -> dict[str, Any]: ...
    def execute(self, motion: Motion) -> None: ...
    def log(self, event: dict[str, Any]) -> None: ...


def parse_motion(request: dict[str, Any]) -> Motion:
    mode = request.get("mode")
    values = request.get("values")
    ticks = request.get("ticks")
    if mode not in ("normalized_delta", "joint_target_rad"):
        raise ValueError("mode must be normalized_delta or joint_target_rad")
    if type(ticks) is not int or not 1 <= ticks <= MAX_TICKS:
        raise ValueError(f"ticks must be an integer in [1, {MAX_TICKS}]")
    if not isinstance(values, list) or len(values) != DOF or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError("values must contain six finite numbers in the advertised joint order")
    if mode == "normalized_delta" and any(abs(value) > 1.0 for value in values):
        raise ValueError("normalized_delta values must be in [-1, 1]")
    return Motion(mode, tuple(map(float, values)), ticks)


class Session:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.receipts: dict[str, tuple[int, Motion, dict[str, Any]]] = {}
        self.observed_tick: int | None = None
        self.closed = False

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "describe":
            return self.robot.describe()
        if op == "observe":
            observation = {**self.robot.observe(), "goal_reached": goal_reached(self.robot.outcome)}
            self.observed_tick = self.robot.tick
            self.robot.log({"event": "observe", "tick": self.robot.tick, "observation": observation})
            return observation
        if op == "finish":
            self.closed = True
            outcome = self.robot.outcome or "operator_stop"
            return {"tick": self.robot.tick, "outcome": outcome, "goal_reached": goal_reached(outcome)}
        if op != "step":
            raise ValueError("op must be describe, observe, step or finish")

        motion = parse_motion(request)
        tick = request.get("expected_tick")
        request_id = request.get("request_id")
        if type(tick) is not int or tick < 0:
            raise ValueError("expected_tick must be a non-negative integer")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError("request_id must contain 1 to 128 characters")
        previous = self.receipts.get(request_id)
        if previous is not None:
            old_tick, old_motion, receipt = previous
            if (tick, motion) != (old_tick, old_motion):
                raise ValueError("request_id already identifies a different motion")
            return receipt
        if self.robot.outcome is not None:
            raise ValueError(f"episode ended: {self.robot.outcome}")
        if self.observed_tick != tick or self.robot.tick != tick:
            raise ValueError("observe the current tick before requesting motion")

        intent = {"request_id": request_id, "start_tick": tick, "motion": asdict(motion)}
        self.robot.log({"event": "motion_requested", **intent})
        self.robot.execute(motion)
        receipt = {
            **intent,
            "end_tick": self.robot.tick,
            "outcome": self.robot.outcome,
            "goal_reached": goal_reached(self.robot.outcome),
        }
        self.receipts[request_id] = (tick, motion, receipt)
        self.robot.log({"event": "motion_applied", **receipt})
        return receipt
