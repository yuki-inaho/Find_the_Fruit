from typing import Any

import numpy as np
import pytest

from find_the_fruit.robot_bench.protocol import Motion, Session
from find_the_fruit.robot_bench.scoring import estimated_visibility


class FakeRobot:
    tick: int = 0
    outcome: str | None = None

    def describe(self) -> dict[str, Any]:
        return {}

    def observe(self) -> dict[str, Any]:
        return {"tick": self.tick}

    def execute(self, motion: Motion) -> None:
        self.tick += motion.ticks

    def log(self, event: dict[str, Any]) -> None:
        pass


def test_requires_fresh_observation_and_deduplicates_motion() -> None:
    session = Session(FakeRobot())
    motion = {
        "op": "step", "request_id": "a", "expected_tick": 0, "mode": "normalized_delta",
        "values": [0.1, 0, 0, 0, 0, 0], "ticks": 3,
    }
    with pytest.raises(ValueError, match="observe the current"):
        session.handle(motion)
    assert session.handle({"op": "observe"})["tick"] == 0
    receipt = session.handle(motion)
    assert receipt["end_tick"] == 3
    assert session.handle(motion) == receipt
    with pytest.raises(ValueError, match="different motion"):
        session.handle({**motion, "ticks": 1})
    with pytest.raises(ValueError, match="observe the current"):
        session.handle({**motion, "request_id": "b"})
    assert session.handle({"op": "observe"})["tick"] == 3


def test_visibility_discounts_empty_clipped_and_invalid_depth() -> None:
    depth = np.array([[0.55, float("inf")], [0.30, 0.53]])
    assert estimated_visibility(depth, np.zeros_like(depth), nominal_area=4) is None
    assert estimated_visibility(depth, np.array([[1, 0], [0, 0]]), nominal_area=4) is None
    assert estimated_visibility(depth, np.ones_like(depth), nominal_area=4) == 0.5


@pytest.mark.parametrize("outcome, reached", [(None, False), ("contact", False), ("timeout", False),
                                             ("native_termination", False), ("visible", True)])
def test_goal_signal_matches_the_scored_outcome(outcome: str | None, reached: bool) -> None:
    robot = FakeRobot()
    session = Session(robot)
    assert session.handle({"op": "observe"})["goal_reached"] is False
    robot.outcome = outcome
    assert session.handle({"op": "observe"})["goal_reached"] is reached
    finished = session.handle({"op": "finish"})
    assert finished == {"tick": 0, "outcome": outcome or "operator_stop", "goal_reached": reached}


def test_goal_signal_is_returned_in_motion_receipt() -> None:
    class GoalRobot(FakeRobot):
        def execute(self, motion: Motion) -> None:
            super().execute(motion)
            self.outcome = "visible"

    session = Session(GoalRobot())
    session.handle({"op": "observe"})
    motion = {
        "op": "step", "request_id": "a", "expected_tick": 0, "mode": "normalized_delta",
        "values": [0, 0, 0, 0, 0, 0], "ticks": 1,
    }
    receipt = session.handle(motion)
    assert receipt["goal_reached"] is True
    assert session.handle(motion) == receipt
