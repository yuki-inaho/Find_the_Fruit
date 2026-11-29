"""Measure a two-choice PhysX task, fit its reward, learn and replay a policy."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import monotonic, sleep

import h5py
import numpy as np

from find_the_fruit.bellman_reward import fit_reward
from find_the_fruit.fruit_macro import (
    BLOCK_TICKS,
    CHOICES,
    COMMANDS,
    DISCOUNT,
    ROUTES,
    FruitMacroMDP,
    q_learning,
)
from find_the_fruit.robot_bench.transport import request

MODEL = "openrouter/openai/gpt-6.2-sol"
EPSILONS = np.array([0.002, 0.02])
SEED = 42
HOLD_STEPS = 10


def read(path):
    return json.loads(path.read_text())


def save(path, result):
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with path.open("x") as output:
        output.write(text)


def run_model(observation, description, decisions, log):
    images = observation["images"]
    for image in images.values():
        digest = hashlib.sha256(Path(image["path"]).read_bytes()).hexdigest()
        if digest != image["sha256"]:
            raise ValueError("observation image digest changed")
    state = {key: value for key, value in observation.items() if key != "images"}
    prompt = (
        "Operate the simulated fruit robot with the attached RGB image and metric-depth preview (0-1 m). "
        "Use only these images and public state. Do not use tools. Expose the green fruit and hold it visible "
        "for ten ticks. Each decision applies one six-tick macro. Choices are hold (zero joint deltas) and "
        "sweep (positive base and left-arm motion). Guide from a previous trial: sweep exposed the fruit and "
        "continuing the sweep with no contact sustained visibility, while holding from the initial pose failed. "
        "Use this guide together with the current observed state. Return one JSON object with only the "
        'key "choice" and the value "sweep" or "hold". '
        f"Description: {json.dumps(description)}. State: {json.dumps(state)}. Previous choices: {decisions}."
    )
    process = subprocess.run(
        [
            "opencode",
            "run",
            "--model",
            MODEL,
            "--format",
            "json",
            "--file",
            images["rgb"]["path"],
            "--file",
            images["depth_preview"]["path"],
            "--",
            prompt,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    print(
        json.dumps(
            {
                "tick": state["tick"],
                "model": MODEL,
                "prompt": prompt,
                "image_hashes": {
                    name: images[name]["sha256"] for name in ("rgb", "depth_preview")
                },
                "exit": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr,
            }
        ),
        file=log,
        flush=True,
    )
    process.check_returncode()
    events = [json.loads(line) for line in process.stdout.splitlines()]
    if any(event["type"] in ("error", "tool_use") for event in events):
        raise RuntimeError("unexpected model error or tool invocation")
    reply = "".join(
        event["part"]["text"] for event in events if event["type"] == "text"
    ).strip()
    action = json.loads(
        reply.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )
    return CHOICES.index(action["choice"])


def episode(directory, route=None):
    """Record one episode against the standard bench and join decisions to receipts."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    socket = directory.resolve() / "control.sock"
    if len(bytes(socket)) >= 108:
        raise ValueError("choose a shorter run directory for the Unix socket")

    def call(operation, **fields):
        reply = request(socket, {"op": operation, **fields})
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    decisions, receipts = [], []
    with directory.with_suffix(".server.log").open("x") as server_log:
        server = subprocess.Popen(
            [
                "just",
                "robot-bench",
                "serve",
                str(directory),
                "--seed",
                str(SEED),
                "--physics-camera",
                "--record-observations",
                "--idle-timeout",
                "180",
            ],
            stdout=server_log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = monotonic() + 90
            while not socket.exists():
                if server.poll() is not None or monotonic() >= deadline:
                    raise RuntimeError(
                        f"benchmark startup failed, see {server_log.name}"
                    )
                sleep(0.1)
            description = call("describe")
            if "green" not in description["instruction"]:
                raise ValueError("expected the seed-42 green fruit")
            with (directory / "decision.jsonl").open("x", buffering=1) as log:
                for block in range(2):
                    obs = call("observe")
                    action = (
                        route[block]
                        if route is not None
                        else run_model(obs, description, decisions, log)
                    )
                    response = call(
                        "step",
                        expected_tick=obs["tick"],
                        request_id=f"block-{block}",
                        mode="normalized_delta",
                        values=COMMANDS[action],
                        ticks=BLOCK_TICKS,
                    )
                    print(
                        json.dumps(
                            {
                                "choice": CHOICES[action],
                                "action": action,
                                "receipt": response,
                            }
                        ),
                        file=log,
                    )
                    decisions.append(action)
                    receipts.append(response)
                    if response["outcome"] is not None:
                        break
                final = call("finish")
            if server.wait(timeout=30) != 0:
                raise RuntimeError(f"benchmark exit failed, see {server_log.name}")
        finally:
            if server.poll() is None:
                if socket.exists():
                    try:
                        call("finish")
                        server.wait(timeout=20)
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        subprocess.TimeoutExpired,
                    ):
                        pass
                if server.poll() is None:
                    server.terminate()
                    server.wait(timeout=10)

    manifest = read(directory / "episode.json")
    if (
        manifest["status"] != "complete"
        or final["goal_reached"] != manifest["goal_reached"]
    ):
        raise ValueError("inconsistent final receipt")
    with h5py.File(directory / "trajectory.h5", "r") as file:
        start = file["states/000000"]
        rgb = start["rgb"][...]
        depth = start["depth_m"][...]
        if (
            rgb.shape != (256, 256, 3)
            or depth.shape != (256, 256)
            or not np.isfinite(depth).any()
        ):
            raise ValueError("invalid initial RGB-D")
        transitions = file["transitions"]
        if len(transitions) != manifest["ticks"] or final["tick"] != manifest["ticks"]:
            raise ValueError("transition count mismatch")
        endpoint = transitions[f"{len(transitions) - 1:06d}"].attrs
        if bool(endpoint["goal_reached"]) != manifest["goal_reached"]:
            raise ValueError("final transition and goal disagree")
        poses = [
            start[f"scene/rigid_object/goal_cube_{goal}/root_pose"][...].tolist()
            for goal in (0, 1)
        ]
        initial = {
            "q_rad": start["q_rad"][...].tolist(),
            "goal_poses": poses,
            "camera": start["world_from_camera"][...].tolist(),
            "k": start["intrinsics"][...].tolist(),
        }
        max_streak = max(
            int(transition.attrs["visibility_streak"])
            for transition in transitions.values()
        )
        boundary_tick = receipts[0]["end_tick"]
        first_q = file[f"states/{boundary_tick:06d}/q_rad"][...].tolist()
        first_score = float(transitions[f"{boundary_tick - 1:06d}"].attrs["visibility"])
    result = {
        "choices": decisions,
        "ticks": manifest["ticks"],
        "goal_reached": manifest["goal_reached"],
        "outcome": manifest["outcome"],
        "hold_steps": HOLD_STEPS,
        "max_streak": max_streak,
        "initial": initial,
        "first_q": first_q,
        "first_score": first_score,
        "first_tick": boundary_tick,
        "signature": {
            key: manifest[key]
            for key in (
                "seed",
                "task",
                "instruction",
                "scene_sha256",
                "renderer",
                "control_dt_s",
                "score_version",
            )
        },
        "trajectory_sha256": hashlib.sha256(
            (directory / "trajectory.h5").read_bytes()
        ).hexdigest(),
        "source": MODEL if route is None else "fixed route",
    }
    if manifest["goal_reached"] and (
        max_streak < HOLD_STEPS or manifest["outcome"] != "visible"
    ):
        raise ValueError("goal did not satisfy the hold criterion")
    save(directory / "route.json", result)
    return result


def compare(actual, expected, *, same_route):
    if actual["signature"] != expected["signature"]:
        raise ValueError("episode hardware-independent task signature changed")
    for key, a in actual["initial"].items():
        np.testing.assert_allclose(
            a, expected["initial"][key], atol=1e-5, rtol=0, err_msg=key
        )
    if actual["first_tick"] != expected["first_tick"]:
        raise ValueError("shared first decision advanced a different number of ticks")
    np.testing.assert_allclose(
        actual["first_q"], expected["first_q"], atol=2e-3, rtol=0
    )
    np.testing.assert_allclose(
        actual["first_score"], expected["first_score"], atol=0.02, rtol=0
    )
    if same_route and actual["goal_reached"] != expected["goal_reached"]:
        raise ValueError("same action route changed task success")


def route_key(route):
    return "".join(str(action) for action in route)


def measured(root):
    return {
        route_key(route): read(root / "measure" / route_key(route) / "route.json")
        for route in ROUTES
    }


def fit(root):
    trials = measured(root)
    model = FruitMacroMDP.from_routes(trials)
    demo = read(root / "demo" / "route.json")
    if not demo["goal_reached"] or demo["source"] != MODEL:
        raise ValueError("a successful GPT-6.2 Sol demonstration is required")
    # If a first block terminated, both measured suffixes share a result.
    path = tuple((demo["choices"] + [0, 0])[:2])
    compare(demo, trials[route_key(path)], same_route=True)
    occupancy = model.occupancy(path)
    baseline = model.occupancy((0, 0))
    demos = np.stack([occupancy, 0.8 * occupancy + 0.2 * baseline])
    result = fit_reward(
        model.transition,
        model.initial,
        DISCOUNT,
        model.features,
        demos,
        EPSILONS,
        baseline,
    )
    flat = result.reward.ravel()
    returns = np.array([model.occupancy(route) @ flat for route in ROUTES])
    gaps = returns.max() - demos @ flat
    if (gaps > EPSILONS + 1e-9).any():
        raise ValueError("enumeration found a demonstrator gap violation")
    optimal = (1 - DISCOUNT) * model.initial @ result.values
    if returns.max() > optimal + 1e-9:
        raise ValueError("a route exceeded the Bellman upper certificate")
    save(
        root / "reward.json",
        {
            "weights": result.weights.tolist(),
            "features": ["max_visibility_streak_fraction", "goal_reached"],
            "transition": model.transition.tolist(),
            "reward": result.reward.tolist(),
            "values": result.values.tolist(),
            "discount": DISCOUNT,
            "epsilons": EPSILONS.tolist(),
            "gaps": gaps.tolist(),
            "route_returns": returns.tolist(),
            "certified_optimal_upper_bound": float(optimal),
            "enumerated_optimal_return": float(returns.max()),
            "baseline_gap": float(demos.mean(axis=0) @ flat - baseline @ flat),
            "demo_route": path,
            "demo_sha256": demo["trajectory_sha256"],
            "measure_sha256": {
                route: trial["trajectory_sha256"] for route, trial in trials.items()
            },
            "occupancy": demos.tolist(),
            "baseline_occupancy": baseline.tolist(),
        },
    )


def learn(root):
    artifact = read(root / "reward.json")
    trials = measured(root)
    model = FruitMacroMDP.from_routes(trials)
    transition, reward = (
        np.asarray(artifact["transition"]),
        np.asarray(artifact["reward"]),
    )
    np.testing.assert_array_equal(transition, model.transition)
    assert {
        key: trial["trajectory_sha256"] for key, trial in trials.items()
    } == artifact["measure_sha256"]
    stats = {}
    for label, rewards in (("learned", reward), ("zero_reward", np.zeros_like(reward))):
        q, visits = q_learning(transition, rewards)
        policy = q.argmax(axis=1)
        route = model.route(policy)
        returns = [
            float(model.occupancy(actions) @ rewards.ravel()) for actions in ROUTES
        ]
        actual = float(model.occupancy(route) @ rewards.ravel())
        np.testing.assert_allclose(actual, max(returns), atol=1e-8, rtol=0)
        stats[label] = {
            "q": q.tolist(),
            "visits": visits.tolist(),
            "policy": policy.tolist(),
            "route": route,
            "max_update_from_zero": float(np.abs(q).max()),
            "estimated_return": actual,
            "measured_goal": trials[route_key(route)]["goal_reached"],
        }
    if not stats["learned"]["measured_goal"] or stats["zero_reward"]["measured_goal"]:
        raise ValueError(
            "learned and zero-reward policies did not yield the expected control outcome"
        )
    save(
        root / "policy.json",
        dict(
            algorithm="tabular Q-learning",
            episodes=1000,
            discount=DISCOUNT,
            exploration=0.25,
            learning_rate=0.2,
            random_seed=42,
            reward_sha256=hashlib.sha256(
                (root / "reward.json").read_bytes()
            ).hexdigest(),
            **stats,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("measure", "demonstrate", "fit", "learn", "evaluate")
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.stage == "measure":
        for route in ROUTES:
            episode(root / "measure" / route_key(route), route)
        trials = measured(root)
        for first in range(len(CHOICES)):
            compare(trials[f"{first}0"], trials[f"{first}1"], same_route=False)
        for trial in trials.values():
            for key, a in trial["initial"].items():
                np.testing.assert_allclose(
                    a, trials["00"]["initial"][key], atol=1e-5, rtol=0, err_msg=key
                )
        if trials["00"]["goal_reached"] or not any(
            trial["goal_reached"] for trial in trials.values()
        ):
            raise ValueError(
                "simple task requires a failed hold baseline and a successful route"
            )
        save(root / "measurement.json", trials)
    elif args.stage == "demonstrate":
        episode(root / "demo")
    elif args.stage == "fit":
        fit(root)
    elif args.stage == "learn":
        learn(root)
    else:
        policy = read(root / "policy.json")
        if (
            policy["reward_sha256"]
            != hashlib.sha256((root / "reward.json").read_bytes()).hexdigest()
        ):
            raise ValueError("policy and inferred reward do not match")
        route = policy["learned"]["route"]
        expected = measured(root)[route_key(route)]
        results = [episode(root / "eval" / str(i), route) for i in range(3)]
        save(
            root / "evaluation.json",
            {
                "successes": sum(item["goal_reached"] for item in results),
                "total": 3,
                "control": measured(root)["00"],
                "results": results,
            },
        )
        for result in results:
            compare(result, expected, same_route=True)
        if not all(result["goal_reached"] for result in results):
            raise RuntimeError(
                "the learned policy did not pass all three physical evaluations"
            )


if __name__ == "__main__":
    main()
