"""Send the public RGB-D observation to OpenCode and apply one returned tick."""

import argparse
import json
from pathlib import Path
import subprocess

from find_the_fruit.robot_bench.transport import request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="running robot-bench episode")
    parser.add_argument(
        "--feedback",
        default="",
        help="prior trial feedback disclosed to the demonstrator",
    )
    parser.add_argument("--max-ticks", type=int, default=60)
    args = parser.parse_args()
    if args.max_ticks < 1:
        parser.error("--max-ticks must be positive")

    def call(operation: str, **fields):
        response = request(args.episode / "control.sock", {"op": operation, **fields})
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    description = call("describe")
    history = []
    model = "openrouter/openai/gpt-6.2-sol"
    with (args.episode / "opencode-decisions.jsonl").open("x", buffering=1) as log:
        while True:
            obs = call("observe")
            tick = obs["tick"]
            if tick >= args.max_ticks or obs["outcome"] is not None:
                break
            images = obs.pop("images")
            prompt = (
                "Operate the simulated fruit robot using only the two attached observations, RGB "
                "and optical depth (grayscale 0 to 1 metre). Do not use tools. Choose one tick. "
                "Return JSON with values (six joint deltas normalized to [-1,1]) and ticks: 1. "
                f"Task and joints: {description}. Current state: {obs}. "
                f"Previous decisions: {history}. Prior trial feedback: {args.feedback}"
            )
            process = subprocess.run(
                [
                    "opencode",
                    "run",
                    "--model",
                    model,
                    "--format",
                    "json",
                    "--file",
                    images["rgb"]["path"],
                    "--file",
                    images["depth_preview"]["path"],
                    "--",
                    prompt,
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            print(
                json.dumps(
                    dict(
                        tick=tick,
                        model=model,
                        inputs=images,
                        prompt=prompt,
                        exit=process.returncode,
                        stdout=process.stdout,
                        stderr=process.stderr,
                    )
                ),
                file=log,
            )
            process.check_returncode()
            events = [json.loads(line) for line in process.stdout.splitlines()]
            reply = "".join(
                event["part"]["text"] for event in events if event["type"] == "text"
            ).strip()
            action = json.loads(
                reply.removeprefix("```json").removesuffix("```").strip()
            )
            if type(action["ticks"]) is not int or action["ticks"] != 1:
                raise ValueError("model did not request exactly one tick")
            receipt = call(
                "step",
                expected_tick=tick,
                request_id=f"opencode-{tick}",
                mode="normalized_delta",
                values=action["values"],
                ticks=1,
            )
            print(
                json.dumps(dict(tick=tick, model_action=action, receipt=receipt)),
                file=log,
            )
            history.append(action)
            if receipt["outcome"]:
                break
        print(json.dumps(call("finish")), file=log)


if __name__ == "__main__":
    main()
