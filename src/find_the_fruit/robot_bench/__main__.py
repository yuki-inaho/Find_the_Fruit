"""Run, operate, or replay a local Find the Fruit benchmark episode."""

import argparse
import json
import math
from pathlib import Path
import sys
import traceback

from .protocol import Session
from .transport import request, serve


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_camera_pose(value: str) -> list[float]:
    try:
        pose = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a JSON array for the camera pose") from exc
    if not isinstance(pose, list) or len(pose) != 7 or any(
        type(number) not in (float, int) or not math.isfinite(number) for number in pose
    ):
        raise argparse.ArgumentTypeError("expected seven finite values [x,y,z,qw,qx,qy,qz]")
    if not math.isclose(math.hypot(*pose[3:]), 1.0, abs_tol=0.001):
        raise argparse.ArgumentTypeError("camera quaternion must have unit norm")
    return [float(number) for number in pose]


def run(args: argparse.Namespace) -> None:
    from .simulation import BenchRobot, start

    directory = args.directory.resolve()
    socket = directory / "control.sock"
    if len(bytes(socket)) >= 108:
        raise ValueError("choose a shorter run directory for the Unix socket")
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir(mode=0o700)
    env = start(args.seed, args.device, args.physics_camera)
    try:
        robot = BenchRobot(env, directory, seed=args.seed, record_observations=args.record_observations)
        status = "failed"
        reason = "server_error"
        try:
            session = Session(robot)
            serve(socket, session, args.idle_timeout)
            status = "complete"
            reason = "operator_stop" if session.closed else "idle_timeout"
        finally:
            robot.close(status=status, reason=reason)
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    live = sub.add_parser("serve", help="Create an episode and start its local tool socket")
    live.add_argument("--physics-camera", action="store_true")
    live.add_argument("directory", type=Path)
    live.add_argument("--seed", type=int, default=42)
    live.add_argument("--idle-timeout", type=positive_int, default=600)
    live.add_argument("--record-observations", action="store_true", help="Save RGB and depth at every control tick")
    client = sub.add_parser("request", help="Send one JSON tool request to the local socket")
    client.add_argument("socket", type=Path)
    client.add_argument("json")
    replay = sub.add_parser("replay", help="Re-render PNG frames from recorded states")
    replay.add_argument("directory", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--stride", type=positive_int, default=1)
    replay.add_argument("--camera-pose", type=parse_camera_pose, metavar="JSON",
                        help="Optical camera pose as [x,y,z,qw,qx,qy,qz]")
    export = sub.add_parser("export", help="Export aligned demonstrations to HDF5")
    export.add_argument("output", type=Path)
    export.add_argument("directories", nargs="+", type=Path)
    export.add_argument("--success-only", action="store_true")
    for command in (live, replay):
        command.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.operation == "request":
        try:
            payload = json.loads(args.json)
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            response = request(args.socket, payload)
        except (OSError, ValueError) as exc:
            response = {"ok": False, "error": str(exc)}
        print(json.dumps(response, ensure_ascii=False, allow_nan=False))
        return 0 if response.get("ok") is True else 1

    if args.operation == "export":
        from .export import export_episodes
        try:
            count = export_episodes(args.output, args.directories, success_only=args.success_only)
        except (ValueError, OSError, KeyError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"episodes": count, "output": str(args.output)}))
        return 0

    if not args.device.startswith("cuda"):
        parser.error("the deformable plants require CUDA")
    if args.operation == "serve" and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=not getattr(args, "physics_camera", False), device=args.device, fast_shutdown=True).app
    from omni.kit.app import get_app

    status = 1
    try:
        if args.operation == "serve":
            run(args)
        else:
            from .replay import render_episode
            render_episode(args.directory.resolve(), args.output.resolve(), args.device, args.stride, args.camera_pose)
        status = 0
    except Exception:
        traceback.print_exc()
    finally:
        get_app().post_uncancellable_quit(status)
        app.update()
        app.close(wait_for_replicator=False)
    return status


if __name__ == "__main__":
    sys.exit(main())
