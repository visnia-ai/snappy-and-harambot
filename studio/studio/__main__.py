"""Start Robot Studio:  .venv/bin/python -m studio [--robot <id>]   (from the repository root)

One process serves every robot of the repository (their robot.toml files); the robot menu switches between them in
the page. --robot (a robot.toml's id, or module:Class) picks the robot it opens first, as does $STUDIO_ROBOT or
[tool.studio] robot in ./pyproject.toml. The port defaults to that robot's own (robot.toml or [tool.studio]), else 8765.
"""

import argparse
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn

from studio.robot import DEFAULT_PORT, ENV_VAR, resolve_spec, spec_port, studio_config
from studio.services import ENV_VAR as SERVICES_VAR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", help="the robot to open first: a robot.toml id or module:Class (default: the first one)")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to watch from other machines on the network")
    p.add_argument("--port", type=int, help=f"default: the first robot's port in its robot.toml, else {DEFAULT_PORT}")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--reload", action="store_true", help="restart on backend code changes (development)")
    p.add_argument("--no-services", action="store_true",
                   help="don't start the robots' background programs ([[studio.services]] in robot.toml)")
    args = p.parse_args()
    spec = resolve_spec(args.robot)
    if spec:
        os.environ[ENV_VAR] = spec  # read by studio.server (also in --reload workers)
    os.environ[SERVICES_VAR] = "0" if args.no_services else "1"  # likewise
    if args.port is None:
        args.port = spec_port(spec) or int(studio_config(Path.cwd()).get("port", DEFAULT_PORT))
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    uvicorn.run("studio.server:app", host=args.host, port=args.port, reload=args.reload,
                reload_dirs=[str(Path(__file__).resolve().parent)] if args.reload else None)


if __name__ == "__main__":
    main()
