"""Starts the robot: python robot/app.py"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description="DORA, the robot.")
    parser.add_argument("--port", type=int, default=8000, help="for the phone")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Addresses and session ids do not belong in a log.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("mcp").setLevel(logging.WARNING)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        # Every phone in the local network may knock; only paired ones get in.
        listener.bind(("0.0.0.0", args.port))
    except OSError:
        print(f"Cổng {args.port} đang bận. Thử: python robot/app.py --port 8080")
        return 1

    import uvicorn

    from body.face.window import Window
    from body.robot import Robot

    robot = Robot()
    server = uvicorn.Server(
        uvicorn.Config(robot.app, log_level="warning", access_log=False)
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
    thread.start()
    # The window needs the main thread, on a Mac at least.
    window = Window(robot, args.port, fullscreen=args.fullscreen)
    try:
        window.run(thread.is_alive)
    except KeyboardInterrupt:
        pass
    finally:
        window.close()
        server.should_exit = True
        thread.join(timeout=15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
