"""Run the local web studio: HTTP server on a thread, 50 Hz sim tick loop on the main thread."""

import argparse
import threading
import time

from sim.head_act import CONTROL_HZ
from studio.server import StudioSim, make_server

HOST = "127.0.0.1"
TICK_PERIOD_S = 1.0 / CONTROL_HZ


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    parser.add_argument(
        "--headless", action="store_true", help="skip the GL camera; serve the SVG diagram only"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error(f"--port must be in 0..65535, got {args.port}")

    # The sim (and its GL context) stays on this thread; handlers only read cached state.
    sim = StudioSim(render=not args.headless)
    try:
        server = make_server(sim, HOST, args.port)
    except OSError as exc:
        sim.close()
        parser.error(f"cannot bind {HOST}:{args.port}: {exc}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    camera = "camera" if sim.camera_available else "SVG only (no camera)"
    print(f"Studio at http://{HOST}:{server.server_address[1]}/ [{camera}]; Ctrl-C to stop")
    print("Software stop only: the hardware E-stop cuts the 2S servo rail.")
    next_tick = time.perf_counter()
    try:
        while True:
            sim.tick(sim.tick_steps)
            next_tick += TICK_PERIOD_S
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()  # fell behind: drop the backlog, don't spiral
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.shutdown()
        server.server_close()
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
