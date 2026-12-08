"""Start both local services and stop owned children with Ctrl+C."""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from backend.app.configuration import load_environment

ROOT = Path(__file__).resolve().parents[1]


def port_free(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def main():
    os.chdir(ROOT)
    load_environment()
    backend_port = int(os.getenv("NEUROROUTE_BACKEND_PORT", "8000"))
    frontend_port = int(os.getenv("NEUROROUTE_FRONTEND_PORT", "5173"))
    if backend_port == frontend_port or any(
        not 1024 <= p <= 65535 for p in (backend_port, frontend_port)
    ):
        raise SystemExit("Choose distinct ports between 1024 and 65535")
    os.environ["NEUROROUTE_API_URL"] = f"http://127.0.0.1:{backend_port}"
    if not all(port_free(p) for p in (backend_port, frontend_port)):
        raise SystemExit(
            f"Port {backend_port} or {frontend_port} is already in use. Stop your old backend/frontend terminals with Ctrl+C, then retry. No process was killed."
        )
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm missing. Install Node.js 20+.")
    logs = ROOT / "data"
    logs.mkdir(exist_ok=True)
    children = []
    with (logs / "backend.log").open("w") as back, (logs / "frontend.log").open(
        "w"
    ) as front:
        try:
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "backend.app.main:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(backend_port),
                    ],
                    stdout=back,
                    stderr=subprocess.STDOUT,
                )
            )
            children.append(
                subprocess.Popen(
                    [npm, "run", "dev", "--", "--strictPort"],
                    cwd=ROOT / "frontend",
                    stdout=front,
                    stderr=subprocess.STDOUT,
                )
            )
            ready = False
            for _ in range(100):
                if any(p.poll() is not None for p in children):
                    break
                try:
                    headers = {}
                    if os.getenv("NEUROROUTE_ACCESS_TOKEN"):
                        headers["X-API-Key"] = os.environ["NEUROROUTE_ACCESS_TOKEN"]
                    with urlopen(
                        Request(
                            f"http://127.0.0.1:{backend_port}/api/health",
                            headers=headers,
                        ),
                        timeout=0.5,
                    ) as r:
                        assert r.status == 200
                    with urlopen(
                        f"http://127.0.0.1:{frontend_port}/", timeout=0.5
                    ) as r:
                        assert r.status == 200
                    ready = True
                    break
                except Exception:
                    time.sleep(0.2)
            if not ready:
                raise RuntimeError(
                    "Startup failed. Read data/backend.log and data/frontend.log."
                )
            print(
                f"CognixRoute is running: http://127.0.0.1:{frontend_port}/", flush=True
            )
            print(
                "Select Sandbox / Test to try it without API credentials.", flush=True
            )
            print("Keep this terminal open. Ctrl+C stops both servers.", flush=True)
            while all(p.poll() is None for p in children):
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping CognixRoute…", flush=True)
        finally:
            for p in reversed(children):
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


if __name__ == "__main__":
    main()
