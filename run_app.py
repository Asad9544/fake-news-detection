#!/usr/bin/env python3
"""Launch script for Fake News Detection web application."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fake News Detection web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    server = create_server(host=args.host, port=args.port, project_root=root)
    print(f"Fake News Detection running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Fake News Detection...")
        server.shutdown()


if __name__ == "__main__":
    main()
