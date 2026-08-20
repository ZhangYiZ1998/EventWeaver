#!/usr/bin/env python3
"""Serve one already-built mesh-comparison bundle over local HTTP.

A bundle produced by ``tools/build_mesh_bundle.py`` is a self-contained directory
of static assets; this helper is copied into it so the bundle can be opened
without any repository checkout. It binds ``127.0.0.1`` by default and walks
forward from the requested port until it finds a free one.

Example:
    python tools/toolkit/webapp/start_local_server.py --port 8844
"""
from __future__ import annotations

import argparse
import http.server
import socketserver
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

def parse_args():
    p = argparse.ArgumentParser(description="Serve this mesh comparison bundle locally.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8844)
    p.add_argument("--no-open", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    last_error = None
    for port in range(args.port, args.port + 20):
        try:
            with socketserver.ThreadingTCPServer((args.host, port), Handler) as httpd:
                httpd.allow_reuse_address = True
                url = f"http://{args.host}:{port}/index.html"
                print(f"Serving {ROOT}")
                print(f"Open {url}")
                if not args.no_open:
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                httpd.serve_forever()
        except OSError as exc:
            last_error = exc
            if getattr(exc, "errno", None) == 98:
                print(f"Port {port} is in use, trying {port + 1}...")
                continue
            raise
    raise SystemExit(f"Could not bind any port from {args.port} to {args.port + 19}: {last_error}")
