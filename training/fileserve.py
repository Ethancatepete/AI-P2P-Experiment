"""Token-authenticated file channel over the RunPod HTTP proxy.

The SSH proxy on RunPod demands a PTY, which corrupts streams, so code and
artifacts move over plain HTTP instead.  This server runs on the pod and exposes
exactly three verbs under one root:

    GET  /ls?path=DIR        JSON listing of names, sizes and mtimes
    GET  /<path>             file bytes
    PUT  /<path>             write the request body to the file

Every request must carry ``X-Token`` equal to the contents of ``/workspace/token.txt``.
The proxy URL is public, so the token is the only thing standing between the
internet and the pod's filesystem: it is generated on the pod, never written to
the repository, and rotated by restarting this server.

    python3 fileserve.py [--port 8002] [--root /workspace]
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import urllib.parse


class Handler(http.server.BaseHTTPRequestHandler):
    root = "/workspace"
    token = ""

    def log_message(self, *args: object) -> None:
        pass

    def _resolve(self) -> str | None:
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        full = os.path.normpath(os.path.join(self.root, path.lstrip("/")))
        if full != self.root and not full.startswith(self.root + os.sep):
            return None
        return full

    def _authorized(self) -> bool:
        if self.headers.get("X-Token", "") == self.token:
            return True
        self.send_error(403, "bad token")
        return False

    def _reply(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_PUT(self) -> None:
        if not self._authorized():
            return
        target = self._resolve()
        if target is None:
            return self.send_error(400, "path escapes the root")
        length = int(self.headers.get("Content-Length", 0))
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        remaining = length
        with open(target, "wb") as handle:
            while remaining:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        self._reply(200, json.dumps({"written": target, "bytes": length}).encode(),
                    "application/json")

    def do_GET(self) -> None:
        if not self._authorized():
            return
        target = self._resolve()
        if target is None:
            return self.send_error(400, "path escapes the root")
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if "path" in query:
            target = self._resolve_query(query["path"][0])
            if target is None:
                return self.send_error(400, "path escapes the root")
        if urllib.parse.urlparse(self.path).path == "/ls":
            return self._list(target)
        if not os.path.isfile(target):
            return self.send_error(404, "no such file")
        with open(target, "rb") as handle:
            self._reply(200, handle.read(), "application/octet-stream")

    def _resolve_query(self, relative: str) -> str | None:
        full = os.path.normpath(os.path.join(self.root, relative.lstrip("/")))
        if full != self.root and not full.startswith(self.root + os.sep):
            return None
        return full

    def _list(self, target: str) -> None:
        if not os.path.isdir(target):
            return self.send_error(404, "no such directory")
        entries = []
        for name in sorted(os.listdir(target)):
            info = os.stat(os.path.join(target, name))
            entries.append({"name": name, "dir": os.path.isdir(os.path.join(target, name)),
                            "bytes": info.st_size, "mtime": int(info.st_mtime)})
        self._reply(200, json.dumps(entries, indent=1).encode(), "application/json")

    do_HEAD = do_GET


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--root", default="/workspace")
    parser.add_argument("--token-file", default="/workspace/token.txt")
    args = parser.parse_args()
    with open(args.token_file, encoding="utf-8") as handle:
        Handler.token = handle.read().strip()
    Handler.root = os.path.realpath(args.root)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", args.port), Handler) as server:
        print(f"fileserve: {Handler.root} on :{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
