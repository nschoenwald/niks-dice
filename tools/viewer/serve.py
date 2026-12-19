#!/usr/bin/env python3
"""Local review page for the dice sets. Start it, pick your sets, close it with Ctrl+C.

Only reachable from this computer. Your choices are saved in picks.json next to this file.
"""
import json, os, sys, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

VIEWER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(VIEWER))
HDR = os.path.join(os.path.dirname(REPO), "foundryvtt-dice-so-nice-master", "module", "textures", "equirectangular")
PICKS = os.path.join(VIEWER, "picks.json")
PORT = int(os.environ.get("PORT", 8642))
ROOTS = {"viewer": VIEWER, "candidates": os.path.join(REPO, "candidates"), "models": os.path.join(REPO, "models"),
         "scripts": os.path.join(REPO, "scripts"), "hdr": HDR}


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".glb": "model/gltf-binary"}

    def translate_path(self, path):
        parts = [p for p in unquote(urlsplit(path).path).split("/") if p]
        if not parts:
            return os.path.join(VIEWER, "index.html")
        if parts[0] == "faces.json":
            return os.path.join(os.path.dirname(VIEWER), "faces.json")
        if parts[0] not in ROOTS or any(p.startswith(".") for p in parts):
            return os.path.join(VIEWER, "missing")
        return os.path.join(ROOTS[parts[0]], *parts[1:])

    def list_directory(self, path):
        self.send_error(404)

    def local(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        if self.path == "/picks":
            try:
                with open(PICKS, encoding="utf-8") as f:
                    return self.reply(json.load(f))
            except FileNotFoundError:
                return self.reply({})
        super().do_GET()

    def do_POST(self):
        if not self.local() or self.path != "/picks" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        size = int(self.headers.get("Content-Length", 0))
        if size > 1_000_000:
            return self.send_error(413)
        try:
            data = json.loads(self.rfile.read(size))
            assert isinstance(data, dict)
        except (ValueError, AssertionError):
            return self.send_error(400)
        with open(PICKS + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(PICKS + ".tmp", PICKS)
        self.reply({"saved": len(data)})

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} is in use: the review page is probably open already at {url}")
        sys.exit(1)
    print(f"Dice review: {url}\nChoices are saved in {PICKS}\nClose with Ctrl+C.")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
