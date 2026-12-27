"""A local page for trying photos. Photos go to this computer only and aren't saved."""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .train import guess

PAGE = Path(__file__).with_name("page.html")
LARGEST = 30_000_000  # bytes


def server(model, port=8000, guess=guess):
    lock = threading.Lock()  # one photo through the model at a time

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self.reply(404, {"error": "Not found"})

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/describe":
                return self.reply(404, {"error": "Not found"})
            if not 0 < size <= LARGEST:
                self.close_connection = True
                return self.reply(413, {"error": "That photo is empty or too large."})
            try:
                image = Image.open(io.BytesIO(self.rfile.read(size))).convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                return self.reply(400, {"error": "That file couldn't be read as a photo."})
            with lock:
                self.reply(200, guess(image, model))

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
