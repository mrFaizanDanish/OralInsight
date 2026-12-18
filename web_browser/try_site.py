"""Shows the website version on this computer:  python web_browser/try_site.py FOLDER [PORT] [--plain]
--plain sends no special headers, like a simple web space."""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PLAIN = "--plain" in sys.argv
given = [a for a in sys.argv[1:] if a != "--plain"]


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def end_headers(self):
        if not PLAIN:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, *_):
        pass


port = int(given[1]) if len(given) > 1 else 8080
print(f"http://localhost:{port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=given[0])).serve_forever()
