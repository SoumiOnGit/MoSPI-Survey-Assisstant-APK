"""Static file server for the browser demo of the Flutter app.

Serves mobile/build/web with caching disabled: the demo is a local build
that changes whenever the Dart code changes, and a cached main.dart.js
would show the previous version of the app.
"""

import http.server
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "web")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    os.chdir(ROOT)
    print(f"serving {ROOT} on http://127.0.0.1:{PORT} (no-cache)")
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), NoCacheHandler).serve_forever()
