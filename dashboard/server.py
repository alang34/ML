import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

class _DashboardServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A browser can cancel while the server is writing headers or the body.
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            super().handle_error(request, client_address)

def startDashboardServer(dashboard_dir, port=8000):
    handler = partial(_QuietHandler, directory=str(dashboard_dir))
    httpd = _DashboardServer(("0.0.0.0", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    print(f"[dashboard] serving {dashboard_dir} at http://localhost:{port}/index.html")
    return httpd
