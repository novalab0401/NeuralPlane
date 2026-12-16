"""
Open the BVR replay viewer: serves renders/viewer on http://127.0.0.1:<port>/ and opens it in the browser.
The page loads its fights from fights/index.json (written by record_fights.py). Stop with Ctrl+C.

usage (any directory):  python renders/viewer/serve.py [--port 8765] [--no-browser]
"""
import argparse
import functools
import http.server
import os
import threading
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.json': 'application/json'}

    def log_message(self, fmt, *args):      # quiet: only errors
        if args and str(args[1]).startswith(('4', '5')):
            super().log_message(fmt, *args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--no-browser', action='store_true')
    a = p.parse_args()
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), functools.partial(Handler, directory=HERE))
    url = f'http://127.0.0.1:{a.port}/'
    print(f'BVR replay viewer: {url}   (Ctrl+C to stop)')
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
