"""Preview the static project page without loading the inference services."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from egolens.settings import ROOT


class Handler(SimpleHTTPRequestHandler):
    """Serve files from the project page, independent of the working directory."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "site"), **kwargs)


def serve(host, port):
    if not (ROOT / "site" / "index.html").is_file():
        raise FileNotFoundError("Missing site/index.html. Set EGOLENS_ROOT to the repository root.")
    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Project preview: http://{host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
