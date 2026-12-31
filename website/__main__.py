"""The command line: ``python -m website build`` and ``python -m website serve``."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer

from georeference.view import PartialFileHandler

from .build import FILES, SITE, build_site


class _Handler(PartialFileHandler):
    """Serves the built site, with the maps under /files/ as on the real one."""

    def __init__(self, *args, **options):
        super().__init__(*args, directory=str(SITE), **options)

    def translate_path(self, path: str) -> str:
        if not path.startswith("/files/"):
            return super().translate_path(path)
        name = path.removeprefix("/files/").partition("?")[0]
        return str(FILES / name.replace("/", ""))


def serve_site(port: int) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    print(f"look at http://127.0.0.1:{port}/\npress Control-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m website", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the site into website/work")
    build.add_argument(
        "atlases", nargs="*", metavar="ATLAS", help="only these, such as somerville-1900"
    )
    serve = commands.add_parser("serve", help="look at the built site on this computer")
    serve.add_argument("--port", type=int, default=8030)
    arguments = parser.parse_args()
    if arguments.command == "build":
        build_site(arguments.atlases)
    else:
        serve_site(arguments.port)


if __name__ == "__main__":
    main()
