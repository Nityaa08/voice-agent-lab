"""Web entrypoint for Vercel's Python runtime, and for any WSGI server.

``app`` is a plain WSGI callable. To try it locally, with the standard library::

    python -c "from wsgiref.simple_server import make_server; import app; \
make_server('127.0.0.1', 8000, app.app).serve_forever()"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from voice_agent_lab.web import application  # noqa: E402


def app(environ, start_response):
    return application(environ, start_response)
