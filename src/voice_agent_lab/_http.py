"""POST over ``urllib`` with the safety rules every adapter that sends a key needs."""

from __future__ import annotations

from http.client import HTTPResponse
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_local(url: str) -> bool:
    return urlsplit(url).hostname in LOCAL_HOSTS


def require_secure(base_url: str) -> None:
    """A key may only travel over https, or stay on this machine."""
    scheme = urlsplit(base_url).scheme
    if scheme != "https" and not (scheme == "http" and is_local(base_url)):
        raise ValueError("base_url must use https (http is allowed only for localhost)")


class _NoRedirect(HTTPRedirectHandler):
    """A redirect would carry the key to another address, so treat it as an error."""

    def redirect_request(self, *args, **kwargs):
        return None


class StatusError(Exception):
    """The server answered with a status other than success."""

    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"HTTP {code}: {detail}")
        self.code = code
        self.detail = detail


def post(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> HTTPResponse:
    handlers: list = [_NoRedirect()]
    if is_local(url):
        handlers.append(ProxyHandler({}))  # never route local traffic through a proxy
    request = Request(url, data=body, headers=headers, method="POST")
    try:
        return build_opener(*handlers).open(request, timeout=timeout_s)
    except HTTPError as error:
        with error:
            detail = error.read(500).decode("utf-8", "replace")
        raise StatusError(error.code, detail) from error
