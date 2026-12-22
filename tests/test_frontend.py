"""The static call console: it must load only its own files and never build markup from text."""

import re
from pathlib import Path

from voice_agent_lab import web
from voice_agent_lab.web import App

PUBLIC = Path(web.STATIC_DIR)


def fetch(path: str):
    captured = {}

    def start_response(status, headers):
        captured["status"] = int(status.split()[0])
        captured["headers"] = dict(headers)

    body = b"".join(
        App()({"REQUEST_METHOD": "GET", "PATH_INFO": path, "REMOTE_ADDR": "203.0.113.7"}, start_response)
    )
    return captured["status"], captured["headers"], body


def test_index_references_only_files_that_are_served_with_the_right_type():
    html = (PUBLIC / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="(/[^"]+)"', html)
    assert {"/console.css", "/console.js", "/theme.js"} <= set(refs)
    for ref in refs:
        status, headers, body = fetch(ref)
        assert status == 200 and body, ref
    assert fetch("/console.js")[1]["Content-Type"].startswith("text/javascript")
    assert fetch("/console.css")[1]["Content-Type"].startswith("text/css")


def test_page_has_no_inline_script_style_or_event_handlers():
    html = (PUBLIC / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert "<style" not in html and "style=" not in html
    assert not re.search(r"\son[a-z]+=", html)
    assert not re.search(r'(?:src|href)="https?://(?!github\.com/Nityaa08/)', html)


def test_scripts_never_turn_text_into_markup_or_code():
    for name in ("console.js", "theme.js"):
        source = (PUBLIC / name).read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert banned not in source, f"{name} uses {banned}"


def test_page_has_labelled_controls_and_a_fake_voices_notice():
    html = (PUBLIC / "index.html").read_text(encoding="utf-8")
    assert 'lang="en"' in html and 'name="viewport"' in html
    assert "The voices are fakes" in html
    for field in ("noise", "det-fixed", "det-adaptive"):
        assert f'for="{field}"' in html
    assert "prefers-reduced-motion" in (PUBLIC / "console.css").read_text(encoding="utf-8")


def test_csp_on_the_page_matches_what_it_loads():
    _, headers, _ = fetch("/")
    csp = headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "'unsafe-inline'" not in csp and "'unsafe-eval'" not in csp


def test_vercel_serves_static_files_with_the_same_security_headers_as_the_app():
    """On Vercel the CDN answers for public/ without reaching the Python app, so the
    headers must also be declared in vercel.json and must not drift from the app's."""
    import json

    config = json.loads((PUBLIC.parent / "vercel.json").read_text(encoding="utf-8"))
    rules = [r for r in config["headers"] if r["source"] == "/(.*)"]
    assert len(rules) == 1
    declared = {h["key"]: h["value"] for h in rules[0]["headers"]}
    assert declared == dict(web.SECURITY_HEADERS)
