"""`autofit configure`: which TabPFN Autofit uses, the TabPFN API or your own server.

With a flag it runs without asking: `--show`, `--tabpfn-url URL` (checked against
the server's `/health` first, unless `--no-check`; only checked with
`--check-only`) and `--tabpfn-api`. That is what `/af configure`'s card and Claude
call, with `--json`. Without one, in a terminal, it asks; anywhere else it says
which flag to give instead of waiting for an answer nobody can type.

The setting itself lives in `autofit.settings`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict

from autofit import settings
from autofit.prerequisites import token_source

# How each choice reads in the questions and the card's JSON.
_API, _SERVER = "api", "server"


def show() -> dict:
    """What Autofit uses now, where that was set, and whether the API has a sign-in.

    A setting that holds a URL that is not one is shown as a server without a URL,
    with the reason in `error`: it is fixed here, by saving another choice.
    """
    signed_in = _signed_in()
    try:
        in_use = settings.tabpfn()
    except ValueError as e:
        return {
            "tabpfn": _SERVER,
            "url": None,
            "source": "variable" if os.environ.get(settings.URL_VARIABLE) else "file",
            "config_file": str(settings.config_file()),
            "signed_in": signed_in,
            "error": str(e),
            "text": f"The TabPFN setting is not valid: {e}.",
        }
    text = f"Autofit uses {settings.describe(in_use)}."
    if not in_use.server:
        text += " Signed in." if signed_in else " Not signed in: run `autofit login`."
    return {
        "tabpfn": _SERVER if in_use.server else _API,
        "url": in_use.url,
        "source": in_use.source,
        "config_file": str(settings.config_file()),
        "signed_in": signed_in,
        "text": text,
    }


def use_server(url: str, *, check: bool = True, save: bool = True) -> dict:
    """Use the TabPFN server at `url` from the next session on.

    Its `/health` is asked first, unless not `check`; it must answer and have
    TabPFN-4. With not `save`, only checks.

    Raises:
        ValueError: If `url` is not a URL, or the server does not answer or has
            no TabPFN-4.
    """
    url = settings.normalize_url(url)
    out: dict = {"tabpfn": _SERVER, "url": url, "saved": False}
    checked = "Not checked. "
    if check:
        server = settings.check_server(url)
        if not server.ok:
            raise ValueError(server.detail)
        out["check"] = asdict(server)
        checked = f"{url} answers: {server.detail}. "
    if not save:
        out["text"] = f"{checked}Nothing saved."
        return out
    path = settings.save_tabpfn_url(url)
    out.update(
        saved=True,
        config_file=str(path),
        text=f"{checked}Saved in {path}. New sessions use {url}; running sessions "
        "keep the TabPFN they started with." + _variable_note(url),
    )
    return out


def use_api() -> dict:
    """Use the Prior Labs TabPFN API from the next session on."""
    path = settings.save_tabpfn_url(None)
    signed_in = _signed_in()
    text = f"Saved in {path}. New sessions use the Prior Labs TabPFN API."
    if not signed_in:
        text += " Sign in with `autofit login` (in Claude Code: /af login)."
    return {
        "tabpfn": _API,
        "url": None,
        "saved": True,
        "config_file": str(path),
        "signed_in": signed_in,
        "text": text + _variable_note(None),
    }


def ask(
    *,
    read: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    sign_in: Callable[[], dict] | None = None,
) -> dict:
    """Ask which TabPFN to use, in a terminal; what was saved, or that nothing was.

    For the server, the URL is asked again until the server answers with
    TabPFN-4, or an empty answer gives up. For the API without a sign-in, it
    offers `sign_in`. Ctrl-C or the end of input changes nothing.
    """
    try:
        return _ask(read, say, sign_in)
    except (EOFError, KeyboardInterrupt):
        say("")
        return {"saved": False, "text": "Nothing changed."}


def _ask(
    read: Callable[[str], str],
    say: Callable[[str], None],
    sign_in: Callable[[], dict] | None,
) -> dict:
    now = show()
    on_api = now["tabpfn"] == _API
    signed_in = "signed in" if now["signed_in"] else "not signed in"
    if now.get("error"):
        say(f"✗ {now['error']}")
    say("Which TabPFN should Autofit use?")
    say("  1) Prior Labs TabPFN API" + (f" (now: {signed_in})" if on_api else ""))
    say(
        "  2) Your own TabPFN server"
        + (f" (now: {now['url']})" if now["url"] else " (on-prem container)")
    )
    default = "1" if on_api else "2"
    while (choice := read(f"> [{default}] ").strip() or default) not in ("1", "2"):
        say("Type 1 or 2.")
    if choice == "1":
        out = use_api()
        if not out["signed_in"] and sign_in is not None:
            answer = read("Sign in to the TabPFN API now? [Y/n] ").strip().lower()
            if answer in ("", "y", "yes"):
                signed = sign_in()
                out["text"] = f"{out['text']}\n{signed.get('text', '')}".strip()
        return out
    current = now["url"] or ""
    hint = f" [{current}]" if current else ""
    while True:
        text = read(f"Server URL{hint}: ").strip() or current
        if not text:
            return {"saved": False, "text": "Nothing changed."}
        try:
            url = settings.normalize_url(text)
        except ValueError as e:
            say(f"✗ {e}")
            continue
        say(f"Checking {url}{settings.HEALTH_PATH} …")
        try:
            return use_server(url)
        except ValueError as e:
            say(f"✗ {e}")
            say("Fix the URL or start the server; an empty answer gives up.")
            current, hint = "", ""


def _signed_in() -> bool:
    """Whether the TabPFN API has a sign-in or a token to use."""
    return token_source()[0] is not None


def _variable_note(saved: str | None) -> str:
    """A note when `AUTOFIT_TABPFN_URL` is set: it comes first, over what was saved."""
    try:
        in_use = settings.tabpfn()
    except ValueError:
        return ""
    if in_use.source != "variable" or in_use.url == saved:
        return ""
    return (
        f" {settings.URL_VARIABLE} is set in this shell and comes first: unset it "
        "to use this."
    )
