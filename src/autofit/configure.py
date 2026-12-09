"""`autofit configure`: which TabPFN Autofit uses, the TabPFN API or your own endpoint.

With a flag it runs without asking: `--show`, `--tabpfn-url URL` (checked first,
unless `--no-check`; only checked with `--check-only`; with the endpoint's key
read from standard input after `--tabpfn-key-stdin`) and `--tabpfn-api`. That
is what `/af configure`'s card and Claude call, with `--json`. Without one, in a
terminal, it asks; anywhere else it says which flag to give instead of waiting
for an answer nobody can type.

The setting itself lives in `autofit.settings`.
"""

from __future__ import annotations

import getpass
import os
from collections.abc import Callable
from dataclasses import asdict
from urllib.parse import urlsplit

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
            "kind": None,
            "key_set": settings.tabpfn_key() is not None,
            "signed_in": signed_in,
            "error": str(e),
            "text": f"The TabPFN setting is not valid: {e}.",
        }
    key, key_source = settings.key_source()
    text = f"Autofit uses {settings.describe(in_use)}."
    if not in_use.server:
        text += " Signed in." if signed_in else " Not signed in: run `autofit login`."
    elif in_use.kind == settings.HTTP:
        text += {
            "variable": f" Its key is set by {settings.KEY_VARIABLE}.",
            "file": " Its key is saved.",
        }.get(key_source or "", " No key is set.")
    return {
        "tabpfn": _SERVER if in_use.server else _API,
        "url": in_use.url,
        "kind": in_use.kind,
        "key_set": key is not None,
        "source": in_use.source,
        "config_file": str(settings.config_file()),
        "signed_in": signed_in,
        "text": text,
    }


def use_server(
    url: str, *, key: str | None = None, check: bool = True, save: bool = True
) -> dict:
    """Use the TabPFN endpoint at `url` from the next session on.

    It is checked first (`settings.check_server`), unless not `check`: it must
    answer with TabPFN-4. `key` is an `http` endpoint's key, saved with it; None
    keeps the saved key, unless it was saved for another host, which it is never
    sent to: it is then removed. An empty `key` removes it. A SageMaker endpoint
    takes no key: it signs with the AWS credentials. With not `save`, only checks.

    Raises:
        ValueError: If `url` is not an endpoint's address, a key is given for a
            SageMaker endpoint, or the endpoint does not answer with TabPFN-4.
    """
    url = settings.normalize_url(url)
    sagemaker = url.startswith("sagemaker://")
    if key is not None:
        key = key.strip()
    if sagemaker and key:
        raise ValueError(
            "a SageMaker endpoint takes no key: Autofit signs its requests with your "
            "AWS credentials (AWS_PROFILE, or `aws configure`)"
        )
    saved_key = settings.tabpfn_key() if _same_host(url) else None
    use_key = (key or None) if key is not None else saved_key
    out: dict = {"tabpfn": _SERVER, "url": url, "saved": False}
    checked = "Not checked. "
    if check:
        server = settings.check_server(url, key=use_key, use_saved_key=False)
        if not server.ok:
            raise ValueError(server.detail)
        out["check"] = asdict(server)
        checked = f"{_name(url)} answers: {server.detail}. "
    if not save:
        out["text"] = f"{checked}Nothing saved."
        return out
    path = settings.save_tabpfn_url(url)
    note = ""
    if sagemaker or key is not None or (saved_key is None and _key_saved()):
        dropped = _key_saved() and not key
        settings.save_tabpfn_key(None if sagemaker else key)
        if key:
            note = " Its key is saved, readable by you alone."
        elif dropped:
            note = " The key saved for the endpoint before is removed."
    out.update(
        saved=True,
        config_file=str(path),
        key_set=settings.tabpfn_key() is not None,
        text=f"{checked}Saved in {path}.{note} New sessions use {_name(url)}; "
        "running sessions keep the TabPFN they started with." + _variable_note(url),
    )
    return out


def _name(url: str) -> str:
    return settings.name_of(settings.TabPFN(url, "file")).removeprefix("your ")


def _key_saved() -> bool:
    return settings.key_source()[1] == "file"


def _same_host(url: str) -> bool:
    """Whether the key saved is for `url`'s host: the endpoint saved has it.

    A key set by `AUTOFIT_TABPFN_KEY` goes with whatever endpoint is used.
    """
    if settings.key_source()[1] == "variable":
        return True
    try:
        saved = settings.tabpfn()
    except ValueError:
        return False
    if saved.kind != settings.HTTP or url.startswith("sagemaker://"):
        return False
    return urlsplit(str(saved.url)).netloc == urlsplit(url).netloc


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
    read_secret: Callable[[str], str] = getpass.getpass,
) -> dict:
    """Ask which TabPFN to use, in a terminal; what was saved, or that nothing was.

    For an endpoint, its address and an `http` endpoint's key (unechoed; empty
    keeps the one saved for it) are asked again until it answers with
    TabPFN-4, or an empty address gives up. For the API without a sign-in, it
    offers `sign_in`. Ctrl-C or the end of input changes nothing.
    """
    try:
        return _ask(read, say, sign_in, read_secret)
    except (EOFError, KeyboardInterrupt):
        say("")
        return {"saved": False, "text": "Nothing changed."}


def _ask(
    read: Callable[[str], str],
    say: Callable[[str], None],
    sign_in: Callable[[], dict] | None,
    read_secret: Callable[[str], str],
) -> dict:
    now = show()
    on_api = now["tabpfn"] == _API
    signed_in = "signed in" if now["signed_in"] else "not signed in"
    if now.get("error"):
        say(f"✗ {now['error']}")
    say("Which TabPFN should Autofit use?")
    say("  1) Prior Labs TabPFN API" + (f" (now: {signed_in})" if on_api else ""))
    say(
        "  2) Your own TabPFN endpoint"
        + (
            f" (now: {now['url']})"
            if now["url"]
            else " (a container, Azure, or sagemaker://<region>/<name>)"
        )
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
        text = read(f"Endpoint URL{hint}: ").strip() or current
        if not text:
            return {"saved": False, "text": "Nothing changed."}
        try:
            url = settings.normalize_url(text)
        except ValueError as e:
            say(f"✗ {e}")
            continue
        key = None
        if not url.startswith("sagemaker://"):
            keep = " (empty keeps the saved one)" if _same_host(url) else ""
            key = read_secret(f"Key, if it takes one{keep}: ").strip() or None
        say(f"Checking {_name(url)} …")
        try:
            return use_server(url, key=key)
        except ValueError as e:
            say(f"✗ {e}")
            say(
                "Fix the address or the key, or start the endpoint; an empty answer "
                "gives up."
            )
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
