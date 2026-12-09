"""Which TabPFN Autofit uses: the Prior Labs TabPFN API, or the user's own server.

A TabPFN server is an on-prem TabPFN container, reached over HTTP with
`tabpfn_client.hosted`. It has no sign-in: Autofit only needs its URL. The URL
comes from `AUTOFIT_TABPFN_URL`, else from `autofit configure` (in Claude Code:
`/af configure`), which keeps it in `CONFIG_FILE`; with neither, Autofit uses the
TabPFN API. A session keeps the TabPFN it started with (`session/host.py` pins it
in its processes' environment), so a change reaches new sessions only.

With a server set, Autofit never calls the TabPFN API: no sign-in check, no
token budget, no server-side cross-validation, and no fallback when the server
does not answer.

Standard library only: `autofit doctor` reads it on every Claude Code session
start, without paying for pandas, scikit-learn and the TabPFN client.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

# Autofit's own settings, readable by the user alone. `AUTOFIT_CONFIG_FILE` moves
# it (the tests point it at a temporary folder).
CONFIG_FILE = "~/.autofit/config.json"

# The server's URL, ahead of the file: for CI and scripts, and how a session pins
# the TabPFN it started with in its processes. `API` there means the TabPFN API,
# whatever the file says.
URL_VARIABLE = "AUTOFIT_TABPFN_URL"
API = "api"

# The model Autofit builds on, as a TabPFN server names it (`/health`'s
# `build.models`, a request's `model_version`).
SERVER_MODEL = "v4"
SERVER_MODEL_NAME = "TabPFN-4"

# The paths a TabPFN server serves under its URL.
PREDICT_PATH = "/predict"
HEALTH_PATH = "/health"

# How long `check_server` waits for the server's answer.
_CHECK_TIMEOUT_S = 5.0

# What `normalize_url` takes off the end of a URL: the paths Autofit adds itself.
_SERVED_PATH = re.compile(r"/+(?:predict|health)?/*$")

# How to change it, for messages: in Claude Code and in a shell.
CONFIGURE = "/af configure"
CONFIGURE_SHELL = "autofit configure"


def how_to_configure(flags: str = "") -> str:
    """How to change the setting, for messages: in a shell, and in Claude Code."""
    return f"`{CONFIGURE_SHELL}{flags}` (in Claude Code: {CONFIGURE})"


@dataclass(frozen=True)
class TabPFN:
    """The TabPFN Autofit uses, and where that was set.

    `url` is the server's, None for the TabPFN API. `source` is "variable"
    (`AUTOFIT_TABPFN_URL`), "file" (`autofit configure`) or "default" (nothing
    set: the TabPFN API).
    """

    url: str | None
    source: str

    @property
    def server(self) -> bool:
        """Whether it is a TabPFN server, not the TabPFN API."""
        return self.url is not None


@dataclass(frozen=True)
class ServerCheck:
    """What a TabPFN server's `/health` said: whether Autofit can use it, and why."""

    ok: bool
    detail: str
    models: list[str]
    default_model: str | None
    devices: list[str]


def config_file() -> Path:
    """The settings file: `AUTOFIT_CONFIG_FILE`, else `CONFIG_FILE`."""
    return Path(os.environ.get("AUTOFIT_CONFIG_FILE") or CONFIG_FILE).expanduser()


def normalize_url(text: str) -> str:
    """A TabPFN server's URL as Autofit keeps it: scheme, host, port and any prefix.

    `gpu-box:8080`, `http://gpu-box:8080/` and `http://gpu-box:8080/predict` are
    all `http://gpu-box:8080`; a prefix a gateway serves it under stays
    (`https://ml.corp/tabpfn`). Autofit adds `/predict` and `/health` itself.

    Raises:
        ValueError: If it is empty, not http(s), has no host, or carries a query,
            a fragment or a user name.
    """
    raw = (text or "").strip()
    if not raw:
        raise ValueError("the TabPFN server URL is empty")
    if "://" not in raw:
        raw = f"http://{raw}"
    try:
        parts = urlsplit(raw)
        port = parts.port  # a port that is not a number raises here
    except ValueError as e:
        raise ValueError(f"{text!r} is not a URL: {e}") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError(
            f"the TabPFN server URL must start with http:// or https://, not {text!r}"
        )
    if not parts.hostname:
        raise ValueError(f"{text!r} names no host")
    if parts.query or parts.fragment:
        raise ValueError(f"the TabPFN server URL takes no query or fragment: {text!r}")
    if parts.username or parts.password:
        raise ValueError(
            "the TabPFN server URL takes no user name or password: a TabPFN server "
            "has no sign-in"
        )
    host = parts.hostname if ":" not in parts.hostname else f"[{parts.hostname}]"
    netloc = host if port is None else f"{host}:{port}"
    path = _SERVED_PATH.sub("", parts.path)
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def tabpfn() -> TabPFN:
    """The TabPFN Autofit uses now: `AUTOFIT_TABPFN_URL`, else the file, else the API.

    Raises:
        ValueError: If `AUTOFIT_TABPFN_URL` or the file holds a URL that is not
            one (`normalize_url`): Autofit then uses neither, rather than the API.
    """
    variable = os.environ.get(URL_VARIABLE, "").strip()
    if variable:
        if variable.lower() == API:
            return TabPFN(None, "variable")
        try:
            return TabPFN(normalize_url(variable), "variable")
        except ValueError as e:
            raise ValueError(f"{URL_VARIABLE}: {e}") from None
    url = _read().get("tabpfn_url")
    if not url:
        return TabPFN(None, "default")
    try:
        return TabPFN(normalize_url(str(url)), "file")
    except ValueError as e:
        raise ValueError(f"{config_file()}: {e}") from None


def save_tabpfn_url(url: str | None) -> Path:
    """Keep the server's URL (normalized), or None for the TabPFN API; the file."""
    settings = _read()
    if url is None:
        settings.pop("tabpfn_url", None)
    else:
        settings["tabpfn_url"] = normalize_url(url)
    return _write(settings)


def pin_environment(url: str | None) -> dict[str, str]:
    """The environment entry that makes a process use `url`, or the API for None."""
    return {URL_VARIABLE: url or API}


def check_server(url: str, timeout_s: float = _CHECK_TIMEOUT_S) -> ServerCheck:
    """Whether the TabPFN server at `url` answers and has the model Autofit needs.

    One GET of its `/health`, which a TabPFN server answers with what it serves
    (`build.models`). Follows no redirect.
    """
    request = urllib.request.Request(
        url.rstrip("/") + HEALTH_PATH, headers={"Accept": "application/json"}
    )

    def refused(detail: str) -> ServerCheck:
        return ServerCheck(False, detail, [], None, [])

    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            body = response.read(1_000_000)
    except urllib.error.HTTPError as e:
        return refused(f"{url}{HEALTH_PATH} answered HTTP {e.code}")
    except (OSError, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        return refused(f"no answer from {url}: {reason}")
    except http.client.HTTPException as e:
        # Something that does not speak HTTP answered on that port.
        return refused(f"{url} does not answer HTTP: {e!r}")
    try:
        build = json.loads(body)["build"]
        if not isinstance(build["models"], list):
            raise TypeError("build.models is not a list")
        models = [str(m) for m in build["models"]]
        default = build.get("default_model")
        default = default if isinstance(default, str) else None
        devices = build.get("devices") or []
        devices = [str(d) for d in devices] if isinstance(devices, list) else []
    except (ValueError, KeyError, TypeError, AttributeError):
        return refused(
            f"{url} does not look like a TabPFN server: its {HEALTH_PATH} names no "
            "models"
        )
    if SERVER_MODEL not in models:
        return ServerCheck(
            False,
            f"{url} has no {SERVER_MODEL_NAME} (it has {', '.join(models) or 'none'}): "
            f"Autofit needs {SERVER_MODEL_NAME}",
            models,
            default,
            devices,
        )
    gpus = [d for d in devices if d.startswith("cuda")]
    on = f", {len(gpus)} GPU{'s' if len(gpus) != 1 else ''}" if gpus else ", no GPU"
    return ServerCheck(
        True,
        f"{SERVER_MODEL_NAME} available ({', '.join(models)}){on if devices else ''}",
        models,
        default,
        devices,
    )


def describe(t: TabPFN, *, plugin: bool = False) -> str:
    """The TabPFN in use and where it was set, for `doctor` and `configure --show`.

    `plugin`: said in Claude Code, where the setting is changed with `/af configure`.
    """
    if not t.server:
        if t.source == "variable":
            return f"the Prior Labs TabPFN API ({URL_VARIABLE}={API})"
        return "the Prior Labs TabPFN API"
    if t.source == "variable":
        where = f"set by {URL_VARIABLE}"
    else:
        where = f"set with {CONFIGURE if plugin else CONFIGURE_SHELL}"
    return f"your TabPFN server at {t.url} ({where})"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: a server's health is its own answer, not another's."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# The environment's proxies and NO_PROXY apply, as they do to the predictions
# (`tabpfn_client.hosted` sends them with httpx, which reads the same variables).
_OPENER = urllib.request.build_opener(_NoRedirect)


def _read() -> dict:
    """The settings file's content; {} when there is none or it cannot be read."""
    try:
        settings = json.loads(config_file().read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def _write(settings: dict) -> Path:
    """Write the settings, readable by the user alone, whole or not at all."""
    path = config_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(settings, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
