"""Which TabPFN Autofit uses (`autofit.settings`) and `autofit configure`."""

from __future__ import annotations

import json
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import configure, settings
from autofit.session.cli import main
from tests.fake_tabpfn_server import fake_tabpfn_server


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "autofit" / "config.json"
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(path))
    monkeypatch.delenv(settings.URL_VARIABLE, raising=False)
    return path


@pytest.mark.parametrize(
    ("text", "url"),
    [
        ("gpu-box:8080", "http://gpu-box:8080"),
        ("http://gpu-box:8080/", "http://gpu-box:8080"),
        ("http://gpu-box:8080/predict", "http://gpu-box:8080"),
        ("  https://GPU-box/health/ ", "https://gpu-box"),
        ("https://ml.corp/tabpfn/predict", "https://ml.corp/tabpfn"),
        ("http://[::1]:8080", "http://[::1]:8080"),
    ],
)
def test_normalize_url__what_autofit_adds_itself_comes_off(text: str, url: str) -> None:
    assert settings.normalize_url(text) == url


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ftp://gpu-box",
        "http://",
        "http://gpu-box:port",
        "http://gpu-box/?a=1",
        "http://user:pw@gpu-box",
    ],
)
def test_normalize_url__not_a_server_url__refused(text: str) -> None:
    with pytest.raises(ValueError):
        settings.normalize_url(text)


def test_tabpfn__the_variable_then_the_file_then_the_api(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert settings.tabpfn() == settings.TabPFN(None, "default")

    saved = settings.save_tabpfn_url("gpu-box:8080/")
    assert settings.tabpfn() == settings.TabPFN("http://gpu-box:8080", "file")
    assert saved == config_file
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o600

    monkeypatch.setenv(settings.URL_VARIABLE, "other:9000")
    assert settings.tabpfn() == settings.TabPFN("http://other:9000", "variable")
    monkeypatch.setenv(settings.URL_VARIABLE, "api")
    assert settings.tabpfn() == settings.TabPFN(None, "variable")

    monkeypatch.delenv(settings.URL_VARIABLE)
    settings.save_tabpfn_url(None)
    assert settings.tabpfn().url is None
    assert json.loads(config_file.read_text()) == {}


def test_tabpfn__a_setting_that_is_not_a_url__an_error_not_the_api(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file.parent.mkdir(parents=True)
    config_file.write_text(json.dumps({"tabpfn_url": "ftp://x"}))
    with pytest.raises(ValueError, match=r"config\.json: .*ftp://x'$"):
        settings.tabpfn()  # the callers say how to fix it, each once
    monkeypatch.setenv(settings.URL_VARIABLE, "ftp://x")
    with pytest.raises(ValueError, match=settings.URL_VARIABLE):
        settings.tabpfn()


def test_check_server__tabpfn_4_there__ok_with_what_it_serves() -> None:
    with fake_tabpfn_server(["v3.5", "v4"]) as server:
        check = settings.check_server(server.url)
    assert check.ok
    assert check.models == ["v3.5", "v4"]
    assert check.detail == "TabPFN-4 available (v3.5, v4), 2 GPUs"


def test_check_server__not_http_on_the_port__refused_not_raised() -> None:
    import socket
    import threading

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def answer_like_ssh() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.recv(1024)
            conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")

    thread = threading.Thread(target=answer_like_ssh, daemon=True)
    thread.start()
    with listener:
        check = settings.check_server(f"http://127.0.0.1:{port}")
    thread.join(timeout=5)
    assert not check.ok
    assert check.detail.startswith(f"http://127.0.0.1:{port} does not answer HTTP")


@pytest.mark.parametrize(
    "health",
    [
        {"build": {"models": "v4"}},
        {"build": ["v4"]},
        ["v4"],
    ],
)
def test_check_server__health_that_names_no_list_of_models__refused(
    health: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def read(self, _: int) -> bytes:
            return json.dumps(health).encode()

    monkeypatch.setattr(settings._OPENER, "open", lambda *a, **k: Response())
    check = settings.check_server("http://gpu-box:8080")
    assert not check.ok and "does not look like a TabPFN server" in check.detail


def test_check_server__devices_not_a_list__ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def read(self, _: int) -> bytes:
            return json.dumps({"build": {"models": ["v4"], "devices": 2}}).encode()

    monkeypatch.setattr(settings._OPENER, "open", lambda *a, **k: Response())
    check = settings.check_server("http://gpu-box:8080")
    assert check.ok and check.devices == []


def test_show__a_setting_that_is_not_a_url__shown_with_its_error_to_fix_it(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_file.parent.mkdir(parents=True)
    config_file.write_text(json.dumps({"tabpfn_url": "ftp://x"}))

    assert main(["configure", "--show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["tabpfn"] == "server" and shown["url"] is None
    assert shown["source"] == "file" and "ftp://x" in shown["error"]

    said: list[str] = []
    out = configure.ask(read=_script("1"), say=said.append)
    assert out["saved"] and said[0].startswith("✗ ") and "ftp://x" in said[0]
    assert settings.tabpfn().url is None


def test_check_server__no_tabpfn_4__refused_with_what_it_has() -> None:
    with fake_tabpfn_server(["v3.5"]) as server:
        check = settings.check_server(server.url)
    assert not check.ok
    assert (
        check.detail
        == f"{server.url} has no TabPFN-4 (it has v3.5): Autofit needs TabPFN-4"
    )


def test_check_server__an_error_or_no_answer__refused_with_why() -> None:
    with fake_tabpfn_server() as server:
        server.health_status = 503
        failing = settings.check_server(server.url)
        url = server.url
    gone = settings.check_server(url)
    assert not failing.ok and failing.detail == f"{url}/health answered HTTP 503"
    assert not gone.ok and gone.detail.startswith(f"no answer from {url}: ")


def test_configure__check_only__checks_and_saves_nothing(config_file: Path) -> None:
    with fake_tabpfn_server() as server:
        out = configure.use_server(server.url + "/predict", save=False)
    assert out["url"] == server.url and out["saved"] is False
    assert out["check"]["ok"] and out["check"]["models"] == ["v3.5", "v4"]
    assert not config_file.exists()


def test_configure__a_server_that_fails_its_check__not_saved(config_file: Path) -> None:
    with (
        fake_tabpfn_server(["v3"]) as server,
        pytest.raises(ValueError, match="no TabPFN-4"),
    ):
        configure.use_server(server.url)
    assert not config_file.exists()


def test_configure__no_check__saved_while_the_server_is_down(config_file: Path) -> None:
    out = configure.use_server("127.0.0.1:9", check=False)
    assert out["saved"] and "Not checked." in out["text"]
    assert settings.tabpfn().url == "http://127.0.0.1:9"


def test_configure__the_api__saved_and_a_sign_in_asked_for_without_one(
    config_file: Path,
) -> None:
    settings.save_tabpfn_url("gpu-box:8080")
    out = configure.use_api()
    assert out == {
        "tabpfn": "api",
        "url": None,
        "saved": True,
        "config_file": str(config_file),
        "signed_in": False,
        "text": out["text"],
    }
    assert "autofit login" in out["text"]
    assert settings.tabpfn().url is None


def test_configure__the_variable_comes_first__said_when_saving(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.URL_VARIABLE, "other:9000")
    out = configure.use_server("gpu-box:8080", check=False)
    assert "AUTOFIT_TABPFN_URL is set in this shell and comes first" in out["text"]


def _script(*answers: str) -> Callable[[str], str]:
    """`read` for `configure.ask`: the answers in turn, then the end of input."""
    queue = list(answers)

    def read(prompt: str) -> str:
        if not queue:
            raise EOFError
        return queue.pop(0)

    return read


def test_ask__own_server__asks_again_until_it_answers_then_saves(
    config_file: Path,
) -> None:
    said: list[str] = []
    with fake_tabpfn_server() as server:
        out = configure.ask(
            read=_script("2", "127.0.0.1:9", server.url), say=said.append
        )
    assert out["saved"] and out["url"] == server.url
    assert settings.tabpfn().url == server.url
    assert any(line.startswith("✗ no answer from http://127.0.0.1:9") for line in said)


def test_ask__api_without_a_sign_in__offers_it(config_file: Path) -> None:
    signed: list[bool] = []
    out = configure.ask(
        read=_script("1", ""),
        say=lambda _: None,
        sign_in=lambda: signed.append(True) or {"text": "Signed in."},
    )
    assert signed == [True]
    assert out["text"].endswith("Signed in.")


def test_ask__an_empty_url_or_the_end_of_input__changes_nothing(
    config_file: Path,
) -> None:
    assert configure.ask(read=_script("2", ""), say=lambda _: None)["saved"] is False
    assert (
        configure.ask(read=_script(), say=lambda _: None)["text"] == "Nothing changed."
    )
    assert not config_file.exists()


def test__main__configure_json__the_card_and_claude_read_it(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with fake_tabpfn_server() as server:
        assert main(["configure", "--tabpfn-url", server.url, "--json"]) == 0
        saved = json.loads(capsys.readouterr().out)
        assert main(["configure", "--show", "--json"]) == 0
        shown = json.loads(capsys.readouterr().out)
    assert saved["saved"] and saved["check"]["detail"].startswith("TabPFN-4 available")
    assert shown["tabpfn"] == "server" and shown["source"] == "file"
    assert shown["url"] == server.url


def test__main__configure_a_failed_check__exit_1_and_the_reason(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["configure", "--tabpfn-url", "127.0.0.1:9", "--check-only", "--json"])
        == 1
    )
    assert json.loads(capsys.readouterr().out)["error"].startswith(
        "no answer from http://127.0.0.1:9"
    )


def test__main__configure_without_a_flag_or_a_terminal__says_which_flag(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["configure", "--json"]) == 1
    assert "--tabpfn-url" in json.loads(capsys.readouterr().out)["error"]
    assert main(["configure", "--check-only", "--json"]) == 1
