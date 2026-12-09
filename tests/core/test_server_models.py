"""TabPFN on the user's own server: `get_model()` with a TabPFN server set.

The requests go over real HTTP to a fake server (`tests/fake_tabpfn_server.py`),
through `tabpfn_client.hosted`, as they would to a TabPFN container.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import autofit.core.models as models
from autofit import settings
from autofit.core import server_cv, usage
from autofit.core.models import ServerError, get_model
from tests.fake_tabpfn_server import Answer, FakeServer, fake_tabpfn_server

X = pd.DataFrame(
    {
        "a": [0.1, 0.5, np.nan, 0.9, 0.3, 0.7],
        "region": ["n", "s", "n", "e", "s", "n"],
        "w": [1.0, 2.0, 1.0, 1.0, 3.0, 1.0],
    }
)
y = pd.Series(["no", "yes", "no", "yes", "no", "yes"])


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    """A fake TabPFN server, set as the one Autofit uses; no waits between retries."""
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    with fake_tabpfn_server() as fake:
        monkeypatch.setenv(settings.URL_VARIABLE, fake.url)
        yield fake


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test_get_model__server_set__the_server_model_with_autofits_settings(
    server: FakeServer, name: str
) -> None:
    model = get_model(name)
    params = model.get_params()

    assert isinstance(model, models.allowed_model_classes())
    assert type(model) is models.SERVER_MODEL_REGISTRY[name]
    assert params["model_version"] == "v4" and params["tabpfn_systems"] == []
    assert params["n_estimators"] == 4 and params["payload_format"] == "parquet"
    assert params["model_path"] is None and "endpoint_url" not in params
    assert not server_cv.supported(Pipeline([("model", model)]))


def test_predict__what_the_server_gets__autofits_request(server: FakeServer) -> None:
    server.prediction = [0.25, 0.75]
    model = get_model(
        "tabpfn",
        categorical_features=["region"],
        sample_weight_column="w",
        softmax_temperature=0.9,
    )
    model.fit(X, y)
    proba = model.predict_proba(X.iloc[:2])

    sent = server.requests[0]
    config = sent["task_config"]["tabpfn_config"]
    assert proba.shape == (2, 2)
    assert sent["model_version"] == "v4" and sent["tabpfn_systems"] == []
    assert config["categorical_features_indices"] == [1]  # `w` is not a feature
    assert config["softmax_temperature"] == 0.9
    assert config["inference_config"] == {
        "TRANSFORM_TEXT": False,
        "TRANSFORM_DATES": False,
    }
    assert "model_path" not in config and "presets" not in config
    assert sent["sample_weight"] == [1.0, 2.0, 1.0, 1.0, 3.0, 1.0]
    assert "Authorization" not in server.headers[0]


def test_predict__presets_and_output_type__sent_to_the_server(
    server: FakeServer,
) -> None:
    model = get_model("tabpfn-regressor", presets="zero_inflated", output_type="median")
    model.fit(X[["a"]], np.arange(6.0))
    model.predict(X[["a"]])

    sent = server.requests[0]["task_config"]
    assert sent["tabpfn_config"]["presets"] == "zero_inflated"
    assert sent["predict_params"]["output_type"] == "median"


def test_pickle__keeps_no_address__predicts_on_the_server_set_where_it_runs(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = Pipeline([("id", FunctionTransformer()), ("model", get_model("tabpfn"))])
    pipeline.fit(X[["a"]], y)
    blob = pickle.dumps(clone(pipeline).fit(X[["a"]], y))
    assert server.url.encode() not in blob and b"127.0.0.1" not in blob

    with fake_tabpfn_server() as moved:
        monkeypatch.setenv(settings.URL_VARIABLE, moved.url)
        pickle.loads(blob).predict(X[["a"]])
    assert len(moved.requests) == 1 and not server.requests


def test_predict__busy_server__retried_as_its_retry_after_asks(
    server: FakeServer,
) -> None:
    busy = Answer(503, {"message": "at the request limit"}, {"Retry-After": "1"})
    server.answers = [busy, busy]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    assert len(model.predict(X[["a"]])) == 6
    assert len(server.requests) == 3


def test_predict__refused_request__a_server_error_with_its_message_at_once(
    server: FakeServer,
) -> None:
    server.answers = [
        Answer(422, {"message": "Config overrides not allowed for: model_path"})
    ]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    assert str(e.value) == (
        f"the TabPFN server at {server.url} answered HTTP 422: Config overrides not "
        "allowed for: model_path"
    )
    assert len(server.requests) == 1


def test_predict__server_fails_the_request__not_retried(
    server: FakeServer,
) -> None:
    server.answers = [Answer(500, ["out of memory"])]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    # A body that is JSON but not an object: its text is the reason.
    assert str(e.value) == (
        f'the TabPFN server at {server.url} answered HTTP 500: ["out of memory"]'
    )
    assert len(server.requests) == 1


def test_call_with_retry__server_timeout__not_sent_again() -> None:
    calls: list[bool] = []

    def fit() -> None:
        calls.append(True)
        raise httpx.ReadTimeout("the fit took longer than timeout_s")

    with pytest.raises(httpx.ReadTimeout):
        models._call_with_retry(fit, server=True)
    assert len(calls) == 1


def test_predict__server_down__a_few_tries_then_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    monkeypatch.setenv(settings.URL_VARIABLE, "http://127.0.0.1:9")
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(
        ServerError, match=r"^no answer from the TabPFN server at http://127.0.0.1:9"
    ):
        model.predict(X[["a"]])


def test_api_model__with_a_server_set__refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_model = get_model("tabpfn-regressor")  # no server set yet: the API's
    monkeypatch.setenv(settings.URL_VARIABLE, "http://gpu-box:8080")
    called: list[bool] = []

    with pytest.raises(ServerError, match="does not call the Prior Labs TabPFN API"):
        models._call_with_retry(lambda: called.append(True))
    assert not called
    assert isinstance(api_model, models._TabPFNRegressor)


def test_server_model__with_the_api_set__says_to_set_the_server(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))
    monkeypatch.setenv(settings.URL_VARIABLE, "api")

    with pytest.raises(ServerError, match="built on a TabPFN server"):
        model.predict(X[["a"]])


def test_usage__on_a_server__no_limit_and_no_call_to_the_api(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(usage, "_ask", lambda call: pytest.fail("asked the API"))
    assert usage.tokens_left() == usage.TokensLeft(None, None, None)
    assert usage.experiment_tokens(1000, 10, 8, 8) is None


def test_settings__the_tests_start_on_the_api(tmp_path: Path) -> None:
    # conftest keeps the user's own settings out: no test runs on their server.
    assert settings.tabpfn() == settings.TabPFN(None, "default")
