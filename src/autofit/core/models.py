"""Model registry and the TabPFN estimator wrappers used by Autofit.

TabPFN runs either through the Prior Labs TabPFN API (`tabpfn_client`) or on the
user's own TabPFN server (`tabpfn_client.hosted`), as `autofit.settings` says:
`get_model()` builds the estimator for the one in use.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import random
import re
import threading
import time
from collections.abc import Iterator
from typing import Callable, Self, TypeVar

import httpx
import numpy as np
import pandas as pd
import pydantic
import tabpfn_client
from numpy.typing import ArrayLike
from tabpfn_client import TabPFNClassifier, TabPFNRegressor
from tabpfn_client import options as tabpfn_client_options
from tabpfn_client.errors import RetryableServerError
from tabpfn_client.hosted import TabPFNClassifier as ServerTabPFNClassifier
from tabpfn_client.hosted import TabPFNRegressor as ServerTabPFNRegressor

from autofit import settings
from autofit.prerequisites import (
    NO_TOKEN,
    TOKEN_NOT_VALID,
    tabpfn_token,
    token_well_formed,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# The facts of the TabPFN model Autofit builds on. The prompt and setup runs are
# built from these; the guidance and the skill state them in prose, and a test
# checks that they agree.
#
# The model's name, as the agent and the user read it.
MODEL_NAME = "TabPFN-4"
# Vanilla checkpoint: `paper_version=True` turns off the server-side
# preprocessing and text systems, so the agent's pipeline owns all feature work.
MODEL_PATH = "v4_default"
# The ensemble size of every model Autofit builds: the checkpoint's own count,
# one estimator per default preprocessing pipeline.
N_ESTIMATORS = 4
# The checkpoint's feature cap per estimator; a wider table is spread across
# the estimators.
MAX_FEATURES_PER_ESTIMATOR = 2048

# The client raises a 429, 500 or 529 as a plain `RuntimeError`; a 429 on the
# streamed fit endpoint arrives without the "[HTTP 429]" prefix. An upload whose
# signed URL expired while a chunk write stalled also arrives as a plain
# `RuntimeError` ("GCS upload permanently failed ... ExpiredToken"); calling
# again asks the API for fresh URLs.
_EXPIRED_URL = re.compile(r"ExpiredToken")
_RETRYABLE_PATTERN = re.compile(
    r"\[HTTP (429|500|529)\]|Rate limit exceeded|" + _EXPIRED_URL.pattern
)
# Expired upload URLs retried before the error stands: when the uplink is the
# cause, each retry uploads the same data under the same load.
_MAX_EXPIRED_RETRIES = 2
# How long one chunk's upload may take. Over TLS the timeout covers the whole
# chunk, not a stall, so it stays under the signed upload URL's lifetime (about
# an hour), past which the upload fails anyway; the client allows two hours.
# Kept when TABPFN_CLIENT_UPLOAD_TIMEOUT is set.
_UPLOAD_TIMEOUT_S = 3000.0
# A rate-limited request says when the API's window has room again.
_RETRY_IN = re.compile(r"Retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
# The account's daily or monthly token budget is used up: also an HTTP 429, but
# retrying does not help before it resets ("[HTTP 429] Daily usage limit reached.
# Your daily limit is 5000000 tokens. Resets at 2026-11-28 00:00:00 UTC. ...").
# A request rate limit says "Retry in 43s" instead.
_USAGE_LIMIT = re.compile(r"usage limit reached|resets at", re.IGNORECASE)
_USAGE_LIMIT_TEXT = re.compile(
    r"\[HTTP 429\]\s*(.*?)(?:\s*Report trace ID.*)?$", re.IGNORECASE | re.DOTALL
)
_MAX_RETRIES = 15
_BACKOFF_BASE_S = 2.0
_BACKOFF_CAP_S = 300.0
# A TabPFN server that refuses the connection is down, not busy: a few tries
# ride out a restart, and the experiment then says so instead of waiting an hour.
_MAX_SERVER_CONNECT_RETRIES = 3
# The statuses a TabPFN server answers when it is busy or restarting: it is at its
# request limit (429, 503 with `Retry-After`), or a proxy in front of it is (502,
# 504). A 500 is the server failing on this request, which a retry fails again.
_SERVER_RETRYABLE = frozenset({429, 502, 503, 504})
# How long one request to a TabPFN server may take: the fit runs within it, and
# a large table fits for minutes. A request that takes longer is not sent again.
_SERVER_TIMEOUT_S = 3600.0

_waiting_lock = threading.Lock()
_waiting = 0
# The event that ends the calls of this thread's experiment (`cancel_scope`).
_scope = threading.local()


class Canceled(Exception):
    """The experiment an API call belongs to has ended (timed out or failed)."""


class UsageLimitReached(RuntimeError):
    """The TabPFN API refused a call: the account's token budget is used up."""


class ServerError(RuntimeError):
    """The user's TabPFN server refused a request or did not answer."""


def _usage_limit(error: Exception) -> UsageLimitReached | None:
    """The API's usage-limit refusal as `UsageLimitReached`, else None."""
    text = str(error)
    if not (isinstance(error, RuntimeError) and _USAGE_LIMIT.search(text)):
        return None
    match = _USAGE_LIMIT_TEXT.search(text)
    reason = (match.group(1) if match else text).strip().rstrip(".")
    return UsageLimitReached(f"the TabPFN API's token limit is used up: {reason}")


@contextlib.contextmanager
def cancel_scope(event: threading.Event) -> Iterator[None]:
    """API calls in this thread give up once `event` is set: no retry, no backoff.

    A call already in flight still finishes; its result is not waited for.
    """
    previous = getattr(_scope, "event", None)
    _scope.event = event
    try:
        yield
    finally:
        _scope.event = previous


def api_waiting() -> bool:
    """Whether any thread in this process is backing off from the API right now."""
    return _waiting > 0


@contextlib.contextmanager
def _backing_off() -> Iterator[None]:
    global _waiting
    with _waiting_lock:
        _waiting += 1
    try:
        yield
    finally:
        with _waiting_lock:
            _waiting -= 1


def _is_retryable(error: Exception) -> bool:
    """HTTP 429/500/502/503/504/529, an empty response, a network error, an expired URL.

    The client raises a 429, 500 or 529 as a plain `RuntimeError` and never retries
    it, and retries a 502/503/504 only once, without waiting. An overloaded server
    can also answer a fit or predict with an empty body, which fails the client's
    validation of the `...Response` model. A network failure is a failed or timed
    out connect, read or write, or a connection dropped mid-response, as happens
    when many requests run at once behind a NAT or proxy with few free ports. An
    upload retried after its signed URL expired fails for good in the client;
    the next call gets new URLs.
    """
    if isinstance(
        error,
        (
            httpx.NetworkError,
            httpx.TimeoutException,
            httpx.RemoteProtocolError,
            RetryableServerError,
        ),
    ):
        return True
    if isinstance(error, pydantic.ValidationError):
        return error.title.endswith("Response")
    return isinstance(error, RuntimeError) and bool(
        _RETRYABLE_PATTERN.search(str(error))
    )


def _asked_wait_s(error: Exception) -> float | None:
    """The wait the API asked for: a `Retry-After` header, or "Retry in 17s"."""
    response = getattr(error, "response", None)
    header = getattr(response, "headers", {}).get("retry-after") if response else None
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = _RETRY_IN.search(str(error))
    return float(match.group(1)) if match else None


_auth_lock = threading.Lock()
# The token handed to the client; None until the first call.
_token_in_use: str | None = None


def _authorize() -> None:
    """Hand the client the token once per process, without its token check.

    The client's own lazy `init()` validates the token on first use in every
    thread at once. One failed check (a transient 5xx) discards the
    token process-wide, and every later call in that process answers 401.

    Every call to the TabPFN API passes here, so this is where it is refused
    while a TabPFN server is set: Autofit then never calls the API.
    """
    _refuse_api_with_server()
    with _auth_lock:
        if _token_in_use is None:
            _use_token()


def _reauthorize(refused: str | None) -> bool:
    """After a 401 on the token `refused`, whether a newer one is in use now.

    A token from `autofit login` expires or is signed out while a session runs;
    the user then signs in again, and the running processes take the new token.
    Another thread may have taken it first: then this call retries on it too.
    False when the saved token is that same one, missing or malformed: the 401
    stands.
    """
    with _auth_lock:
        if _token_in_use != refused:
            return True
        token = tabpfn_token()
        if not token or token == refused or not token_well_formed(token):
            return False
        _use_token()
        return True


def _use_token() -> None:
    """Hand the client the current token; the caller holds `_auth_lock`."""
    global _token_in_use
    token = tabpfn_token()
    if not token:
        raise RuntimeError(f"{NO_TOKEN}.")
    # The client would put it in a header, and the header error quotes it.
    if not token_well_formed(token):
        raise RuntimeError(TOKEN_NOT_VALID)
    # The client reads the option on every upload.
    opts = tabpfn_client_options.get_opts()
    if "TABPFN_CLIENT_UPLOAD_TIMEOUT" not in opts.model_fields_set:
        opts.TABPFN_CLIENT_UPLOAD_TIMEOUT = _UPLOAD_TIMEOUT_S
    tabpfn_client.set_access_token(token)
    _token_in_use = token


def _refuse_api_with_server() -> None:
    """Raise when a TabPFN server is set: Autofit then never calls the TabPFN API."""
    in_use = settings.tabpfn()
    if in_use.server:
        raise ServerError(
            f"Autofit uses {settings.describe(in_use)} and does not call the Prior "
            "Labs TabPFN API while it is set; this model was built on the API. To "
            f"use it, switch back with {settings.how_to_configure(' --tabpfn-api')}."
        )


def _server_url() -> str:
    """The URL of the TabPFN server in use (`autofit.settings`).

    Raises:
        ServerError: When none is set: this model was built on a TabPFN server.
    """
    in_use = settings.tabpfn()
    if not in_use.server:
        raise ServerError(
            "this model was built on a TabPFN server, and Autofit is set to use "
            "the Prior Labs TabPFN API: set the server with "
            f"{settings.how_to_configure(' --tabpfn-url <URL>')}."
        )
    return str(in_use.url)


def _server_retryable(error: Exception) -> bool:
    """Whether a TabPFN server's error is it busy or restarting, worth a retry.

    A status in `_SERVER_RETRYABLE`, or no connection (`_call_with_retry` tries
    that only a few times). Not a timeout: the request ran the fit, which a retry
    runs again from the start.
    """
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _SERVER_RETRYABLE
    return isinstance(error, httpx.ConnectError)


def _server_error(error: Exception, url: str) -> ServerError | None:
    """A TabPFN server's refusal or silence as a `ServerError` that says why."""
    if isinstance(error, httpx.HTTPStatusError):
        response = error.response
        try:
            body = response.json()
        except ValueError:
            body = None
        reason = (
            (body.get("message") or body.get("detail"))
            if isinstance(body, dict)
            else None
        )
        if not isinstance(reason, str) or not reason:
            reason = response.text.strip()[:500] or response.reason_phrase
        return ServerError(
            f"the TabPFN server at {url} answered HTTP {response.status_code}: {reason}"
        )
    if isinstance(error, (httpx.NetworkError, httpx.TimeoutException)):
        return ServerError(f"no answer from the TabPFN server at {url}: {error}")
    return None


def _call_server(fn: Callable[[], T]) -> T:
    """Run a request to the TabPFN server, as `_call_with_retry` does for the API.

    No token and no sign-in. A busy or restarting server's 429, 502, 503 or 504 is
    retried with backoff, waiting at least as long as its `Retry-After` asks; a
    refused connection only a few times; nothing else. What is left is raised as a
    `ServerError` naming the server and its reason.
    """
    url = _server_url()
    try:
        return _call_with_retry(fn, server=True)
    except Exception as e:
        error = _server_error(e, url)
        if error is None:
            raise
        raise error from e


def _call_with_retry(fn: Callable[[], T], *, server: bool = False) -> T:
    """Run an API call, retrying rate limits and transient failures with backoff.

    The API limits a moving average of requests, so exponential backoff with
    jitter spreads the retries of many clients into the quieter periods; a refusal
    that says when to retry waits at least that long, up to the backoff cap.
    The API refusing the token (HTTP 401) is retried once if a newer token is
    there (a new `autofit login`), else raises `TOKEN_NOT_VALID`; a used-up
    token budget (a 429 that says so) raises `UsageLimitReached` at once: no
    retry gets through before it resets. Every other error propagates
    unchanged. Once the experiment has ended
    (`cancel_scope`), no further attempt is made and the backoff ends early.

    With `server`, the call goes to the user's TabPFN server (`_call_server`): no
    token is handed over and no usage limit applies; only `_server_retryable`
    errors are retried, and a refused connection only a few times.
    """
    if not server:
        _authorize()
    target = "TabPFN server" if server else "TabPFN API"
    retryable = _server_retryable if server else _is_retryable
    cancel = getattr(_scope, "event", None)
    expired = 0
    reauthorized = False
    attempt = 0
    while True:
        if cancel is not None and cancel.is_set():
            raise Canceled(f"the experiment ended; this {target} call is not made")
        used = _token_in_use
        try:
            return fn()
        except Exception as e:
            if server and isinstance(e, httpx.ConnectError):
                if attempt + 1 >= _MAX_SERVER_CONNECT_RETRIES:
                    raise
            elif not server and isinstance(e, RuntimeError) and "[HTTP 401]" in str(e):
                if not reauthorized and _reauthorize(used):
                    reauthorized = True
                    continue
                raise RuntimeError(TOKEN_NOT_VALID) from e
            limit = None if server else _usage_limit(e)
            if limit is not None:
                raise limit from e
            if not retryable(e) or attempt == _MAX_RETRIES:
                raise
            if _EXPIRED_URL.search(str(e)):
                expired += 1
                if expired > _MAX_EXPIRED_RETRIES:
                    raise
            ceiling = min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * 2**attempt)
            wait = random.uniform(ceiling / 2, ceiling)
            asked = _asked_wait_s(e)
            if asked is not None:
                wait = max(wait, min(asked, _BACKOFF_CAP_S))
            logger.warning("%s call failed (%s); retrying in %.1fs", target, e, wait)
            with _backing_off():
                if cancel is not None:
                    cancel.wait(wait)
                else:
                    time.sleep(wait)
            attempt += 1


class _CategoricalFeaturesMixin:
    """Resolve categorical_features (column names) to indices at fit time.

    TabPFN only treats a column as categorical when its position is given via
    categorical_features_indices — dtype is ignored (it arrays the frame before
    modality detection). Column *positions* are fragile across feature
    engineering and across the CSV/in-memory boundary, so Autofit carries the
    decision as column *names* in this parameter. It rides with the pipeline
    (a real, pickled/cloned param), so the agent's CV runs and the final retrain
    mark exactly the same columns. Names are resolved against the frame the model
    actually receives at fit; the effective indices are set only for that fit and
    the constructor value restored afterwards so sklearn.clone stays clean.
    """

    def _resolve_categorical_indices(self, X: ArrayLike) -> list[int] | None:
        names = getattr(self, "categorical_features", None)
        if not names or not isinstance(X, pd.DataFrame):
            return None
        cols = list(X.columns)
        missing = [n for n in names if n not in cols]
        if missing:
            logger.warning(
                "categorical_features %s not found in the frame passed to the "
                "model; ignoring them.",
                missing,
            )
        idx = [cols.index(n) for n in names if n in cols]
        return idx or None

    def fit(self, X: ArrayLike, y: ArrayLike, *args, **kwargs) -> Self:
        # A fitted attribute, not a parameter: clone stays clean, and predict
        # sends the same indices as fit (`_get_tabpfn_config`).
        self.categorical_indices_ = self._resolve_categorical_indices(X)
        return super().fit(X, y, *args, **kwargs)

    def _get_tabpfn_config(self) -> object:
        """The API client's config, with the indices the last fit resolved.

        The client builds it from the parameters at fit and again at every
        predict; the server reads the categorical columns from each.
        """
        return self._with_resolved_indices(super()._get_tabpfn_config)

    def _build_tabpfn_config(self) -> dict:
        """The TabPFN server client's config, with the indices the last fit resolved.

        `tabpfn_client.hosted` builds it at every predict, which also fits.
        """
        return self._with_resolved_indices(super()._build_tabpfn_config)

    def _with_resolved_indices(self, build: Callable[[], T]) -> T:
        """`build()` with `categorical_features_indices` set to the resolved ones."""
        idx = getattr(self, "categorical_indices_", None)
        if idx is None or self.categorical_features_indices is not None:
            return build()
        self.categorical_features_indices = idx
        try:
            return build()
        finally:
            self.categorical_features_indices = None


class _RowWeightsMixin:
    """Take the row weights from columns of the frame the model receives.

    `sample_weight_column` and `label_reliability_column` name columns that a step
    before the model adds, fitted on each fold's training rows only. At fit they
    are taken out of the features and passed to the API as `sample_weight` and
    `label_reliability`; at predict they are dropped. So the local folds, the
    server-side CV, the final retrain and predict all weight the same rows the
    same way, and a weight never reaches the model as a feature.
    """

    # Class defaults: a pipeline pickled before these parameters existed still
    # clones.
    sample_weight_column: str | None = None
    label_reliability_column: str | None = None

    def weight_columns(self) -> dict[str, str]:
        """The weight columns set, by the `fit` argument each fills."""
        columns = {
            "sample_weight": self.sample_weight_column,
            "label_reliability": self.label_reliability_column,
        }
        return {param: column for param, column in columns.items() if column}

    def split_row_weights(
        self, X: ArrayLike
    ) -> tuple[ArrayLike, dict[str, np.ndarray]]:
        """The features without the weight columns, and the weights by argument.

        Raises:
            ValueError: If a weight column is set and `X` is not a frame that
                holds it.
        """
        columns = self.weight_columns()
        if not columns:
            return X, {}
        have = X.columns if isinstance(X, pd.DataFrame) else []
        missing = [c for c in columns.values() if c not in have]
        if missing:
            raise ValueError(
                f"Weight column(s) {missing} are not in the frame the model "
                "receives. A step before the model must add them, and the steps "
                "must pass a pandas DataFrame on."
            )
        weights = {
            param: X[column].to_numpy(dtype=float) for param, column in columns.items()
        }
        return self.drop_row_weights(X), weights

    def drop_row_weights(self, X: ArrayLike) -> ArrayLike:
        """The features without the weight columns, for prediction."""
        if not isinstance(X, pd.DataFrame):
            return X
        return X.drop(columns=list(self.weight_columns().values()), errors="ignore")

    def fit(self, X: ArrayLike, y: ArrayLike, *args, **kwargs) -> Self:
        X, weights = self.split_row_weights(X)
        return super().fit(X, y, *args, **weights, **kwargs)

    def predict(self, X: ArrayLike, *args, **kwargs) -> np.ndarray | list[np.ndarray]:
        return super().predict(self.drop_row_weights(X), *args, **kwargs)


class _RetryMixin:
    """Retry the estimator's fit and predict calls to TabPFN (`_call`)."""

    # How a call reaches TabPFN: the API, or the user's server (`_ServerMixin`).
    _call = staticmethod(_call_with_retry)

    def fit(self, X: ArrayLike, y: ArrayLike, *args, **kwargs) -> Self:
        base = super()
        return self._call(lambda: base.fit(X, y, *args, **kwargs))

    def predict(self, X: ArrayLike, *args, **kwargs) -> np.ndarray | list[np.ndarray]:
        base = super()
        return self._call(lambda: base.predict(X, *args, **kwargs))


class _ServerMixin(_RetryMixin):
    """Run the estimator on the user's TabPFN server (`tabpfn_client.hosted`).

    The server's URL is read when a request is sent (`autofit.settings`), never
    kept on the estimator: a saved model holds no address, and predicts on the
    server set where it runs. `presets` goes into the request's config, which the
    hosted client does not send itself.
    """

    _call = staticmethod(_call_server)
    presets: str | list[str] | None = None

    def __init__(self, *, presets: str | list[str] | None = None, **kwargs):
        super().__init__(endpoint_url=None, **kwargs)
        self.presets = presets

    @property
    def endpoint_url(self) -> str:
        return _server_url() + settings.PREDICT_PATH

    @endpoint_url.setter
    def endpoint_url(self, value: object) -> None:
        """Ignored: `tabpfn_client.hosted` sets it, and the server is read anew."""

    def _build_tabpfn_config(self) -> dict:
        config = super()._build_tabpfn_config()
        if self.presets:
            config["presets"] = self.presets
        return config


class _AutofitParamsMixin(_RowWeightsMixin, _CategoricalFeaturesMixin):
    """The parameters Autofit adds to the client's estimators.

    A subclass names all its parameters in `_PARAMS` (`_param_names`): its
    `__init__` takes the client's as keywords, which sklearn cannot read.
    """

    _PARAMS: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        categorical_features: list[str] | None = None,
        sample_weight_column: str | None = None,
        label_reliability_column: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.categorical_features = categorical_features
        self.sample_weight_column = sample_weight_column
        self.label_reliability_column = label_reliability_column

    @classmethod
    def _get_param_names(cls) -> list[str]:
        return list(cls._PARAMS)


class _ProbaMixin:
    """`predict_proba` as `predict`: without the weight columns, through `_call`."""

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        base = super()
        X = self.drop_row_weights(X)
        return self._call(lambda: base.predict_proba(X))


class _OutputTypeMixin:
    """A regressor's `output_type`: "mean" or "median", or None for the metric's.

    It is the experiment's own aggregation of the predictive distribution.
    `evaluate()` writes the resolved value here before it saves the pipeline
    (`autofit.core.metrics.regression_output_type`), so every later predict
    uses it. It is not sent with the fit.
    """

    def __init__(self, *, output_type: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.output_type = output_type

    def predict(
        self, X: ArrayLike, output_type: str | None = None, **kwargs
    ) -> np.ndarray | list[np.ndarray]:
        return super().predict(
            X, output_type=output_type or self.output_type or "mean", **kwargs
        )


def _param_names(client: type, *added: str) -> tuple[str, ...]:
    """An estimator's parameters: the client's, then those Autofit adds.

    Not a server's address and credentials, which are read at each request
    (`_ServerMixin`).
    """
    left_out = {"self", "endpoint_url", "api_key", "extra_headers"}
    own = inspect.signature(client.__init__).parameters
    return (
        *(p for p in own if p not in left_out),
        "categorical_features",
        "sample_weight_column",
        "label_reliability_column",
        *added,
    )


class _TabPFNClassifier(
    _AutofitParamsMixin, _ProbaMixin, _RetryMixin, TabPFNClassifier
):
    """TabPFNClassifier with categorical_features (names) and weight columns."""

    _PARAMS = _param_names(TabPFNClassifier)


class _TabPFNRegressor(
    _OutputTypeMixin, _AutofitParamsMixin, _RetryMixin, TabPFNRegressor
):
    """TabPFNRegressor with categorical_features, weight columns and output_type."""

    _PARAMS = _param_names(TabPFNRegressor, "output_type")


class _ServerTabPFNClassifier(
    _AutofitParamsMixin, _ProbaMixin, _ServerMixin, ServerTabPFNClassifier
):
    """`_TabPFNClassifier` on the user's TabPFN server, with `presets`."""

    _PARAMS = _param_names(ServerTabPFNClassifier, "presets")


class _ServerTabPFNRegressor(
    _OutputTypeMixin, _AutofitParamsMixin, _ServerMixin, ServerTabPFNRegressor
):
    """`_TabPFNRegressor` on the user's TabPFN server, with `presets`."""

    _PARAMS = _param_names(ServerTabPFNRegressor, "presets", "output_type")


MODEL_REGISTRY: dict[str, type] = {
    "tabpfn": _TabPFNClassifier,
    "tabpfn-regressor": _TabPFNRegressor,
}
# The same models on the user's TabPFN server (`autofit.settings`).
SERVER_MODEL_REGISTRY: dict[str, type] = {
    "tabpfn": _ServerTabPFNClassifier,
    "tabpfn-regressor": _ServerTabPFNRegressor,
}


def model_names() -> list[str]:
    """All valid model names."""
    return list(MODEL_REGISTRY)


def allowed_model_classes() -> tuple[type, ...]:
    """Allowed final-estimator classes: on the TabPFN API or a TabPFN server."""
    return (*MODEL_REGISTRY.values(), *SERVER_MODEL_REGISTRY.values())


def _sample_seed() -> int:
    """Fresh TabPFN seed for one constructed model.

    Sampled per `get_model` call, so every experiment fits with its own seed
    while all of that experiment's folds share it (`sklearn.clone` copies the
    drawn value). A fixed seed across experiments lets the search overfit one
    seed's quirks and gives ensemble members identical augmentation. The drawn
    value lands in the experiment's logged params, keeping a specific run
    reproducible.
    """
    return random.randint(0, 2**31 - 1)


def _disable_tabpfn_feature_expansion(kwargs: dict) -> None:
    """Turn off TabPFN's text and date expansion unless the caller sets it.

    The checkpoint enables both. The agent builds text and date features in
    its own pipeline, so a checkpoint default must not change the inputs silently.
    """
    config = dict(kwargs.get("inference_config") or {})
    config.setdefault("TRANSFORM_TEXT", False)
    config.setdefault("TRANSFORM_DATES", False)
    kwargs["inference_config"] = config


def _check_fixed_settings(kwargs: dict) -> None:
    """Refuse the settings Autofit keeps fixed, before they reach the API.

    The ensemble size sets every experiment's cost and keeps scores comparable;
    the fingerprint feature stays off.
    """
    n_estimators = kwargs.get("n_estimators", N_ESTIMATORS)
    if n_estimators != N_ESTIMATORS:
        raise ValueError(
            f"n_estimators is fixed at {N_ESTIMATORS}; got {n_estimators}. "
            "Leave it out of get_model()."
        )
    if (kwargs.get("inference_config") or {}).get("FINGERPRINT_FEATURE"):
        raise ValueError(
            "FINGERPRINT_FEATURE stays off. Leave it out of inference_config."
        )
    presets = kwargs.get("presets") or []
    if "grouped" in ([presets] if isinstance(presets, str) else list(presets)) or (
        kwargs.get("group_col") is not None
    ):
        raise ValueError(
            "The `grouped` preset and `group_col` are not available: they pool the "
            "predictions of rows predicted together, so one row at a time gets a "
            "different prediction than cross-validation scored. Use "
            "`zero_inflated` alone, or learn per-group features in a step's `fit()`."
        )


def get_model(
    name: str, **kwargs
) -> (
    _TabPFNClassifier
    | _TabPFNRegressor
    | _ServerTabPFNClassifier
    | _ServerTabPFNRegressor
):
    """Instantiate an allowed model by name with optional hyperparameters.

    categorical_features (a list of column names) marks which columns TabPFN
    should treat as categorical; it is resolved to positions at fit time.
    output_type ("mean" or "median", regressor only) aggregates the predictive
    distribution in place of the metric's default.
    sample_weight_column and label_reliability_column name columns, added by a
    step before the model, that hold each training row's weights
    (`_RowWeightsMixin`).
    n_estimators and FINGERPRINT_FEATURE are fixed: any other value is refused.

    The model runs where `autofit.settings` says: on the TabPFN API, or on the
    user's TabPFN server, with the same settings.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {model_names()}")
    _check_fixed_settings(kwargs)
    if "output_type" in kwargs and name != "tabpfn-regressor":
        raise ValueError(
            "output_type is for regression only: use get_model('tabpfn-regressor')"
        )
    kwargs["n_estimators"] = N_ESTIMATORS
    kwargs.setdefault("random_state", _sample_seed())
    kwargs.setdefault("softmax_temperature", 1.0)
    kwargs.setdefault("average_before_softmax", True)
    _disable_tabpfn_feature_expansion(kwargs)
    if settings.tabpfn().server:
        # A server picks its checkpoint by version and refuses `model_path`; no
        # systems around the model is its form of `paper_version`, and it keeps
        # its own pretraining limits. Parquet carries missing values exactly.
        kwargs["model_version"] = settings.SERVER_MODEL
        kwargs["tabpfn_systems"] = []
        kwargs["payload_format"] = "parquet"
        kwargs.setdefault("timeout_s", _SERVER_TIMEOUT_S)
        return SERVER_MODEL_REGISTRY[name](**kwargs)
    kwargs["model_path"] = MODEL_PATH
    kwargs["paper_version"] = True
    kwargs["ignore_pretraining_limits"] = True
    return MODEL_REGISTRY[name](**kwargs)
