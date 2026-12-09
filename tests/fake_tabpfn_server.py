"""A TabPFN server on localhost for tests: `/health` and `/predict`, over real HTTP.

It answers `/health` as a TabPFN container does (`build.models`), and each
`/predict` with the next of the answers the test queued, else a 200 of the
right shape: for a classifier the training labels' prior (or its most frequent
label), for a regressor their mean, unless the test sets `prediction`. Every
predict request is kept, its JSON part parsed (`requests`), so a test can check
what the client sent.
"""

from __future__ import annotations

import email.parser
import email.policy
import io
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd


@dataclass
class Answer:
    """One queued answer to a predict: a status, a JSON body and headers."""

    status: int
    body: dict | list
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeServer:
    url: str
    models: list[str]
    health_status: int = 200
    # Queued answers to predicts, first in first out; then `predict_answer`.
    answers: list[Answer] = field(default_factory=list)
    # What a predict gets once the queue is empty, one per test row; None: the
    # training labels' prior or mean (`_prediction`).
    prediction: object = None
    requests: list[dict] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)


def _parts(content_type: str, body: bytes) -> dict[str, bytes]:
    """A multipart body's parts by name."""
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body
    )
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(
            decode=True
        )
        for part in message.iter_parts()
    }


def _prediction(task_config: dict, labels: pd.Series) -> object:
    """One row's answer from the training labels alone, as the request asks it."""
    if task_config["task"] == "regression":
        return float(labels.mean())
    prior = labels.value_counts(normalize=True).sort_index()
    if task_config["predict_params"]["output_type"] == "probas":
        return [float(p) for p in prior]
    top = prior.idxmax()
    return top.item() if hasattr(top, "item") else top


def _handler(server: FakeServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # quiet
            pass

        def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send(404, {"message": "not found"})
                return
            self._send(
                server.health_status,
                {
                    "is_alive": True,
                    "build": {
                        "models": server.models,
                        "default_model": server.models[-1] if server.models else None,
                        "devices": ["cuda:0", "cuda:1"],
                    },
                },
            )

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            content_type = self.headers.get("Content-Type", "")
            if content_type.startswith("multipart/"):
                parts = _parts(content_type, body)
                request = json.loads(parts["request"])
                rows = len(pd.read_parquet(io.BytesIO(parts["x_test"])))
                labels = (
                    pd.read_parquet(io.BytesIO(parts["y_train"])).iloc[:, 0]
                    if "y_train" in parts
                    else pd.Series([0.0])
                )
                request["_parts"] = sorted(parts)
            else:
                request = json.loads(body)
                rows = len(request.get("X_test") or [])
                labels = pd.Series([r[0] for r in request.get("y_train") or [[0.0]]])
            server.requests.append(request)
            server.headers.append(dict(self.headers))
            if server.answers:
                answer = server.answers.pop(0)
                self._send(answer.status, answer.body, answer.headers)
                return
            one = server.prediction
            if one is None:
                one = _prediction(request["task_config"], labels)
            self._send(200, {"prediction": [one] * rows})

    return Handler


@contextmanager
def fake_tabpfn_server(models: list[str] | None = None) -> Iterator[FakeServer]:
    """A fake TabPFN server on a free port of localhost, for the `with` block."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    server = FakeServer(
        url=f"http://127.0.0.1:{httpd.server_address[1]}",
        models=["v3.5", "v4"] if models is None else models,
    )
    httpd.RequestHandlerClass = _handler(server)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        httpd.shutdown()
        httpd.server_close()
