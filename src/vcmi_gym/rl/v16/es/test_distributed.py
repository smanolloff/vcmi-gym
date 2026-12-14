import json
from dataclasses import asdict
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from threading import Thread
from typing import cast
from urllib.error import HTTPError

import pytest

from vcmi_gym.rl.v16.es import worker
from vcmi_gym.rl.v16.es.distributed import Job, JobData, PairQueue, serve
from vcmi_gym.rl.v16.es.worker import Client


def test_lease_expiry_and_order() -> None:
    """Only a live lease can complete a pair; the coordinator reduces in direction order."""
    now = 0.0
    queue: PairQueue[int] = PairQueue(10, lambda: now)
    queue.publish(1, 21, [100, 200], b"head")
    first, _ = queue.claim()
    second, _ = queue.claim()
    assert first is not None and second is not None
    assert queue.claim() == (None, False)
    now = 5
    assert queue.renew(second)
    now = 11
    assert not queue.renew(first)
    assert not queue.complete(first, 1)
    retry, _ = queue.claim(local=True)
    assert retry is not None and retry.index == first.index and retry.lease != first.lease
    assert (retry.seed, retry.battle_seed) == (100, 21)
    assert queue.complete(second, 2)
    assert not queue.complete(second, 99)
    assert queue.results() is None
    now = 100
    assert queue.complete(retry, 1)
    assert queue.results() == [(1, False), (2, True)]
    queue.publish(2, 22, [300], b"new head")
    assert queue.head(1) is None and queue.head(2) == b"new head"
    assert not queue.complete(second, 0)


def test_http_worker_joins_and_replaces_lost_worker() -> None:
    """An authenticated late joiner can claim a pair left by a disconnected client."""
    now = 0.0
    queue: PairQueue[int] = PairQueue(5, lambda: now)

    def decode(payload: dict[str, object]) -> int:
        return cast(int, payload["score"])

    checkpoint = bytes(range(256)) * 1024
    try:
        artifacts = {"/manifest": b"{}", "/weights": checkpoint}
        with serve(("127.0.0.1", 0), "test-token", queue, artifacts, decode) as (host, port):
            url = f"http://{host}:{port}"
            first = Client(url, "test-token")
            with pytest.raises(HTTPError, match="401"):
                Client(url, "wrong-token").request("/manifest")
            assert first.request("/manifest") == b"{}"
            assert first.request("/weights") == checkpoint
            queue.publish(1, 3, [5], b"frozen head")
            claim = cast(dict[str, JobData], json.loads(first.request("/claim", {})))
            original = Job(**claim["job"])
            assert first.request("/head/1") == b"frozen head"
            assert json.loads(first.request("/claim", {})) == {"job": None, "done": False}
            assert first.request("/renew", {"job": asdict(original)}) == b""

            now = 6
            replacement = Client(url, "test-token")
            claim = cast(dict[str, JobData], json.loads(replacement.request("/claim", {})))
            retry = Job(**claim["job"])
            assert retry.lease != original.lease and retry.seed == original.seed
            with pytest.raises(HTTPError, match="409"):
                first.request("/complete", {"job": asdict(original), "result": {"score": 100}})
            assert replacement.request("/complete", {"job": asdict(retry), "result": {"score": 7}}) == b""
            assert queue.results() == [(7, True)]
            queue.finish()
            assert json.loads(replacement.request("/claim", {})) == {"job": None, "done": True}
    except PermissionError as exc:
        pytest.skip(f"loopback bind unavailable: {exc}")


def test_worker_reuses_verified_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a matching local file or persistent cache; fetch again if the cache is corrupt."""
    payload = b"checkpoint contents"
    digest = sha256(payload).hexdigest()
    supplied = tmp_path / "supplied.pt"
    supplied.write_bytes(payload)
    cache = tmp_path / "cache"
    requests: list[str] = []
    client = Client("http://localhost:8765", "test-token")

    def request(endpoint: str, *, progress_interval: float) -> bytes:
        assert progress_interval == 0
        requests.append(endpoint)
        return payload

    monkeypatch.setattr(client, "request", request)
    resolve = worker.checkpoint_file
    assert resolve(client, "/weights", digest, tmp_path, cache, (supplied,), progress_interval=0) == supplied
    assert not requests
    supplied.write_bytes(b"not the right model")
    cached = resolve(client, "/weights", digest, tmp_path, cache, (supplied,), progress_interval=0)
    assert cached == cache / f"{digest}.pt" and cached.read_bytes() == payload
    assert supplied.read_bytes() == b"not the right model"
    assert resolve(client, "/opponent", digest, tmp_path, cache, (), progress_interval=0) == cached
    assert requests == ["/weights"]
    cached.write_bytes(b"corrupt cache")
    assert resolve(client, "/weights", digest, tmp_path, cache, (), progress_interval=0).read_bytes() == payload
    assert requests == ["/weights", "/weights"]


def test_worker_rejects_bad_checkpoint_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A response with the wrong checksum cannot enter the cache."""
    client = Client("http://localhost:8765", "test-token")

    def request(_endpoint: str, *, progress_interval: float) -> bytes:
        assert progress_interval == 0
        return b"bad bytes"

    monkeypatch.setattr(client, "request", request)
    digest = sha256(b"checkpoint contents").hexdigest()
    with pytest.raises(ValueError, match="downloaded checkpoint checksum mismatch"):
        worker.checkpoint_file(client, "/weights", digest, tmp_path, None, (), progress_interval=0)
    assert not list(tmp_path.iterdir())


def test_worker_retries_truncated_checkpoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recover when the first response ends before its declared Content-Length."""
    checkpoint = b"checkpoint contents"
    requests = 0

    class Handler(BaseHTTPRequestHandler):
        """Send a deliberately truncated first response."""

        def do_GET(self) -> None:
            """Close after writing only part of the checkpoint on the first attempt."""
            nonlocal requests
            requests += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(checkpoint)))
            self.end_headers()
            self.wfile.write(checkpoint[:5] if requests == 1 else checkpoint)

    def no_wait(_seconds: float) -> None:
        pass

    monkeypatch.setattr(worker, "sleep", no_wait)
    clock = count()
    monkeypatch.setattr(worker, "perf_counter", clock.__next__)
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            host, port = cast(tuple[str, int], server.server_address)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = Client(f"http://{host}:{port}", "test-token")
                assert client.request("/weights", attempts=2, progress_interval=1) == checkpoint
                assert requests == 2
                stderr = capsys.readouterr().err
                assert "requesting /weights" in stderr
                assert f"downloading /weights: 5 / {len(checkpoint)} bytes" in stderr
                assert "retrying (2/2)" in stderr
                assert f"downloaded /weights: {len(checkpoint)} bytes" in stderr
                assert "test-token" not in stderr
            finally:
                server.shutdown()
                thread.join()
    except PermissionError as exc:
        pytest.skip(f"loopback bind unavailable: {exc}")
