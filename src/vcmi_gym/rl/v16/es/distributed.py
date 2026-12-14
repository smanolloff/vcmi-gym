"""Authenticated pull queue for one ES coordinator and its evaluators."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import token_hex
from socket import socket
from threading import Lock, Thread
from time import monotonic, sleep
from typing import TypedDict, cast, override


class JobData(TypedDict):
    """Fields in the wire representation of a leased pair."""

    generation: int
    index: int
    seed: int
    battle_seed: int
    lease: str


@dataclass(frozen=True)
class Job:
    """One leased mirrored pair, identified independently of its retry token."""

    generation: int
    index: int
    seed: int
    battle_seed: int
    lease: str


class PairQueue[Result]:
    """Keep one generation's jobs in memory and accept only the current lease's result."""

    def __init__(self, lease_seconds: float, clock: Callable[[], float] = monotonic) -> None:
        self.lease_seconds: float = lease_seconds
        self._clock: Callable[[], float] = clock
        self._lock: Lock = Lock()
        self._generation: int = 0
        self._battle_seed: int = 0
        self._head: bytes = b""
        self._seeds: tuple[int, ...] = ()
        self._leases: dict[int, tuple[str, float]] = {}
        self._results: dict[int, tuple[Result, bool]] = {}
        self._done: bool = False

    def publish(self, generation: int, battle_seed: int, seeds: Sequence[int], head: bytes) -> None:
        """Replace a completed generation with a frozen head and new jobs."""
        with self._lock:
            assert not self._done and generation > self._generation, generation
            assert len(self._results) == len(self._seeds), self._generation
            self._generation, self._battle_seed, self._head = generation, battle_seed, head
            self._seeds = tuple(seeds)
            self._leases.clear()
            self._results.clear()

    def claim(self, *, local: bool = False) -> tuple[Job | None, bool]:
        """Claim the first available job, or report whether the run is finished."""
        with self._lock:
            if self._done:
                return None, True
            now = self._clock()
            for index, seed in enumerate(self._seeds):
                if index in self._results:
                    continue
                if index in self._leases and self._leases[index][1] > now:
                    continue
                lease = token_hex(16)
                deadline = float("inf") if local else now + self.lease_seconds
                self._leases[index] = (lease, deadline)
                return Job(self._generation, index, seed, self._battle_seed, lease), False
            return None, False

    def _active(self, job: Job, now: float) -> bool:
        if job.generation != self._generation or job.index not in self._leases:
            return False
        lease, deadline = self._leases[job.index]
        return job.lease == lease and now < deadline

    def renew(self, job: Job) -> bool:
        """Extend a live lease but never revive an expired or superseded lease."""
        with self._lock:
            now = self._clock()
            if not self._active(job, now):
                return False
            self._leases[job.index] = (job.lease, now + self.lease_seconds)
            return True

    def complete(self, job: Job, result: Result) -> bool:
        """Record one result for a pair, rejecting stale and duplicate submissions."""
        with self._lock:
            if not self._active(job, self._clock()):
                return False
            _, deadline = self._leases.pop(job.index)
            self._results[job.index] = (result, deadline != float("inf"))
            return True

    def results(self) -> list[tuple[Result, bool]] | None:
        """Return a completed generation in direction order, with remote/local attribution."""
        with self._lock:
            if len(self._results) != len(self._seeds):
                return None
            return [self._results[index] for index in range(len(self._seeds))]

    def head(self, generation: int) -> bytes | None:
        """Serve the active generation's head; old leases cannot fetch a newer head."""
        with self._lock:
            return self._head if generation == self._generation else None

    def finish(self) -> None:
        """Tell idle workers there will be no further jobs."""
        with self._lock:
            self._done = True


def json_bytes(value: object) -> bytes:
    """Encode a wire payload without non-finite JSON numbers."""
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


@contextmanager
def serve[Result](
    address: tuple[str, int],
    token: str,
    queue: PairQueue[Result],
    artifacts: dict[str, bytes],
    decode_result: Callable[[dict[str, object]], Result],
) -> Generator[tuple[str, int]]:
    """Serve an allowlisted set of run artifacts and leased jobs over a private connection."""
    authorized = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        """HTTP endpoint for trusted workers with the run token."""

        @override
        def setup(self) -> None:
            super().setup()
            cast(socket, self.connection).settimeout(15)

        def reply(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
            """Send a bounded response and close the connection."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # Each socket write has a deadline; don't apply one deadline to the entire checkpoint.
            chunk_size = 64 * 1024
            for offset in range(0, len(body), chunk_size):
                self.wfile.write(body[offset : offset + chunk_size])

        def authenticated(self) -> bool:
            """Reject requests without the shared run token."""
            if compare_digest(self.headers.get("Authorization", "").encode(), authorized):
                return True
            self.reply(401)
            return False

        def do_GET(self) -> None:
            """Serve authenticated read-only artifacts."""
            if not self.authenticated():
                return
            if self.path in artifacts:
                self.reply(200, artifacts[self.path], "application/octet-stream")
                return
            prefix, _, suffix = self.path.rpartition("/")
            if prefix == "/head" and suffix.isascii() and suffix.isdecimal() and len(suffix) <= 16:
                head = queue.head(int(suffix))
                if head is not None:
                    self.reply(200, head)
                    return
            self.reply(404)

        def do_POST(self) -> None:
            """Claim, extend or complete a lease."""
            if not self.authenticated():
                return
            if self.path == "/claim":
                job, done = queue.claim()
                self.reply(200, json_bytes({"job": asdict(job) if job else None, "done": done}))
                return
            if self.path not in ("/renew", "/complete"):
                self.reply(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    self.reply(400)
                    return
                payload = cast(dict[str, object], json.loads(self.rfile.read(length)))
                job = Job(**cast(JobData, payload["job"]))
                if self.path == "/renew":
                    accepted = queue.renew(job)
                else:
                    accepted = queue.complete(job, decode_result(cast(dict[str, object], payload["result"])))
            except (KeyError, TypeError, ValueError, OverflowError):
                self.reply(400)
                return
            self.reply(200 if accepted else 409)

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(address, Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield cast(tuple[str, int], server.server_address)
            queue.finish()
            sleep(1)  # Give workers polling for jobs a chance to see the terminal state.
        finally:
            server.shutdown()
            thread.join()
