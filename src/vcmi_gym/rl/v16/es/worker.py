"""Join a running ES coordinator and evaluate mirrored pairs locally."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
from http.client import HTTPResponse, IncompleteRead
from math import isfinite
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep, strftime
from typing import NotRequired, Protocol, TypedDict, cast, override
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener

import torch
from torch import Tensor

from ..gaz.evaluate import MatchOptions, run_arena
from ..gaz.inference import GNNInference
from ..gaz.model import load_config, load_model
from ..gaz.tree import SearchConfig
from .distributed import Job, JobData, json_bytes
from .train import make_evaluator, score_pair


class _MatchOptions(TypedDict):
    games: int
    workers: int
    max_moves: int
    inference_batch: int
    batch_wait_ms: float
    progress_interval: float
    seed: int


class _Manifest(TypedDict):
    protocol: int
    torch_version: str
    match: _MatchOptions
    sigma: float
    env_index: int
    map: str | None
    profile_inference: bool
    lease_seconds: float
    opponent: str
    checkpoint_sha256: NotRequired[dict[str, str]]


class _Args(Protocol):
    server: str
    device: str
    torch_threads: int
    progress_interval: float
    cache_dir: Path | None
    weights: Path | None
    opponent_weights: Path | None


def log(message: str) -> None:
    """Keep worker progress visible even when stderr is redirected."""
    print(f"[{strftime('%H:%M:%S')}] ES worker: {message}", file=sys.stderr, flush=True)


def read_download(response: HTTPResponse, path: str, interval: float) -> bytes:
    """Report bytes as they arrive, without treating a short body as success."""
    length = response.getheader("Content-Length")
    expected = int(length) if length is not None else None
    started = perf_counter()
    next_report = started + interval
    received = bytearray()
    while chunk := response.read(64 * 1024):
        received.extend(chunk)
        now = perf_counter()
        if interval and now >= next_report:
            total = f" / {expected:,}" if expected is not None else ""
            log(f"downloading {path}: {len(received):,}{total} bytes ({now - started:.1f}s)")
            next_report = now + interval
    if expected is not None and len(received) < expected:
        raise IncompleteRead(bytes(received), expected - len(received))
    log(f"downloaded {path}: {len(received):,} bytes in {perf_counter() - started:.1f}s")
    return bytes(received)


class _NoRedirect(HTTPRedirectHandler):
    @override
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class Client:
    """Use a loopback tunnel or HTTPS and never forward the token to redirects."""

    def __init__(self, server: str, token: str) -> None:
        address = urlsplit(server)
        if address.scheme != "https" and not (
            address.scheme == "http" and address.hostname in ("127.0.0.1", "localhost", "::1")
        ):
            raise ValueError("use HTTPS or a loopback HTTP address through an SSH tunnel")
        if not address.hostname or address.query or address.fragment or address.username is not None:
            raise ValueError("invalid coordinator URL")
        if not token.strip():
            raise ValueError("VCMI_ES_TOKEN must not be empty")
        self.server: str = server.rstrip("/")
        self.token: str = token
        self._opener: OpenerDirector = build_opener(_NoRedirect())

    def request(
        self, path: str, body: object = None, *, attempts: int = 5, progress_interval: float | None = None
    ) -> bytes:
        """Retry transient failures and optionally report a download's progress."""
        if progress_interval is not None:
            log(f"requesting {path}")
        data = None if body is None else json_bytes(body)
        request = Request(
            self.server + path,
            data=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        for attempt in range(attempts):
            try:
                with cast(HTTPResponse, self._opener.open(request, timeout=15)) as response:
                    if progress_interval is not None:
                        return read_download(response, path, progress_interval)
                    return response.read()
            except HTTPError as exc:
                if exc.code not in (502, 503, 504) or attempt + 1 == attempts:
                    raise
                log(f"{path}: HTTP {exc.code}, retrying ({attempt + 2}/{attempts})")
            except (URLError, OSError, IncompleteRead) as exc:
                if attempt + 1 == attempts:
                    raise
                log(f"{path}: {exc}, retrying ({attempt + 2}/{attempts})")
            sleep(1)
        raise AssertionError(attempts)


def heartbeat(client: Client, job: Job, stop: Event, lost: Event, interval: float) -> None:
    """Renew a pair while VCMI is playing, including slow individual battles."""
    while not stop.wait(interval):
        try:
            client.request("/renew", {"job": asdict(job)}, attempts=1)
        except HTTPError as exc:
            if exc.code == 409:
                lost.set()
                return
            if exc.code not in (502, 503, 504):
                lost.set()
                log(f"heartbeat rejected: {exc}")
                return
        except (URLError, OSError, IncompleteRead):
            # The next heartbeat can succeed before the coordinator's lease expires.
            continue


def checkpoint_file(
    client: Client,
    endpoint: str,
    digest: str | None,
    scratch: Path,
    cache: Path | None,
    local_paths: Sequence[Path | None],
    *,
    progress_interval: float,
) -> Path:
    """Reuse a verified checkpoint, or verify and atomically cache a download."""
    if digest is None:
        # Older coordinators cannot authenticate a local file by content.
        destination = scratch / f"{endpoint.removeprefix('/')}.pt"
        destination.write_bytes(client.request(endpoint, progress_interval=progress_interval))
        return destination
    if fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"invalid checkpoint checksum for {endpoint}")
    destination = (cache if cache is not None else scratch) / f"{digest}.pt"
    for path in dict.fromkeys((*local_paths, destination)):
        if path is not None and path.is_file():
            with path.open("rb") as file:
                matches = file_digest(file, "sha256").hexdigest() == digest
            if matches:
                log(f"using local {endpoint}: {path} (SHA-256 verified)")
                return path
            log(f"ignoring local {endpoint}: {path} (checksum mismatch)")
    payload = client.request(endpoint, progress_interval=progress_interval)
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"downloaded checkpoint checksum mismatch for {endpoint}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        temporary = Path(temp) / "checkpoint.pt"
        temporary.write_bytes(payload)
        temporary.replace(destination)
    return destination


def work(
    client: Client,
    device: str,
    torch_threads: int,
    scratch: Path,
    *,
    progress_interval: float = 10,
    cache_dir: Path | None = None,
    local_weights: Path | None = None,
    local_opponent: Path | None = None,
) -> None:
    """Load immutable artifacts once, then pull jobs and cache one head per generation."""
    log(f"connecting to {client.server} (device {device})")
    torch.set_num_threads(torch_threads)
    manifest = cast(_Manifest, json.loads(client.request("/manifest", progress_interval=progress_interval)))
    if manifest["protocol"] != 1 or manifest["torch_version"] != str(torch.__version__).split("+", 1)[0]:
        raise ValueError(
            f"coordinator requires protocol 1 and matching PyTorch (coordinator: {manifest['torch_version']})"
        )
    config = scratch / "config.json"
    config.write_bytes(client.request("/config", progress_interval=progress_interval))
    checksums = manifest.get("checkpoint_sha256", {})
    weights = checkpoint_file(
        client,
        "/weights",
        checksums.get("/weights"),
        scratch,
        cache_dir,
        (local_weights, local_opponent),
        progress_interval=progress_interval,
    )
    log(f"loading candidate model on {device}")
    model_config, env = load_config(config, manifest["env_index"], manifest["map"])
    edges = cast(list[list[str]], env["ignored_edges"])
    model = load_model(model_config, edges, device, weights).requires_grad_(False)
    baseline = None
    if manifest["opponent"] != "battleai":
        opponent_path = weights
        if manifest["opponent"] == "separate":
            opponent_path = checkpoint_file(
                client,
                "/opponent",
                checksums.get("/opponent"),
                scratch,
                cache_dir,
                (local_opponent, local_weights, weights),
                progress_interval=progress_interval,
            )
        log(f"loading frozen opponent on {device}")
        baseline = GNNInference(load_model(model_config, edges, device, opponent_path), device)
    evaluator = make_evaluator(GNNInference(model, device), baseline)
    search = SearchConfig(1, 1, 1)
    options = replace(MatchOptions(**manifest["match"]), progress_interval=progress_interval)
    generation = 0
    head: Tensor | None = None
    log(f"models ready; requesting work ({options.games} games per candidate, up to {options.workers} battle workers)")
    idle_since: float | None = None
    next_idle_report = 0.0

    while True:
        response = cast(dict[str, object], json.loads(client.request("/claim", {})))
        if response["done"]:
            log("coordinator finished; exiting")
            return
        if response["job"] is None:
            now = perf_counter()
            if idle_since is None:
                idle_since = now
                next_idle_report = now + progress_interval
                log("no pair available; waiting for work")
            elif progress_interval and now >= next_idle_report:
                log(f"still waiting for work ({now - idle_since:.0f}s)")
                next_idle_report = now + progress_interval
            sleep(0.5)
            continue
        idle_since = None
        job = Job(**cast(JobData, response["job"]))
        label = f"generation {job.generation}, pair {job.index + 1}"
        log(f"claimed {label}")
        pair_started = perf_counter()
        stop, lost = Event(), Event()
        renewal = Thread(target=heartbeat, args=(client, job, stop, lost, manifest["lease_seconds"] / 3), daemon=True)
        renewal.start()
        try:
            if generation != job.generation:
                payload = client.request(f"/head/{job.generation}", progress_interval=progress_interval)
                snapshot = cast(dict[str, list[float]], json.loads(payload))
                head = torch.tensor(snapshot["weights"], dtype=evaluator.parameters[0].dtype, device="cpu")
                generation = job.generation
            assert head is not None, job
            match = replace(options, seed=job.battle_seed)

            signs = iter(("+noise", "-noise"))

            def measure(
                match: MatchOptions = match, label: str = label, signs: Iterator[str] = signs
            ) -> dict[str, object]:
                stage = f"{label}, {next(signs)}"
                log(f"{stage}: starting battles")
                return run_arena(
                    match, env, evaluator.candidate, evaluator.baseline, search, "greedy", prefix=f"{stage}: "
                )

            result = score_pair(
                evaluator, head, job.seed, manifest["sigma"], measure, profile_inference=manifest["profile_inference"]
            )
            if lost.is_set():
                log(f"discarded {label}: lease lost")
            else:
                log(f"submitting {label}")
                client.request("/complete", {"job": asdict(job), "result": asdict(result)})
                log(
                    f"accepted {label} in {perf_counter() - pair_started:.1f}s "
                    f"(efficiency: +noise {result.plus.mean_efficiency:+.3f}, "
                    f"-noise {result.minus.mean_efficiency:+.3f})"
                )
        except HTTPError as exc:
            if exc.code != 409 and not (exc.code == 404 and generation != job.generation):
                raise
            log(f"discarded {label}: lease no longer active")
        finally:
            stop.set()
            renewal.join()


def main() -> None:
    """Connect one evaluator; start additional workers as resources become available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="HTTPS or SSH-tunneled coordinator URL")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--weights", type=Path, help="reuse a local checkpoint if it matches the coordinator's checksum"
    )
    parser.add_argument("--opponent-weights", type=Path, help="reuse a matching local frozen-opponent checkpoint")
    parser.add_argument("--cache-dir", type=Path, help="keep verified checkpoint downloads for future worker startups")
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=10,
        help="seconds between worker progress messages (default: 10; 0 shows only stage changes)",
    )
    args = cast(_Args, cast(object, parser.parse_args()))
    if args.torch_threads < 1:
        parser.error("torch-threads must be positive")
    if not isfinite(args.progress_interval) or args.progress_interval < 0:
        parser.error("progress-interval must be nonnegative and finite")
    token = os.environ.get("VCMI_ES_TOKEN")
    if not token:
        parser.error("set VCMI_ES_TOKEN to the coordinator's token")
    with TemporaryDirectory(prefix="vcmi-es-worker-") as scratch:
        work(
            Client(args.server, token),
            args.device,
            args.torch_threads,
            Path(scratch),
            progress_interval=args.progress_interval,
            cache_dir=args.cache_dir,
            local_weights=args.weights,
            local_opponent=args.opponent_weights,
        )


if __name__ == "__main__":
    main()
