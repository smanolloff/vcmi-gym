"""Join a running ES coordinator and evaluate mirrored pairs locally."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from http.client import HTTPResponse, IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep
from typing import Protocol, TypedDict, cast, override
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


class _Args(Protocol):
    server: str
    device: str
    torch_threads: int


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

    def request(self, path: str, body: object = None, *, attempts: int = 5) -> bytes:
        """Retry transient failures and truncated responses, not rejected requests."""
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
                    return response.read()
            except HTTPError as exc:
                if exc.code not in (502, 503, 504) or attempt + 1 == attempts:
                    raise
            except (URLError, OSError, IncompleteRead) as exc:
                if attempt + 1 == attempts:
                    raise
                if isinstance(exc, IncompleteRead):
                    print(
                        f"ES worker: incomplete {path} response, retrying ({attempt + 2}/{attempts})",
                        file=sys.stderr,
                        flush=True,
                    )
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
                print(f"ES worker heartbeat rejected: {exc}", file=sys.stderr, flush=True)
                return
        except (URLError, OSError, IncompleteRead):
            # The next heartbeat can succeed before the coordinator's lease expires.
            continue


def work(client: Client, device: str, torch_threads: int, cache: Path) -> None:
    """Load immutable artifacts once, then pull jobs and cache one head per generation."""
    torch.set_num_threads(torch_threads)
    manifest = cast(_Manifest, json.loads(client.request("/manifest")))
    if manifest["protocol"] != 1 or manifest["torch_version"] != str(torch.__version__).split("+", 1)[0]:
        raise ValueError(
            f"coordinator requires protocol 1 and matching PyTorch (coordinator: {manifest['torch_version']})"
        )
    config = cache / "config.json"
    config.write_bytes(client.request("/config"))
    weights = cache / "weights.pt"
    weights.write_bytes(client.request("/weights"))
    model_config, env = load_config(config, manifest["env_index"], manifest["map"])
    edges = cast(list[list[str]], env["ignored_edges"])
    model = load_model(model_config, edges, device, weights).requires_grad_(False)
    baseline = None
    if manifest["opponent"] != "battleai":
        opponent_path = weights
        if manifest["opponent"] == "separate":
            opponent_path = cache / "opponent.pt"
            opponent_path.write_bytes(client.request("/opponent"))
        baseline = GNNInference(load_model(model_config, edges, device, opponent_path), device)
    evaluator = make_evaluator(GNNInference(model, device), baseline)
    search = SearchConfig(1, 1, 1)
    options = MatchOptions(**manifest["match"])
    generation = 0
    head: Tensor | None = None
    print(f"ES worker connected on {device}", file=sys.stderr, flush=True)

    while True:
        response = cast(dict[str, object], json.loads(client.request("/claim", {})))
        if response["done"]:
            return
        if response["job"] is None:
            sleep(0.5)
            continue
        job = Job(**cast(JobData, response["job"]))
        stop, lost = Event(), Event()
        renewal = Thread(target=heartbeat, args=(client, job, stop, lost, manifest["lease_seconds"] / 3), daemon=True)
        renewal.start()
        try:
            if generation != job.generation:
                snapshot = cast(dict[str, list[float]], json.loads(client.request(f"/head/{job.generation}")))
                head = torch.tensor(snapshot["weights"], dtype=evaluator.parameters[0].dtype, device="cpu")
                generation = job.generation
            assert head is not None, job
            match = replace(options, seed=job.battle_seed)

            def measure(match: MatchOptions = match) -> dict[str, object]:
                return run_arena(match, env, evaluator.candidate, evaluator.baseline, search, "greedy")

            print(f"ES worker generation {job.generation}, pair {job.index + 1}", file=sys.stderr, flush=True)
            result = score_pair(
                evaluator, head, job.seed, manifest["sigma"], measure, profile_inference=manifest["profile_inference"]
            )
            if not lost.is_set():
                client.request("/complete", {"job": asdict(job), "result": asdict(result)})
        except HTTPError as exc:
            if exc.code != 409 and not (exc.code == 404 and generation != job.generation):
                raise
            print(f"ES worker discarded stale pair {job.index + 1} of generation {job.generation}", file=sys.stderr)
        finally:
            stop.set()
            renewal.join()


def main() -> None:
    """Connect one evaluator; start additional workers as resources become available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="HTTPS or SSH-tunneled coordinator URL")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = cast(_Args, cast(object, parser.parse_args()))
    if args.torch_threads < 1:
        parser.error("torch-threads must be positive")
    token = os.environ.get("VCMI_ES_TOKEN")
    if not token:
        parser.error("set VCMI_ES_TOKEN to the coordinator's token")
    with TemporaryDirectory(prefix="vcmi-es-worker-") as cache:
        work(Client(args.server, token), args.device, args.torch_threads, Path(cache))


if __name__ == "__main__":
    main()
