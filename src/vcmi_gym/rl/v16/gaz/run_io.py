"""Progress logs and optional W&B metrics and S3 checkpoint archives."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from pathlib import Path

    from wandb.sdk.wandb_run import Run


type Metric = int | float


def utc_timestamp() -> str:
    """Use the same unambiguous wall-clock format across machines."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def log_progress(message: str) -> None:
    """Write timestamped progress to stderr without contaminating JSON output."""
    print(f"[{utc_timestamp()}] {message}", file=sys.stderr, flush=True)


def flatten_metrics(metrics: Mapping[str, object], prefix: str = "") -> dict[str, Metric]:
    """Turn nested scalars into dashboard keys, encoding booleans as integers."""
    result: dict[str, Metric] = {}
    for name, value in metrics.items():
        key = f"{prefix}{name}"
        if isinstance(value, Mapping):
            result.update(flatten_metrics(cast(Mapping[str, object], value), f"{key}/"))
        elif isinstance(value, bool):
            result[key] = int(value)
        elif isinstance(value, (int, float)):
            result[key] = value
    return result


@contextmanager
def open_wandb(
    *,
    project: str,
    group: str,
    name: str,
    run_id: str | None,
    config: dict[str, object],
    entity: str | None = None,
    must_resume: bool = False,
) -> Generator[Run]:
    """Create or explicitly resume a W&B run and flush it on exit."""
    import wandb

    with wandb.init(
        project=project,
        group=group,
        name=name,
        id=run_id,
        entity=entity,
        resume=("must" if must_resume else "allow") if run_id else None,
        config=config,
    ) as run:
        instance_id = os.getenv("VASTAI_INSTANCE_ID")
        if instance_id is not None:
            from vastai.sdk import VastAI  # pyright: ignore[reportMissingTypeStubs]

            VastAI().label_instance(id=int(instance_id), label=run.id)  # pyright: ignore[reportUnknownMemberType]
        yield run


@dataclass(frozen=True)
class S3Destination:
    """The bucket and run-specific key prefix for checkpoint archives."""

    bucket: str
    prefix: str


def parse_s3_destination(uri: str) -> S3Destination:
    """Parse a run-specific S3 URI supplied on the command line."""
    parts = urlsplit(uri)
    prefix = parts.path.strip("/")
    if parts.scheme != "s3" or not parts.netloc or not prefix or parts.query or parts.fragment:
        raise argparse.ArgumentTypeError("expected s3://bucket/run-prefix")
    return S3Destination(parts.netloc, prefix)


class _S3Client(Protocol):
    def upload_file(self, filename: str, bucket: str, key: str, /) -> None: ...
    def close(self) -> None: ...


@contextmanager
def open_s3(region: str | None) -> Generator[_S3Client]:
    """Open an S3 client with the default AWS chain or the v15 credential names."""
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    credentials: dict[str, str] = {}
    if "AWS_ACCESS_KEY_ID" not in os.environ and "AWS_ACCESS_KEY" in os.environ:
        credentials = {
            "aws_access_key_id": os.environ["AWS_ACCESS_KEY"],
            "aws_secret_access_key": os.environ["AWS_SECRET_KEY"],
        }
    client = cast(
        _S3Client,
        cast(object, boto3.client("s3", region_name=region, **credentials)),  # pyright: ignore[reportUnknownMemberType]
    )
    try:
        yield client
    finally:
        client.close()


def interval_due(last: float | None, now: float, interval: float, *, final: bool) -> bool:
    """Run on the first and last iterations and when the interval has elapsed."""
    return final or last is None or now - last >= interval


def upload_checkpoint(
    client: _S3Client, destination: S3Destination, iteration: int, output_dir: Path, config_path: Path
) -> None:
    """Upload the locally committed checkpoint, putting the resumable file last."""
    prefix = f"{destination.prefix}/iteration-{iteration:06d}"
    files = (
        ("config.json", config_path),
        ("latest.pt", output_dir / "latest.pt"),
        ("trainer.pt", output_dir / "trainer.pt"),
    )
    for name, path in files:
        client.upload_file(str(path), destination.bucket, f"{prefix}/{name}")
