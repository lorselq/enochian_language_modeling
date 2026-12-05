"""Checksum-safe acquisition of declared digital artifacts."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

from .config import artifact_cache_path
from .models import DigitalArtifact, HistoricalSource


class ArtifactVerificationError(RuntimeError):
    """A cached or downloaded artifact did not match its manifest identity."""


@dataclass(frozen=True, slots=True)
class AcquiredArtifact:
    source_id: str
    artifact_id: str
    upstream_version: str | None
    cache_path: Path
    sha256: str
    byte_size: int
    retrieved_at: datetime
    artifact_url: str


def sha256_file(path: Path) -> tuple[str, int]:
    """Return a file's SHA-256 hex digest and byte size."""

    digest = hashlib.sha256()
    byte_size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            byte_size += len(chunk)
    return digest.hexdigest(), byte_size


def _expected_sha256(artifact: DigitalArtifact) -> str:
    if artifact.checksum is None:
        raise ArtifactVerificationError(
            f"artifact {artifact.artifact_id} has no expected checksum"
        )
    algorithm, digest = artifact.checksum.split(":", 1)
    if algorithm != "sha256":  # Manifest validation currently permits SHA-256 only.
        raise ArtifactVerificationError(f"unsupported checksum algorithm: {algorithm}")
    return digest


def _result(
    source: HistoricalSource,
    artifact: DigitalArtifact,
    path: Path,
    digest: str,
    byte_size: int,
) -> AcquiredArtifact:
    if artifact.artifact_url is None:
        raise ArtifactVerificationError(
            f"artifact {artifact.artifact_id} has no immutable artifact URL"
        )
    return AcquiredArtifact(
        source_id=source.source_id,
        artifact_id=artifact.artifact_id,
        upstream_version=artifact.upstream_version,
        cache_path=path,
        sha256=digest,
        byte_size=byte_size,
        retrieved_at=datetime.now(UTC),
        artifact_url=artifact.artifact_url,
    )


def verify_cached_artifact(
    source: HistoricalSource,
    artifact: DigitalArtifact,
    cache_path: Path | None = None,
) -> AcquiredArtifact:
    """Verify an existing cache entry without network access."""

    destination = cache_path or artifact_cache_path(source, artifact)
    expected = _expected_sha256(artifact)
    if not destination.is_file():
        raise ArtifactVerificationError(f"cached artifact is missing: {destination}")
    actual, byte_size = sha256_file(destination)
    if actual != expected:
        raise ArtifactVerificationError(
            f"cached artifact checksum mismatch at {destination}: "
            f"expected sha256:{expected}, got sha256:{actual}; "
            "remove or relocate the file manually before fetching again"
        )
    return _result(source, artifact, destination, actual, byte_size)


def fetch_artifact(
    source: HistoricalSource,
    artifact: DigitalArtifact,
    cache_path: Path | None = None,
) -> AcquiredArtifact:
    """Acquire one pinned artifact atomically and verify its exact bytes."""

    destination = cache_path or artifact_cache_path(source, artifact)
    if destination.exists():
        return verify_cached_artifact(source, artifact, destination)
    expected = _expected_sha256(artifact)
    if artifact.artifact_url is None:
        raise ArtifactVerificationError(
            f"artifact {artifact.artifact_id} has no immutable artifact URL"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        request = Request(
            artifact.artifact_url,
            headers={"User-Agent": "ENLM lexical_echoes/1"},
        )
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".part",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())

        actual, byte_size = sha256_file(temporary_path)
        if actual != expected:
            raise ArtifactVerificationError(
                f"downloaded artifact checksum mismatch for {artifact.artifact_id}: "
                f"expected sha256:{expected}, got sha256:{actual}"
            )
        os.replace(temporary_path, destination)
        temporary_path = None
        return _result(source, artifact, destination, actual, byte_size)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


__all__ = [
    "AcquiredArtifact",
    "ArtifactVerificationError",
    "fetch_artifact",
    "sha256_file",
    "verify_cached_artifact",
]
