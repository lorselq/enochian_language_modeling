from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest

from enochian_lm.lexical_echoes import acquisition
from enochian_lm.lexical_echoes.acquisition import (
    ArtifactVerificationError,
    fetch_artifact,
    sha256_file,
    verify_cached_artifact,
)
from enochian_lm.lexical_echoes.sources import (
    get_artifact,
    get_primary_artifact,
    get_source,
    load_source_manifest,
)


def _source_for_bytes(data: bytes):
    source = get_source(load_source_manifest(), "leme_patten_1575")
    artifact = replace(
        get_primary_artifact(source),
        artifact_url="https://example.invalid/A09165.xml",
        upstream_version="fixture",
        artifact_name="A09165.xml",
        checksum="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    source = replace(
        source,
        artifacts=tuple(
            artifact if item.primary_for_import else item for item in source.artifacts
        ),
    )
    return source, artifact


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "artifact.xml"
    path.write_bytes(b"exact bytes")

    assert sha256_file(path) == (
        hashlib.sha256(b"exact bytes").hexdigest(),
        11,
    )


def test_valid_cached_artifact_is_reused_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"already cached"
    source, artifact = _source_for_bytes(data)
    destination = tmp_path / "A09165.xml"
    destination.write_bytes(data)
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("network must not be accessed"),
    )

    result = fetch_artifact(source, artifact, destination)

    assert result.cache_path == destination
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.byte_size == len(data)


def test_cached_checksum_mismatch_is_rejected_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, artifact = _source_for_bytes(b"expected")
    destination = tmp_path / "A09165.xml"
    destination.write_bytes(b"wrong")
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("network must not be accessed"),
    )

    with pytest.raises(ArtifactVerificationError, match="remove or relocate"):
        fetch_artifact(source, artifact, destination)

    assert destination.read_bytes() == b"wrong"


def test_download_is_verified_then_moved_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"downloaded exact bytes"
    source, artifact = _source_for_bytes(data)
    destination = tmp_path / "cache" / "A09165.xml"
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(data),
    )

    result = fetch_artifact(source, artifact, destination)

    assert destination.read_bytes() == data
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert not list(destination.parent.glob("*.part"))


def test_failed_download_leaves_no_final_or_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, artifact = _source_for_bytes(b"complete bytes")
    destination = tmp_path / "cache" / "A09165.xml"

    class BrokenStream(io.BytesIO):
        calls = 0

        def read(self, size: int = -1) -> bytes:
            self.calls += 1
            if self.calls > 1:
                raise OSError("interrupted")
            return b"partial"

    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: BrokenStream(),
    )

    with pytest.raises(OSError, match="interrupted"):
        fetch_artifact(source, artifact, destination)

    assert not destination.exists()
    assert not list(destination.parent.glob("*.part"))


def test_verify_never_accesses_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"verified locally"
    source, artifact = _source_for_bytes(data)
    destination = tmp_path / "A09165.xml"
    destination.write_bytes(data)
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("network must not be accessed"),
    )

    assert verify_cached_artifact(source, artifact, destination).byte_size == len(data)


def test_leme_cached_artifact_is_checksum_verified_and_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"representative LEME bytes"
    source = get_source(load_source_manifest(), "leme_patten_1575")
    artifact = replace(
        get_artifact(source, "leme_representation"),
        checksum="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    source = replace(
        source,
        artifacts=tuple(
            artifact if item.artifact_id == artifact.artifact_id else item
            for item in source.artifacts
        ),
    )
    destination = tmp_path / "lexicon0140.txt"
    destination.write_bytes(data)
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("cached LEME reuse must stay offline"),
    )

    result = fetch_artifact(source, artifact, destination)

    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.cache_path == destination
