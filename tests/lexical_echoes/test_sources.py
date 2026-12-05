from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from enochian_lm.lexical_echoes import cli, config
from enochian_lm.lexical_echoes.config import SOURCE_MANIFEST_PATH
from enochian_lm.lexical_echoes.sources import (
    ManifestValidationError,
    get_artifact,
    get_source,
    load_source_manifest,
)


def _manifest_payload() -> dict[str, object]:
    return yaml.safe_load(SOURCE_MANIFEST_PATH.read_text(encoding="utf-8"))


def _write_manifest(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "sources.yml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_loads_checked_in_manifest() -> None:
    manifest = load_source_manifest()

    assert manifest.schema_version == 1
    assert [source.source_id for source in manifest.sources] == [
        "leme_patten_1575",
        "eebo_tcp_pre1584_english",
        "leme_salesbury_1547",
        "stephanus_tr_1550_greek",
        "vulgate_latin_proxy_v1",
        "oshb_hebrew_proxy_v1",
    ]


def test_patten_is_one_historical_source_with_multiple_artifacts() -> None:
    manifest = load_source_manifest()
    source = get_source(manifest, "leme_patten_1575")

    assert len(manifest.sources) == 6
    assert source.source_id == "leme_patten_1575"
    assert [artifact.artifact_id for artifact in source.artifacts] == [
        "eebo_tcp_tei_xml",
        "leme_representation",
    ]


def test_get_source_by_stable_id() -> None:
    source = get_source(load_source_manifest(), "leme_patten_1575")

    assert source.source_metadata.title == "William Patten, The Calender of Scripture"
    assert source.source_metadata.dating.exact_year == 1575


def test_get_artifact_by_source_local_id() -> None:
    source = get_source(load_source_manifest(), "leme_patten_1575")
    artifact = get_artifact(source, "eebo_tcp_tei_xml")

    assert artifact.provider == "EEBO-TCP"
    assert artifact.artifact_name == "A09165.xml"
    assert artifact.primary_for_import is True


def test_rejects_duplicate_source_ids(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"].append(copy.deepcopy(payload["sources"][0]))

    with pytest.raises(ManifestValidationError, match="duplicate source ID"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_duplicate_artifact_ids(tmp_path: Path) -> None:
    payload = _manifest_payload()
    artifacts = payload["sources"][0]["artifacts"]
    artifacts[1]["artifact_id"] = artifacts[0]["artifact_id"]

    with pytest.raises(ManifestValidationError, match="duplicate artifact ID"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_missing_required_field(tmp_path: Path) -> None:
    payload = _manifest_payload()
    del payload["sources"][0]["source_metadata"]["title"]

    with pytest.raises(ManifestValidationError, match="title"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_malformed_artifact_metadata(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["artifacts"][0]["provider"] = ""

    with pytest.raises(ManifestValidationError, match="provider"):
        load_source_manifest(_write_manifest(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_format", "pdfish"),
        ("access_method", "maybe_online"),
    ],
)
def test_rejects_invalid_artifact_classification(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["artifacts"][0][field] = value

    with pytest.raises(ManifestValidationError, match=field):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_remote_access_without_artifact_url(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["artifacts"][0]["access_method"] = "direct_download"
    payload["sources"][0]["artifacts"][0]["artifact_url"] = None

    with pytest.raises(ManifestValidationError, match="artifact_url"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_invalid_artifact_checksum(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["artifacts"][0]["checksum"] = "sha256:not-a-digest"

    with pytest.raises(ManifestValidationError, match="checksum"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_zero_primary_artifacts(tmp_path: Path) -> None:
    payload = _manifest_payload()
    for artifact in payload["sources"][0]["artifacts"]:
        artifact["primary_for_import"] = False

    with pytest.raises(ManifestValidationError, match="exactly one.*found 0"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_multiple_primary_artifacts(tmp_path: Path) -> None:
    payload = _manifest_payload()
    for artifact in payload["sources"][0]["artifacts"]:
        artifact["primary_for_import"] = True

    with pytest.raises(ManifestValidationError, match="exactly one.*found 2"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_invalid_evidence_tier(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["experimental_design"]["evidence_tier"] = "high"

    with pytest.raises(ManifestValidationError, match="evidence_tier"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_invalid_source_role(tmp_path: Path) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["experimental_design"]["source_role"] = "likely_source"

    with pytest.raises(ManifestValidationError, match="source_role"):
        load_source_manifest(_write_manifest(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("competence", "fluent"),
        ("exposure", ["documented_contact"]),
    ],
)
def test_rejects_invalid_historical_classification(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    payload = _manifest_payload()
    payload["sources"][0]["historical_evidence"]["dee"][field] = value

    with pytest.raises(ManifestValidationError, match=field):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_rejects_malformed_period(tmp_path: Path) -> None:
    payload = _manifest_payload()
    dating = payload["sources"][0]["source_metadata"]["dating"]
    dating["exact_year"] = None
    dating["period"] = {
        "label": "reversed period",
        "start_year": 1600,
        "end_year": 1500,
    }

    with pytest.raises(ManifestValidationError, match="start_year"):
        load_source_manifest(_write_manifest(tmp_path, payload))


def test_artifact_cache_path_is_deterministic_without_creating_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache" / "lexical_echoes"
    monkeypatch.setattr(config, "CACHE_ROOT", cache_root)
    source = get_source(load_source_manifest(), "leme_patten_1575")
    artifact = get_artifact(source, "eebo_tcp_tei_xml")

    expected = (
        cache_root
        / "sources"
        / "leme_patten_1575"
        / "eebo_tcp_tei_xml"
        / (
            "version-0427403fa2cccbaed3a6d900b1303bade30d4de2--"
            "sha256-995c2445b7998473023847e1602a682fa5eb766c00f3a3e5019c5448e9de577d"
        )
        / "A09165.xml"
    )
    assert config.artifact_cache_path(source, artifact) == expected
    assert config.artifact_cache_path(source, artifact) == expected
    assert not cache_root.exists()


def test_artifacts_have_distinct_cache_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache" / "lexical_echoes"
    monkeypatch.setattr(config, "CACHE_ROOT", cache_root)
    source = get_source(load_source_manifest(), "leme_patten_1575")

    paths = {
        config.artifact_cache_path(source, artifact)
        for artifact in source.artifacts
    }
    assert len(paths) == 2
    assert not cache_root.exists()


def test_leme_cache_and_reconciliation_paths_are_deterministic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache" / "lexical_echoes"
    monkeypatch.setattr(config, "CACHE_ROOT", cache_root)
    source = get_source(load_source_manifest(), "leme_patten_1575")
    tcp = get_artifact(source, "eebo_tcp_tei_xml")
    leme = get_artifact(source, "leme_representation")

    leme_path = config.artifact_cache_path(source, leme)
    report_path = config.reconciliation_report_path(source, tcp, leme, "1")

    assert leme_path.name == "lexicon0140.txt"
    assert "sha256-ded8ae1506f22dba" in str(leme_path)
    assert report_path.name == "reconciliation.json"
    assert config.reconciliation_report_path(source, tcp, leme, "1") == report_path
    assert not cache_root.exists()


def test_artifact_cache_path_includes_version_and_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache" / "lexical_echoes"
    monkeypatch.setattr(config, "CACHE_ROOT", cache_root)
    source = get_source(load_source_manifest(), "leme_patten_1575")
    artifact = replace(
        get_artifact(source, "eebo_tcp_tei_xml"),
        upstream_version="2026.1",
        checksum="sha256:" + "a" * 64,
    )

    assert config.artifact_cache_path(source, artifact) == (
        cache_root
        / "sources"
        / "leme_patten_1575"
        / "eebo_tcp_tei_xml"
        / ("version-2026-1--sha256-" + "a" * 64)
        / "A09165.xml"
    )
    assert not cache_root.exists()


def test_cli_sources_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["sources", "list"]) == 0

    output = capsys.readouterr().out
    assert "ID" in output
    assert "YEAR/PERIOD" in output
    assert "leme_patten_1575" in output
    assert "1575" in output
    assert "historical_lexicon" in output
    assert "William Patten, The Calender of Scripture" in output
    assert output.count("leme_patten_1575") == 1


def test_cli_sources_show(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["sources", "show", "leme_patten_1575"]) == 0

    output = capsys.readouterr().out
    assert "source_id: leme_patten_1575" in output
    assert "dee:" in output
    assert "kelley:" in output
    assert "evidence_tier: tier_1" in output
    assert "artifacts:" in output
    assert "artifact_id: eebo_tcp_tei_xml" in output
    assert "provider: EEBO-TCP" in output
    assert "artifact_format: tei_xml" in output
    assert "textcreationpartnership/A09165/0427403f" in output
    assert "license: CC0-1.0" in output
    assert "upstream_version: 0427403fa2cccbaed3a6d900b1303bade30d4de2" in output
    assert "artifact_name: A09165.xml" in output
    assert "checksum: sha256:995c2445" in output
    assert "primary_for_import: true" in output
    assert "artifact_id: leme_representation" in output
    assert "artifact_format: plain_text" in output
    assert "license: CC-BY-4.0" in output


def test_cli_sources_validate(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["sources", "validate"]) == 0

    assert (
        capsys.readouterr().out
        == "Valid source manifest: 6 sources (schema version 1).\n"
    )
