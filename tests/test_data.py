from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from diabetes_risk import data
from diabetes_risk.config import DATA_FILE, FEATURES, RAW_DIR, TARGET

HEADER = """% comment line
@relation pima_diabetes
@attribute 'preg' real
@attribute 'plas' real
@attribute 'pres' real
@attribute 'skin' real
@attribute 'insu' real
@attribute 'mass' real
@attribute 'pedi' real
@attribute 'age' real
@attribute 'class' { tested_negative, tested_positive}
@data
"""
ROWS = """6,148,72,35,0,33.6,0.627,50,tested_positive
1,85,66,29,0,26.6,0.351,31,tested_negative
0,0,0,0,94,0,0.2,22,tested_negative
"""
ARFF = (HEADER + ROWS).encode()


def test_parse_reads_names_values_and_labels() -> None:
    df = data.parse_arff(ARFF.decode())
    assert list(df.columns) == [*FEATURES, TARGET]
    assert df[TARGET].tolist() == [1, 0, 0]
    assert df.loc[0, "glucose"] == 148
    assert df.loc[1, "pedigree"] == pytest.approx(0.351)


def test_parse_rejects_unexpected_columns() -> None:
    with pytest.raises(data.DataIntegrityError, match="unexpected columns"):
        data.parse_arff(HEADER.replace("'plas'", "'glucose'") + ROWS)


def test_parse_rejects_short_rows_and_unknown_labels() -> None:
    with pytest.raises(data.DataIntegrityError, match="wrong number"):
        data.parse_arff(HEADER + "1,2,3\n")
    with pytest.raises(data.DataIntegrityError, match="class labels"):
        data.parse_arff(HEADER + ROWS.replace("tested_negative", "maybe"))


def test_fetch_downloads_once_and_records_manifest(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake(url: str) -> bytes:
        calls.append(url)
        return ARFF

    sha = data.sha256_of(ARFF)
    path = data.fetch(tmp_path, url="https://example.test/d.arff", sha256=sha, download=fake)
    again = data.fetch(tmp_path, url="https://example.test/d.arff", sha256=sha, download=fake)
    assert path == again == tmp_path / DATA_FILE
    assert len(calls) == 1
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest[DATA_FILE]["sha256"] == sha
    assert manifest[DATA_FILE]["url"] == "https://example.test/d.arff"


def test_fetch_rejects_wrong_content(tmp_path: Path) -> None:
    with pytest.raises(data.DataIntegrityError):
        data.fetch(tmp_path, sha256="0" * 64, download=lambda _: ARFF)
    assert not (tmp_path / DATA_FILE).exists()


def test_fetch_rejects_a_changed_cached_file(tmp_path: Path) -> None:
    (tmp_path / DATA_FILE).write_bytes(ARFF + b"tampered")
    with pytest.raises(data.DataIntegrityError):
        data.fetch(tmp_path, sha256=data.sha256_of(ARFF), download=lambda _: ARFF)


def test_fetch_retries_then_gives_up(tmp_path: Path) -> None:
    attempts = 0

    def failing(_: str) -> bytes:
        nonlocal attempts
        attempts += 1
        raise urllib.error.URLError("offline")

    with pytest.raises(data.DownloadError, match="URLError"):
        data.fetch(tmp_path, download=failing, retries=2, backoff_s=0)
    assert attempts == 3


def test_load_turns_impossible_zeros_into_missing(tmp_path: Path) -> None:
    (tmp_path / DATA_FILE).write_bytes(ARFF)
    sha = data.sha256_of(ARFF)
    df = data.load(tmp_path, sha256=sha)
    raw = data.load(tmp_path, sha256=sha, zeros_as_missing=False)
    row = df.iloc[2]
    for col in ("glucose", "blood_pressure", "skin_fold", "bmi"):
        assert np.isnan(row[col])
    assert row["pregnancies"] == 0  # a real value, not missing
    assert row["insulin"] == 94
    assert df["insulin"].isna().tolist() == [True, True, False]
    assert raw.loc[0, "insulin"] == 0


def test_load_needs_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="diabetes fetch"):
        data.load(tmp_path)


@pytest.mark.skipif(not (RAW_DIR / DATA_FILE).exists(), reason="real data not downloaded")
def test_real_file_loads_with_known_shape() -> None:
    df = data.load()
    assert df.shape == (768, 9)
    assert int(df[TARGET].sum()) == 268
