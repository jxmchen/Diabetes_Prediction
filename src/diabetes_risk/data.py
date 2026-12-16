"""Download the data once, verify it, and load it as a clean table.

The file is stored exactly as downloaded in data/raw/, with its source and
checksum in data/raw/MANIFEST.json. Every later load re-checks the checksum,
so a changed or corrupted file stops the analysis instead of changing results.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    COLUMNS,
    DATA_FILE,
    DATA_SHA256,
    DATA_URL,
    POSITIVE_LABEL,
    RAW_DIR,
    TARGET,
    USER_AGENT,
    ZERO_MEANS_MISSING,
)


class DataIntegrityError(RuntimeError):
    """The data file doesn't match its pinned checksum or expected format."""


class DownloadError(RuntimeError):
    """The download failed after retries."""


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise DownloadError(f"refusing a non-HTTPS URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        body: bytes = response.read()
        return body


def fetch(
    raw_dir: Path = RAW_DIR,
    *,
    url: str = DATA_URL,
    sha256: str = DATA_SHA256,
    download: Callable[[str], bytes] = _download,
    retries: int = 3,
    backoff_s: float = 2.0,
) -> Path:
    """Returns the cached data file, downloading it first if needed."""
    dest = raw_dir / DATA_FILE
    if dest.exists():
        if sha256_of(dest.read_bytes()) != sha256:
            raise DataIntegrityError(f"{dest} doesn't match its pinned checksum")
        return dest

    problem = ""
    for attempt in range(retries + 1):
        try:
            body = download(url)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            problem = type(e).__name__
        else:
            if sha256_of(body) != sha256:
                raise DataIntegrityError("the downloaded file doesn't match its pinned checksum")
            raw_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            _record(raw_dir, dest, url)
            return dest
        if attempt < retries:
            time.sleep(backoff_s * 2**attempt)
    raise DownloadError(f"couldn't download {url} ({problem})")


def _record(raw_dir: Path, dest: Path, url: str) -> None:
    path = raw_dir / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[dest.name] = {
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_of(dest.read_bytes()),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def parse_arff(text: str) -> pd.DataFrame:
    """Reads this dataset's ARFF file: numeric attributes, then a nominal class.

    A small parser for the one file this project uses, so the format is
    checked exactly rather than trusted.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    attributes: list[str] = []
    rows: list[list[str]] = []
    in_data = False
    for ln in lines:
        if not ln or ln.startswith("%"):
            continue
        lower = ln.lower()
        if not in_data and lower.startswith("@attribute"):
            attributes.append(ln.split()[1].strip("'\""))
        elif lower.startswith("@data"):
            in_data = True
        elif in_data:
            rows.append([v.strip() for v in ln.split(",")])
    expected = [*COLUMNS, "class"]
    if attributes != expected:
        raise DataIntegrityError(f"unexpected columns {attributes}, expected {expected}")
    if any(len(r) != len(expected) for r in rows):
        raise DataIntegrityError("a data row has the wrong number of values")

    df = pd.DataFrame(rows, columns=expected)
    out = df[list(COLUMNS)].astype(float).rename(columns=COLUMNS)
    out[TARGET] = (df["class"] == POSITIVE_LABEL).astype(int)
    unknown = set(df["class"]) - {POSITIVE_LABEL, "tested_negative"}
    if unknown:
        raise DataIntegrityError(f"unexpected class labels {sorted(unknown)}")
    return out


def load(
    raw_dir: Path = RAW_DIR, *, zeros_as_missing: bool = True, sha256: str = DATA_SHA256
) -> pd.DataFrame:
    """The 768 rows with readable column names; impossible zeros become NaN."""
    path = raw_dir / DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run diabetes fetch` first")
    body = path.read_bytes()
    if sha256_of(body) != sha256:
        raise DataIntegrityError(f"{path} doesn't match its pinned checksum")
    df = parse_arff(body.decode("utf-8"))
    if zeros_as_missing:
        df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0.0, np.nan)
    return df
