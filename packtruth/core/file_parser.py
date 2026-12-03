"""
PackTruth Part 1 – File Parser
Accepts CSV, XLSX/XLS, JSON uploads and returns a raw pandas DataFrame
together with metadata about the source file.

Hardened for Part 2:
  - File-size limit (default 100 MB)
  - Empty-file detection
  - Duplicate column name deduplication
  - All-NaN header row detection
  - Safe exception propagation
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Union

import pandas as pd


# Maximum upload size in bytes (default 100 MB)
MAX_FILE_SIZE_BYTES: int = 100 * 1024 * 1024

SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xls", "json"}


class FileParseError(Exception):
    """Raised when a file cannot be parsed."""


def parse_file(
    source: Union[str, Path, bytes, io.IOBase],
    filename: str = "",
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> tuple[pd.DataFrame, dict]:
    """
    Parse a user-supplied file into a DataFrame.

    Parameters
    ----------
    source         : file path, raw bytes, or file-like object
    filename       : original filename (used to infer format when source is bytes/IO)
    max_size_bytes : reject files larger than this (default 100 MB)

    Returns
    -------
    (df, meta) where meta contains keys:
        filename, format, raw_rows, raw_cols, sheet_names (xlsx only)

    Raises
    ------
    FileParseError for any unrecoverable parse problem.
    """
    ext = _get_extension(source, filename)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileParseError(f"File not found: {path}")
        raw_bytes = path.read_bytes()
        filename = filename or path.name
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = source.read()

    # ── Size check ────────────────────────────────────────────────────────────
    if len(raw_bytes) == 0:
        raise FileParseError("The uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_size_bytes:
        mb = len(raw_bytes) / (1024 * 1024)
        limit_mb = max_size_bytes / (1024 * 1024)
        raise FileParseError(
            f"File is too large ({mb:.1f} MB). Maximum allowed size is {limit_mb:.0f} MB."
        )

    df, meta = _dispatch(raw_bytes, ext, filename)

    # ── Post-parse validation ─────────────────────────────────────────────────
    if df.empty:
        raise FileParseError("The file was parsed but contains no data rows.")

    # Deduplicate column names (Unnamed: 0 / duplicates from bad spreadsheets)
    df = _deduplicate_columns(df)

    meta.update({"filename": filename, "format": ext, "raw_rows": len(df), "raw_cols": len(df.columns)})
    return df, meta


# ── private helpers ────────────────────────────────────────────────────────────

def _get_extension(source, filename: str) -> str:
    name = filename
    if not name and isinstance(source, (str, Path)):
        name = str(source)
    ext = Path(name).suffix.lower().lstrip(".")
    if not ext:
        raise FileParseError(
            "Could not determine file format: no file extension found. "
            "Please provide a filename with a supported extension (csv, xlsx, xls, json)."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise FileParseError(
            f"Unsupported file format '.{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    return ext


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename duplicate column names by appending _1, _2, … suffixes."""
    seen: dict[str, int] = {}
    new_cols = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    df.columns = new_cols
    return df


def _dispatch(raw: bytes, ext: str, filename: str) -> tuple[pd.DataFrame, dict]:
    meta: dict = {}
    buf = io.BytesIO(raw)

    if ext == "csv":
        df = _read_csv(buf)

    elif ext in {"xlsx", "xls"}:
        engine = "openpyxl" if ext == "xlsx" else "xlrd"
        try:
            xl = pd.ExcelFile(buf, engine=engine)
        except Exception as e:
            raise FileParseError(f"Could not open Excel file: {e}") from e
        meta["sheet_names"] = xl.sheet_names
        if not xl.sheet_names:
            raise FileParseError("Excel file has no sheets.")
        # Use the first non-empty sheet
        df = None
        for sheet in xl.sheet_names:
            try:
                candidate = xl.parse(sheet)
            except Exception:
                continue
            if not candidate.empty:
                df = candidate
                meta["active_sheet"] = sheet
                break
        if df is None:
            raise FileParseError("All sheets in the Excel file are empty.")

    elif ext == "json":
        df = _read_json(buf)

    else:
        raise FileParseError(f"Unhandled extension: {ext}")

    # Normalise column names: strip whitespace, replace None/NaN headers
    df.columns = [
        str(c).strip() if (c is not None and str(c).strip() not in {"", "nan", "None"})
        else f"column_{i}"
        for i, c in enumerate(df.columns)
    ]
    return df, meta


def _read_csv(buf: io.BytesIO) -> pd.DataFrame:
    """Try common encodings and delimiters. Raises FileParseError on failure."""
    buf.seek(0)
    raw_bytes = buf.read()

    if len(raw_bytes) == 0:
        raise FileParseError("CSV file is empty.")

    raw_text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            raw_text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            pass
    if raw_text is None:
        raise FileParseError("Could not decode CSV file (tried utf-8, latin-1, cp1252).")

    # Reject completely empty text
    stripped = raw_text.strip()
    if not stripped:
        raise FileParseError("CSV file contains only whitespace.")

    errors: list[str] = []
    for sep in (",", ";", "\t", "|"):
        try:
            df = pd.read_csv(io.StringIO(raw_text), sep=sep, low_memory=False)
            if len(df.columns) > 1 and len(df) >= 0:
                return df
        except Exception as exc:
            errors.append(str(exc))

    # Single-column CSV is valid (edge case)
    try:
        df = pd.read_csv(io.StringIO(raw_text), low_memory=False)
        if not df.empty:
            return df
    except Exception as exc:
        errors.append(str(exc))

    raise FileParseError(
        f"Could not parse CSV. Tried comma, semicolon, tab, pipe delimiters. "
        f"Last error: {errors[-1] if errors else 'unknown'}"
    )


def _read_json(buf: io.BytesIO) -> pd.DataFrame:
    buf.seek(0)
    raw = buf.read()
    if not raw.strip():
        raise FileParseError("JSON file is empty.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        try:
            data = json.loads(raw.decode("latin-1"))
        except Exception as e:
            raise FileParseError(f"Could not decode JSON file: {e}") from e
    except json.JSONDecodeError as e:
        raise FileParseError(f"Malformed JSON: {e}") from e

    if isinstance(data, list):
        if len(data) == 0:
            raise FileParseError("JSON file contains an empty array.")
        return pd.DataFrame(data)
    if isinstance(data, dict):
        for orient in ("records", "split", "index", "columns", "values"):
            try:
                result = pd.read_json(io.StringIO(json.dumps(data)), orient=orient)
                if not result.empty:
                    return result
            except Exception:
                pass
    raise FileParseError(
        "JSON format not recognised. Expected a list of records or a standard "
        "pandas JSON orient (records/split/index/columns/values)."
    )
