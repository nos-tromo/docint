"""Tabular reader: CSV/TSV/Parquet/Excel, one Document per row.

Social exports are not tables any more: they arrive as ``me-dossier/1`` JSON and
are read by ``docint/core/ingest/social_linker.py``.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from loguru import logger
from typing_extensions import override

from docint.utils.hashing import compute_file_hash, ensure_file_hash
from docint.utils.metadata_sanitize import sanitize_for_json
from docint.utils.mimetype import get_mimetype

RowFilter = Callable[[dict[str, Any]], bool]
ORIGINAL_INDEX_COL = "_original_row_index"

#: Keys a column never sets: the row structure the reader writes itself, and
#: every key a source's file is named or found by downstream.
RESERVED_METADATA_KEYS = frozenset(
    {
        "origin",
        "source",
        "table",
        "ft",
        "file_path",
        "file_name",
        "filename",
        "file_hash",
        "path",
        "source_path",
        "source_file",
    }
)


@dataclass(slots=True)
class TableReader(BaseReader):
    r"""Reads tabular data from CSV, TSV, XLSX, or Parquet files.

    Args:
        BaseReader (_type_): _base class for all readers_
        text_cols (list[str] | str | None, optional): Column(s) to use for text content.
            If None, will guess based on column names or content.
            Defaults to None.
        metadata_cols (list[str] | set[str] | str | None, optional): Columns to include in metadata.
            If None, all columns except text_cols will be included.
            If a string, it will be treated as a single column name.
            Defaults to None.
        id_col (str | None, optional): Column to use as document ID.
            If None, no ID will be set.
            Defaults to None.
        combine_with (str, optional): String to join multiple text columns.
            Defaults to "\n".
        row_filter (RowFilter | None, optional): Function to filter rows.
            If None, all rows will be included.
            Defaults to None.
        row_query (str | None, optional): Pandas-style query applied before iterating rows.
            If provided, rows that do not satisfy the expression are excluded.
            Defaults to None.
        limit (int | None, optional): Maximum number of rows to read.
            If None, all rows will be read.
            Defaults to None.
        auto_text_guess (bool, optional): Whether to automatically guess text columns.
            If True, will use a heuristic to find likely text columns.
            If False, requires text_cols to be set.
            Defaults to True.
        encoding (str, optional): Encoding to use for reading files.
            Defaults to "utf-8".
        excel_sheet (str | int | None, optional): Sheet name or index for XLSX files.
            If None, will read the first sheet.
            Defaults to None.
        csv_sep (str | None, optional): Separator for CSV/TSV files.
            If None, TSV files use "\t" and CSV files use automatic delimiter
            detection with a fallback to ",".

    Raises:
        ValueError: If an unsupported file type is provided.

    Returns:
        _type_: A list of Document objects, each containing text and metadata.
    """

    # Accept either a single column name or a list; normalize in __post_init__
    text_cols: list[str] | str | None = None
    metadata_cols: list[str] | set[str] | str | None = None
    id_col: str | None = None
    combine_with: str = "\n"
    row_filter: RowFilter | None = None
    limit: int | None = None
    row_query: str | None = None
    auto_text_guess: bool = True
    encoding: str = "utf-8"
    excel_sheet: str | int | None = None  # for XLSX
    csv_sep: str | None = None  # allow overriding delimiter

    def __post_init__(self) -> None:
        """Normalize configuration options."""
        # Normalize config
        if isinstance(self.text_cols, str):
            self.text_cols = [self.text_cols]
        # convert iterables in a future refactor if needed; today we accept str|list only
        if isinstance(self.metadata_cols, str):
            self.metadata_cols = {self.metadata_cols}
        if isinstance(self.metadata_cols, set):
            self.metadata_cols = list(self.metadata_cols)

        if self.combine_with is None:
            self.combine_with = "\n"  # pyrefly: ignore[bad-assignment]  # defensive None guard (field is str)

    # --- Helpers ---
    def _guess_text_cols(self, df: pd.DataFrame) -> list[str]:
        """Guess the text columns in a DataFrame based on common patterns.

        Args:
            df (pd.DataFrame): The input DataFrame.

        Returns:
            list[str]: A list of column names that are likely to contain text.
        """
        preferred = [
            "title",
            "headline",
            "text",
            "content",
            "body",
            "description",
            "abstract",
            "notes",
            "message",
            "summary",
        ]
        hits = [c for c in df.columns if c.lower() in preferred]
        if hits:
            order = {n: i for i, n in enumerate(preferred)}
            hits.sort(key=lambda c: order.get(c.lower(), 999))
            return hits
        # fallback: string-like with longer average length
        candidates: list[tuple[str, float]] = []
        for c in df.columns:
            if df[c].dtype == "object" or pd.api.types.is_string_dtype(df[c]):
                s = df[c].dropna().astype(str).head(200)
                if not s.empty:
                    avg = s.str.len().mean()
                    if avg >= 12:
                        candidates.append((c, avg))
        candidates.sort(key=lambda x: -x[1])
        return [c for c, _ in candidates[:3]] or [df.columns[0]]

    def _combine_text(self, row: pd.Series, cols: list[str]) -> str:
        """Combine text from specified columns in a DataFrame row.

        Args:
            row (pd.Series): The input DataFrame row.
            cols (list[str]): The list of column names to combine.

        Returns:
            str: The combined text from the specified columns.
        """
        parts: list[str] = []
        for c in cols:
            v = row.get(c, "")
            if pd.isna(v):
                continue
            parts.append(str(v))
        return self.combine_with.join(parts).strip()

    def _detect_csv_separator(self, file_path: Path) -> str:
        """Detect the delimiter used by a CSV file.

        Args:
            file_path (Path): Path to the CSV file.

        Returns:
            str: The detected delimiter, or "," as a safe fallback.
        """
        default_separator = ","
        candidates = [",", ";", "\t", "|"]
        try:
            sample = file_path.read_text(encoding=self.encoding, errors="replace")[:8192]
        except OSError:
            return default_separator

        if not sample.strip():
            return default_separator

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="".join(candidates))
            if dialect.delimiter in candidates:
                return dialect.delimiter
        except csv.Error:
            pass

        counts = {delimiter: sample.count(delimiter) for delimiter in candidates}
        detected = max(counts, key=lambda delimiter: counts[delimiter])
        return detected if counts[detected] > 0 else default_separator

    def iter_documents(self, file: str | Path, **kwargs: Any) -> Iterator[Document]:
        """Yield ``Document`` objects from a tabular file row by row.

        Streaming variant of :meth:`load_data` introduced in Phase 2 of
        the ingestion-streaming generalisation. The underlying DataFrame
        is still loaded eagerly (pandas / pyarrow expose no stream-friendly
        reader for every format), but per-row yield
        lets the ingestion pipeline flush enrichment batches mid-file
        — large CSVs and Parquet files no longer materialise every
        ``Document`` before any node persistence happens.

        Args:
            file: The path to the table file.
            **kwargs: Additional keyword arguments forwarded by the
                ingestion pipeline (notably ``extra_info`` carrying
                a pre-computed ``file_hash``).

        Yields:
            Document: One per non-filtered, non-empty row, in input
                order.

        Raises:
            ValueError: If the file type is unsupported.
        """
        logger.info("[TableReader] Loading table from {}", file)
        file_path = Path(file) if not isinstance(file, Path) else file
        suffix = file_path.suffix.lower()
        extra_info_arg = kwargs.get("extra_info", {})
        extra_info: dict[str, Any] = extra_info_arg if isinstance(extra_info_arg, dict) else {}

        file_hash = extra_info.get("file_hash")
        if file_hash is None:
            file_hash = compute_file_hash(file_path)
        mimetype = get_mimetype(file_path)

        # --- Load to DataFrame ---
        if suffix in {".csv", ".tsv"}:
            if self.csv_sep:
                sep = self.csv_sep
            elif suffix == ".tsv":
                sep = "\t"
            else:
                sep = self._detect_csv_separator(file_path)
            df = pd.read_csv(file_path, sep=sep, encoding=self.encoding)
            ft_extras = {"csv": {"sep": sep}}
        elif suffix in {".xlsx", ".xls"}:
            # If excel_sheet is None, pandas would return a dict of DataFrames, which
            # breaks later when we call reset_index on it. Default to first sheet (0)
            # unless the user explicitly set a sheet name/index.
            effective_sheet = self.excel_sheet if self.excel_sheet is not None else 0
            df = pd.read_excel(file_path, sheet_name=effective_sheet)
            sheet = str(effective_sheet)  # Ensure sheet is a string
            ft_extras = {"excel": {"sheet": sheet}}
        elif suffix == ".parquet":
            df = pd.read_parquet(file_path)
            ft_extras = {"parquet": cast(dict[str, str], {})}
        else:
            logger.error("ValueError: Unsupported table type: {}", suffix)
            raise ValueError(f"Unsupported table type: {suffix}")

        row_query_applied = False
        row_query_error: str | None = None
        if self.row_query:
            try:
                df = df.query(self.row_query)
                row_query_applied = True
            except Exception as exc:  # pragma: no cover - log and continue
                row_query_error = str(exc)
                logger.warning(
                    "Failed to apply row_query='{}' to {}: {}",
                    self.row_query,
                    file_path,
                    exc,
                )

        df[ORIGINAL_INDEX_COL] = df.index
        df = df.reset_index(drop=True)
        if self.text_cols is None:
            text_cols = self._guess_text_cols(df)
        elif isinstance(self.text_cols, str):
            text_cols = [self.text_cols]
        else:
            text_cols = self.text_cols
        effective_id_col = self.id_col
        meta_cols = (
            [c for c in df.columns if c not in set(text_cols)]
            if self.metadata_cols is None
            else [c for c in df.columns if c in self.metadata_cols]
        )
        if ORIGINAL_INDEX_COL in meta_cols:
            meta_cols.remove(ORIGINAL_INDEX_COL)
        reserved = RESERVED_METADATA_KEYS | set(extra_info)
        shadowing = [c for c in meta_cols if c in reserved]
        if shadowing:
            # The names are the reader's own keys, so logging them reveals no content.
            logger.warning(
                "[TableReader] Kept the reader's own value for {} same-named column(s): {}",
                len(shadowing),
                ", ".join(sorted(map(str, shadowing))),
            )
            meta_cols = [c for c in meta_cols if c not in reserved]

        n_rows, n_cols = len(df), len(df.columns)
        columns = [c for c in df.columns if c != ORIGINAL_INDEX_COL]
        column_types = {col: str(dtype) for col, dtype in df.dtypes.items() if col != ORIGINAL_INDEX_COL}
        count = 0

        for i, row in df.iterrows():
            row_dict = {k: (None if pd.isna(v) else v) for k, v in row.items()}
            original_row_index = row_dict.pop(ORIGINAL_INDEX_COL, None)
            if self.row_filter and not self.row_filter(cast(dict[str, Any], row_dict)):
                continue

            content = self._combine_text(row, text_cols)

            if not content.strip():
                continue

            table_info: dict[str, Any] = {
                "columns": columns,
                "column_types": column_types,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "row_index": i,
                "original_row_index": original_row_index,
                "row_query": self.row_query,
                "row_query_applied": row_query_applied,
                "row_limit": self.limit,
            }
            if row_query_error:
                table_info["row_query_error"] = row_query_error

            metadata: dict[str, Any] = {
                "origin": {
                    "filename": file_path.name,
                    "filetype": mimetype or "",
                },
                "source": "table",
                "table": table_info,
                "ft": ft_extras,
            }
            if extra_info:
                metadata.update(extra_info)

            for k in meta_cols:
                metadata[k] = row_dict.get(k, "")

            ensure_file_hash(metadata, file_hash=file_hash)
            # Pandas emits non-JSON-serializable scalars (e.g. datetime.time
            # from Excel time cells, pd.Timestamp, Decimal, numpy scalars)
            # which would later crash DocStore persistence inside
            # ``json.dumps``. Sanitize once before Document construction so
            # every downstream consumer — node parsers, embedding clients,
            # and the SQLiteKVStore sink — sees only JSON-safe leaves.
            metadata = sanitize_for_json(metadata)

            # Only set doc_id if present; passing None triggers Pydantic validation in some versions
            if effective_id_col and row_dict.get(effective_id_col) is not None:
                yield Document(
                    text=content,
                    metadata=metadata,
                    doc_id=str(row_dict[effective_id_col]),
                )
            else:
                yield Document(
                    text=content,
                    metadata=metadata,
                )
            count += 1
            if self.limit and count >= self.limit:
                break

    @override
    def load_data(self, file: str | Path, **kwargs: Any) -> list[Document]:  # pyrefly: ignore[bad-override]  # llama-index BaseReader.load_data; runtime-compatible
        """Eager-list shim over :meth:`iter_documents` for legacy callers.

        Args:
            file (str | Path): The path to the file to load.
            **kwargs (Any): Additional keyword arguments forwarded to the reader.

        Returns:
            list[Document]: A list of Document objects representing the loaded data.

        Raises:
            ValueError: If the file type is unsupported.
        """
        return list(self.iter_documents(file, **kwargs))
