"""Streaming data preparation, conservative family grouping, and stable splits."""

from __future__ import annotations

import csv
import contextlib
import hashlib
import html
import itertools
import json
import math
import os
import re
import sqlite3
import tempfile
import unicodedata
import zipfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator

from .io_utils import atomic_write_json, hash_file, stable_digest


ASIN_RE = re.compile(r"^[A-Z0-9]{10}$")
TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
NON_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
BESTSELLER_BADGE_RE = re.compile(
    r"(?ix)(?:\[\s*(?:amazon(?:'s)?\s+)?best[\s-]?seller(?:\s+(?:badge|rank))?\s*\]"
    r"|\bamazon(?:'s)?\s+best[\s-]?seller(?:\s+badge)?\b"
    r"|\#\s?\d+\s+best[\s-]?seller\b"
    r"|\bbest[\s-]?seller\s+(?:badge|rank)\b)"
)
QUANTITY_RE = re.compile(
    r"(?i)\b\d+(?:\.\d+)?\s*(?:packs?|pieces?|pcs?|sets?|pairs?|counts?|ct|items?)\b"
)
SIZE_PHRASE_RE = re.compile(r"(?i)\bsize\s+\d+(?:\.\d+)?\b")
DIMENSION_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?(?:\s*[x×]\s*\d+(?:\.\d+)?)?\b")
SIZE_WORDS = {"xxs", "xs", "s", "m", "l", "xl", "xxl", "xxxl", "one", "size", "small", "medium", "large"}
COLOR_WORDS = {
    "black", "white", "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
    "grey", "gray", "silver", "gold", "beige", "navy", "teal", "maroon", "clear", "transparent",
    "multicolor", "multicolour", "rose",
}
MEASURE_RE = re.compile(r"^(?:\d+(?:\.\d+)?(?:cm|mm|m|in|inch|inches|ft|oz|g|kg|lb|lbs|ml|l))$")


def canonicalize_asin(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text or text.casefold() in {"nan", "none", "null"} or not ASIN_RE.fullmatch(text):
        return None
    return text


def parse_label(value: Any) -> int | None:
    """Parse only explicit binary values; unknown strings and numeric codes stay invalid."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)) and float(value) in (0.0, 1.0):
            return int(value)
        return None
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n"}:
        return 0
    return None


def clean_title(value: Any) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    if text.strip().casefold() in {"", "nan", "none", "null", "na"}:
        return ""
    text = TAG_RE.sub(" ", text)
    text = BESTSELLER_BADGE_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split()).strip()


def normalize_title(value: Any) -> str:
    cleaned = clean_title(value)
    return " ".join(token.casefold() for token in TOKEN_RE.findall(cleaned))


def variant_title(value: Any, minimum_tokens: int = 5) -> str | None:
    """Remove common color, size, and quantity tokens; require a substantive phrase."""
    text = clean_title(value)
    text = QUANTITY_RE.sub(" ", text)
    text = SIZE_PHRASE_RE.sub(" ", text)
    text = DIMENSION_RE.sub(" ", text)
    tokens = normalize_title(text).split()
    kept: list[str] = []
    for token in tokens:
        if token in COLOR_WORDS or token in SIZE_WORDS or MEASURE_RE.fullmatch(token):
            continue
        kept.append(token)
    if len(kept) < minimum_tokens:
        return None
    return " ".join(kept)


def normalize_category(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text or text.casefold() in {"nan", "none", "null", "na"}:
        return ""
    return " ".join(text.split()).casefold()


def parse_purchase_count(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text or text.casefold() in {"nan", "none", "null", "na", "n/a"}:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def stable_split_for_family(family_id: str, seed: int, fractions: tuple[float, float] = (0.70, 0.15)) -> str:
    first, second = fractions
    if first <= 0 or second <= 0 or first + second >= 1:
        raise ValueError("Split fractions must be positive and sum to less than one.")
    bucket = int(stable_digest(f"split:{seed}:{family_id}", length=16), 16) / float(16**16)
    if bucket < first:
        return "train"
    if bucket < first + second:
        return "validation"
    return "test"


def stable_sample_family(family_id: str, seed: int, fraction: float) -> bool:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("sample_fraction must be in (0, 1].")
    bucket = int(stable_digest(f"sample:{seed}:{family_id}", length=16), 16) / float(16**16)
    return bucket < fraction


class UnionFind:
    def __init__(self, size: int) -> None:
        import numpy as np

        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.uint8)

    def find(self, item: int) -> int:
        parent = self.parent
        while int(parent[item]) != item:
            parent[item] = parent[int(parent[item])]
            item = int(parent[item])
        return item

    def union(self, left: int, right: int) -> bool:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return False
        rank = self.rank
        if rank[root_left] < rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if rank[root_left] == rank[root_right]:
            rank[root_left] += 1
        return True


def _text_or_empty(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "null"} else text


def _iter_chunks(connection: sqlite3.Connection, query: str, params: tuple[Any, ...] = (), batch_size: int = 50000) -> Iterator[list[tuple[Any, ...]]]:
    cursor = connection.execute(query, params)
    while rows := cursor.fetchmany(batch_size):
        yield rows


@contextlib.contextmanager
def open_csv_source(path: str | Path, member: str = "amz_uk_processed_data.csv") -> Iterator[Any]:
    """Open either a CSV file directly or the configured CSV member of a ZIP archive."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Dataset source not found: {source_path}")
    if zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path) as zipped:
            if member not in zipped.namelist():
                matches = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
                raise FileNotFoundError(f"Archive member {member!r} is missing. CSV members: {matches}")
            with zipped.open(member) as handle:
                yield handle
    elif source_path.suffix.casefold() == ".csv":
        with source_path.open("rb") as handle:
            yield handle
    else:
        raise ValueError(f"Dataset source must be a CSV file or ZIP archive: {source_path}")


def _make_schema() -> Any:
    import pyarrow as pa

    return pa.schema([
        ("asin", pa.string()),
        ("title", pa.string()),
        ("normalized_title", pa.string()),
        ("variant_title", pa.string()),
        ("category_id", pa.string()),
        ("label", pa.int8()),
        ("family_id", pa.string()),
        ("split", pa.string()),
        ("selected", pa.bool_()),
    ])


def _preparation_identity(config: dict[str, Any], source_hash: str) -> dict[str, Any]:
    source = config["source"]
    source_path = Path(source.get("archive", source.get("path", "")))
    is_archive = zipfile.is_zipfile(source_path)
    data = config["data"]
    return {
        "source_sha256": source_hash,
        "source_member": source.get("member", "amz_uk_processed_data.csv") if is_archive else source_path.name,
        "source_columns": config["source"]["columns"],
        "seed": int(config["experiment"]["seed"]),
        "sample_fraction": float(data["sample_fraction"]),
        "train_fraction": float(data["train_fraction"]),
        "validation_fraction": float(data["validation_fraction"]),
        "grouping": data["grouping"],
    }


def preparation_fingerprint(config: dict[str, Any]) -> str:
    """Fingerprint source contents and all settings that affect grouping/sampling."""
    from .io_utils import file_fingerprint

    source_path = Path(config["source"].get("archive", config["source"].get("path", "")))
    source_hash = hash_file(source_path)
    payload = json.dumps(_preparation_identity(config, source_hash), sort_keys=True, separators=(",", ":"), default=str)
    return file_fingerprint((payload,))


def prepare_or_reuse_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Prepare once, reuse only an exactly matching manifest, and never overwrite a different cohort."""
    output_root = Path(config["output"]["root"])
    source_path = Path(config["source"].get("archive", config["source"].get("path", "")))
    if not source_path.is_file():
        raise FileNotFoundError(f"Dataset source not found: {source_path}")
    source_hash = hash_file(source_path)
    identity = _preparation_identity(config, source_hash)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
    expected_files = ["full_manifest.parquet", "subset.parquet", "purchase_subset.parquet", "group_rules.json", "prepare_audit.json"]
    preparation_outputs = [*expected_files, "near_duplicate_capped_blocks.csv"]
    existing = [output_root / name for name in preparation_outputs if (output_root / name).exists()]
    staging_root = output_root / ".staging"
    if staging_root.is_dir() and any(staging_root.iterdir()):
        raise FileExistsError(f"Preparation staging data at {staging_root} is nonempty; choose a fresh output root.")
    if existing:
        audit_path = output_root / "prepare_audit.json"
        if not all(path.is_file() for path in (output_root / name for name in expected_files)) or not audit_path.is_file():
            raise FileExistsError(f"Prepared data at {output_root} is incomplete; refusing to overwrite or infer a split.")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("preparation_identity_sha256") != digest or audit.get("preparation_identity") != identity:
            raise FileExistsError(f"Prepared data at {output_root} belongs to a different source or split configuration; choose a fresh output root.")
        if hash_file(source_path) != source_hash:
            raise RuntimeError("Dataset source changed while checking prepared-data identity.")
        return {**audit, "reused": True}
    # The artifact root may already hold shared model caches or smoke-run outputs. Refuse only
    # files owned by dataset preparation (checked above) and nonempty preparation staging data.
    prepared_config = dict(config)
    prepared_config["_source_sha256"] = source_hash
    result = prepare_dataset(prepared_config)
    return {**result, "reused": False}


def prepare_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Stream the configured CSV, group families across all eligible rows, and emit manifests."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = config["source"]
    output_root = Path(config["output"]["root"])
    output_root.mkdir(parents=True, exist_ok=True)
    archive = Path(source.get("archive", source.get("path", "")))
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset source not found: {archive}")
    member = source["member"]
    columns = source["columns"]
    seed = int(config["experiment"]["seed"])
    sample_fraction = float(config["data"]["sample_fraction"])
    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError("data.sample_fraction must be in (0, 1].")
    split_fractions = (float(config["data"]["train_fraction"]), float(config["data"]["validation_fraction"]))
    if sum(split_fractions) >= 1 or min(split_fractions) <= 0:
        raise ValueError("Train and validation fractions must be positive and sum to less than one.")
    group_cfg = config["data"]["grouping"]
    source_hash = str(config.get("_source_sha256") or hash_file(archive))

    with open_csv_source(archive, member) as raw_handle:
        header = next(csv.reader((line.decode("utf-8", errors="replace") for line in raw_handle), delimiter=","), [])
    required = [columns["asin"], columns["title"], columns["label"]]
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f"Required CSV columns are missing: {missing}")
    available_cols = [name for name in [*required, columns.get("category"), columns.get("purchase")] if name and name in header]

    audit_counts: Counter[str] = Counter()
    temp_parent = output_root / ".staging"
    temp_parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.TemporaryDirectory(prefix="prepare-", dir=temp_parent)
    staging_path = Path(tmp_dir.name) / "staging.sqlite"
    connection = sqlite3.connect(staging_path)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-131072")
        connection.execute(
            "CREATE TABLE products (asin TEXT PRIMARY KEY, label_mask INTEGER NOT NULL, title TEXT NOT NULL, "
            "normalized_title TEXT NOT NULL, variant_title TEXT, category_name TEXT NOT NULL, purchase REAL, source_rows INTEGER NOT NULL)"
        )
        upsert = (
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, 1) "
            "ON CONFLICT(asin) DO UPDATE SET "
            "label_mask=(products.label_mask | excluded.label_mask), "
            "title=CASE WHEN excluded.normalized_title<>'' AND (products.normalized_title='' OR "
            "(excluded.normalized_title, excluded.title)<(products.normalized_title, products.title)) "
            "THEN excluded.title ELSE products.title END, "
            "normalized_title=CASE WHEN excluded.normalized_title<>'' AND (products.normalized_title='' OR "
            "(excluded.normalized_title, excluded.title)<(products.normalized_title, products.title)) "
            "THEN excluded.normalized_title ELSE products.normalized_title END, "
            "variant_title=CASE WHEN excluded.normalized_title<>'' AND (products.normalized_title='' OR "
            "(excluded.normalized_title, excluded.title)<(products.normalized_title, products.title)) "
            "THEN excluded.variant_title ELSE products.variant_title END, "
            "category_name=CASE WHEN products.category_name='' THEN excluded.category_name "
            "WHEN excluded.category_name='' THEN products.category_name ELSE min(products.category_name, excluded.category_name) END, "
            "purchase=CASE WHEN products.purchase IS NULL THEN excluded.purchase WHEN excluded.purchase IS NULL "
            "THEN products.purchase ELSE max(products.purchase, excluded.purchase) END, "
            "source_rows=products.source_rows+1"
        )
        chunk_rows = int(source.get("chunk_rows", 50000))
        read_cols = list(dict.fromkeys(available_cols))
        chunk_number = 0
        with open_csv_source(archive, member) as raw_handle:
            reader = pd.read_csv(raw_handle, usecols=read_cols, dtype=str, chunksize=chunk_rows, encoding="utf-8", encoding_errors="replace")
            for frame in reader:
                chunk_number += 1
                values = [frame[name].tolist() for name in read_cols]
                rows_to_insert: list[tuple[Any, ...]] = []
                for row in zip(*values):
                    audit_counts["raw_rows"] += 1
                    row_values = dict(zip(read_cols, row))
                    asin = canonicalize_asin(row_values.get(columns["asin"]))
                    if asin is None:
                        audit_counts["invalid_id_rows"] += 1
                    label = parse_label(row_values.get(columns["label"]))
                    if label is None:
                        audit_counts["invalid_label_rows"] += 1
                    else:
                        audit_counts[f"label_{label}_rows"] += 1
                    raw_title = row_values.get(columns["title"])
                    title = clean_title(raw_title)
                    normalized = normalize_title(title)
                    raw_title_text = _text_or_empty(raw_title)
                    if raw_title_text and BESTSELLER_BADGE_RE.search(html.unescape(raw_title_text)):
                        audit_counts["bestseller_badge_removed_rows"] += 1
                    if not normalized:
                        audit_counts["invalid_title_rows"] += 1
                    category = normalize_category(row_values.get(columns.get("category", "")))
                    purchase_raw = row_values.get(columns.get("purchase", ""))
                    if _text_or_empty(purchase_raw):
                        audit_counts["purchase_reported_rows"] += 1
                        purchase = parse_purchase_count(purchase_raw)
                        if purchase is None:
                            audit_counts["purchase_invalid_rows"] += 1
                        else:
                            audit_counts["purchase_valid_rows"] += 1
                            if purchase == 0:
                                audit_counts["purchase_zero_rows"] += 1
                            else:
                                audit_counts["purchase_nonzero_rows"] += 1
                    else:
                        purchase = None
                        audit_counts["purchase_missing_rows"] += 1
                    if asin is None or label is None:
                        continue
                    rows_to_insert.append((
                        asin,
                        2 if label == 1 else 1,
                        title if normalized else "",
                        normalized,
                        variant_title(title, int(group_cfg["variant_min_tokens"])) if normalized else None,
                        category,
                        purchase,
                    ))
                connection.executemany(upsert, rows_to_insert)
                connection.commit()
                staged = connection.execute("SELECT COUNT(*) FROM products").fetchone()[0]
                print(f"[prepare] chunks={chunk_number} raw_rows={audit_counts['raw_rows']:,} staged_asins={staged:,}", flush=True)

        connection.execute("CREATE TABLE eligible (idx INTEGER PRIMARY KEY, asin TEXT UNIQUE NOT NULL, title TEXT NOT NULL, normalized_title TEXT NOT NULL, variant_title TEXT, category_name TEXT NOT NULL, label INTEGER NOT NULL, purchase REAL, family_root INTEGER, family_id TEXT, split TEXT, selected INTEGER)")
        audit_counts["duplicate_source_rows"] = int(connection.execute("SELECT COALESCE(SUM(source_rows-1), 0) FROM products").fetchone()[0])
        audit_counts["conflicting_asins"] = int(connection.execute("SELECT COUNT(*) FROM products WHERE label_mask=3").fetchone()[0])
        audit_counts["asins_without_valid_title"] = int(connection.execute("SELECT COUNT(*) FROM products WHERE label_mask IN (1,2) AND normalized_title=''").fetchone()[0])
        product_cursor = connection.execute(
            "SELECT asin, title, normalized_title, variant_title, category_name, label_mask, purchase "
            "FROM products WHERE label_mask IN (1,2) AND normalized_title<>'' ORDER BY asin"
        )
        eligible_buffer: list[tuple[Any, ...]] = []
        next_idx = 0
        while batch := product_cursor.fetchmany(50000):
            for asin, title, normalized, variant, category, label_mask, purchase in batch:
                label = 1 if label_mask == 2 else 0
                eligible_buffer.append((next_idx, asin, title, normalized, variant, category, label, purchase))
                next_idx += 1
            connection.executemany("INSERT INTO eligible (idx, asin, title, normalized_title, variant_title, category_name, label, purchase) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", eligible_buffer)
            connection.commit()
            eligible_buffer.clear()
        n_products = next_idx
        if n_products == 0:
            raise ValueError("No eligible products remain after invalid and conflicting records are excluded.")
        connection.execute("CREATE INDEX eligible_normalized_title_idx ON eligible(normalized_title)")
        connection.execute("CREATE INDEX eligible_variant_title_idx ON eligible(variant_title)")
        connection.commit()
        audit_counts["eligible_products"] = n_products
        audit_counts["eligible_positive_products"] = int(connection.execute("SELECT COUNT(*) FROM eligible WHERE label=1").fetchone()[0])
        audit_counts["eligible_negative_products"] = n_products - audit_counts["eligible_positive_products"]

        union_find = UnionFind(n_products)
        exact_groups = 0
        exact_edges = 0
        for column in ("normalized_title", "variant_title"):
            groups = connection.execute(f"SELECT {column} FROM eligible WHERE {column} IS NOT NULL AND {column}<>'' GROUP BY {column} HAVING COUNT(*)>1")
            for (key,) in groups:
                id_cursor = connection.execute(f"SELECT idx FROM eligible WHERE {column}=? ORDER BY idx", (key,))
                first = id_cursor.fetchone()
                if first is not None:
                    exact_groups += 1
                    anchor = int(first[0])
                    for (item,) in id_cursor:
                        exact_edges += int(union_find.union(anchor, int(item)))

        connection.execute("CREATE TABLE token_freq (token TEXT PRIMARY KEY, frequency INTEGER NOT NULL)")
        for rows in _iter_chunks(connection, "SELECT idx, normalized_title FROM eligible ORDER BY idx"):
            token_rows: list[tuple[str, int]] = []
            for _, normalized in rows:
                token_rows.extend((token, 1) for token in set(normalized.split()) if len(token) > 1)
            connection.executemany("INSERT INTO token_freq VALUES (?, ?) ON CONFLICT(token) DO UPDATE SET frequency=frequency+1", token_rows)
            connection.commit()
        token_frequency = dict(connection.execute("SELECT token, frequency FROM token_freq"))
        max_frequency = int(group_cfg["rare_token_max_frequency"])
        rare_count = int(group_cfg["rare_tokens_per_title"])
        connection.execute("CREATE TABLE block_members (block_key TEXT NOT NULL, idx INTEGER NOT NULL, PRIMARY KEY(block_key, idx))")
        connection.execute("CREATE INDEX block_members_key_idx ON block_members(block_key, idx)")
        for rows in _iter_chunks(connection, "SELECT idx, normalized_title FROM eligible ORDER BY idx"):
            block_rows: list[tuple[str, int]] = []
            for idx, normalized in rows:
                tokens = {token for token in normalized.split() if len(token) > 1 and token_frequency.get(token, max_frequency + 1) <= max_frequency}
                rare_tokens = sorted(tokens, key=lambda token: (token_frequency[token], token))[:rare_count]
                if len(rare_tokens) < 3:
                    continue
                for triple in itertools.combinations(rare_tokens, 3):
                    block_rows.append(("\x1f".join(sorted(triple)), int(idx)))
            connection.executemany("INSERT OR IGNORE INTO block_members VALUES (?, ?)", block_rows)
            connection.commit()
        block_cap = int(group_cfg["near_duplicate_block_cap"])
        capped_path = output_root / "near_duplicate_capped_blocks.csv"
        capped_blocks: list[tuple[str, int]] = []
        capped_count = 0
        capped_cursor = connection.execute("SELECT block_key, COUNT(*) AS block_size FROM block_members GROUP BY block_key HAVING COUNT(*)>? ORDER BY block_key", (block_cap,))
        with capped_path.open("w", encoding="utf-8", newline="") as capped_handle:
            writer = csv.writer(capped_handle)
            writer.writerow(["block_key", "size", "cap", "decision"])
            for block_key, size in capped_cursor:
                capped_count += 1
                writer.writerow([block_key.replace("\x1f", " "), int(size), block_cap, "skipped_to_bound_pairwise_work"])
        block_cursor = connection.execute("SELECT block_key, COUNT(*) FROM block_members GROUP BY block_key HAVING COUNT(*) BETWEEN 2 AND ? ORDER BY block_key", (block_cap,))
        near_comparisons = 0
        near_matches = 0
        for block_key, _ in block_cursor:
            block_rows = connection.execute(
                "SELECT e.idx, e.normalized_title FROM block_members b JOIN eligible e USING(idx) WHERE b.block_key=? ORDER BY e.idx",
                (block_key,),
            ).fetchall()
            for left_pos in range(len(block_rows)):
                left_idx, left_title = block_rows[left_pos]
                left_tokens = set(left_title.split())
                for right_pos in range(left_pos + 1, len(block_rows)):
                    right_idx, right_title = block_rows[right_pos]
                    intersection = len(left_tokens.intersection(right_title.split()))
                    union = len(left_tokens.union(right_title.split()))
                    jaccard = intersection / union if union else 0.0
                    if jaccard < float(group_cfg["near_duplicate_token_jaccard"]):
                        continue
                    near_comparisons += 1
                    ratio = SequenceMatcher(None, left_title, right_title, autojunk=False).ratio()
                    if ratio >= float(group_cfg["near_duplicate_sequence_ratio"]):
                        near_matches += int(union_find.union(int(left_idx), int(right_idx)))

        import numpy as np

        canonical = np.full(n_products, -1, dtype=np.int64)
        family_roots = np.empty(n_products, dtype=np.int64)
        split_counts: dict[str, Counter[str]] = {name: Counter() for name in ("train", "validation", "test")}
        group_batch: list[tuple[int, int]] = []
        for idx in range(n_products):
            root = union_find.find(idx)
            family_roots[idx] = root
            if canonical[root] < 0:
                canonical[root] = idx
            group_batch.append((root, idx))
            if len(group_batch) >= 50000:
                connection.executemany("UPDATE eligible SET family_root=? WHERE idx=?", group_batch)
                connection.commit()
                group_batch.clear()
        if group_batch:
            connection.executemany("UPDATE eligible SET family_root=? WHERE idx=?", group_batch)
            connection.commit()
        connection.execute("CREATE TABLE family_representatives (root INTEGER PRIMARY KEY, representative_asin TEXT NOT NULL)")
        representatives: list[tuple[int, str]] = []
        for rows in _iter_chunks(connection, "SELECT idx, asin FROM eligible ORDER BY idx"):
            for idx, asin in rows:
                idx = int(idx)
                root = int(family_roots[idx])
                if int(canonical[root]) == idx:
                    representatives.append((root, asin))
            if representatives:
                connection.executemany("INSERT INTO family_representatives VALUES (?, ?)", representatives)
                connection.commit()
                representatives.clear()
        family_count = int(connection.execute("SELECT COUNT(*) FROM family_representatives").fetchone()[0])
        split_counts = {name: Counter() for name in ("train", "validation", "test")}
        selected_rows = 0
        selected_positive = 0
        selected_family_count = 0
        update_batch: list[tuple[str, str, int, int]] = []
        assignment_cursor = connection.execute(
            "SELECT e.idx, e.label, e.family_root, e.asin, r.representative_asin "
            "FROM eligible e JOIN family_representatives r ON r.root=e.family_root ORDER BY e.idx"
        )
        while batch := assignment_cursor.fetchmany(50000):
            for idx, label, root, asin, representative_asin in batch:
                idx = int(idx)
                family_id = stable_digest(f"family:{seed}:{representative_asin}", length=16)
                split_name = stable_split_for_family(family_id, seed, split_fractions)
                selected = stable_sample_family(family_id, seed, sample_fraction)
                update_batch.append((family_id, split_name, int(selected), idx))
                split_counts[split_name]["rows"] += 1
                split_counts[split_name]["positives"] += int(label)
                if asin == representative_asin:
                    split_counts[split_name]["families"] += 1
                    selected_family_count += int(selected)
                if selected:
                    selected_rows += 1
                    selected_positive += int(label)
            connection.executemany("UPDATE eligible SET family_id=?, split=?, selected=? WHERE idx=?", update_batch)
            connection.commit()
            update_batch.clear()
        if update_batch:
            connection.executemany("UPDATE eligible SET family_id=?, split=?, selected=? WHERE idx=?", update_batch)
            connection.commit()

        connection.execute("CREATE INDEX eligible_category_name_idx ON eligible(category_name)")
        category_names = sorted(name for (name,) in connection.execute("SELECT DISTINCT category_name FROM eligible WHERE category_name<>''"))
        category_name_to_id = {name: f"cat-{index:05d}" for index, name in enumerate(category_names, start=1)}
        category_name_to_id[""] = "cat-missing"
        category_id_to_name = {value: key for key, value in category_name_to_id.items()}
        category_id_to_name["cat-unknown"] = "__unknown__"
        connection.execute("ALTER TABLE eligible ADD COLUMN category_id TEXT")
        connection.executemany("UPDATE eligible SET category_id=? WHERE category_name=?", [(value, key) for key, value in category_name_to_id.items() if key])
        connection.execute("UPDATE eligible SET category_id='cat-missing' WHERE category_name='' ")
        connection.commit()

        overlap = int(connection.execute(
            "SELECT COUNT(*) FROM (SELECT normalized_title FROM eligible GROUP BY normalized_title HAVING COUNT(DISTINCT split)>1)"
        ).fetchone()[0])
        if overlap:
            raise RuntimeError(f"Data split contains {overlap} normalized titles across multiple splits.")
        family_overlap = int(connection.execute(
            "SELECT COUNT(*) FROM (SELECT family_id FROM eligible GROUP BY family_id HAVING COUNT(DISTINCT split)>1)"
        ).fetchone()[0])
        if family_overlap:
            raise RuntimeError(f"Data split contains {family_overlap} families across multiple splits.")
        sampled_family_split_overlap = int(connection.execute(
            "SELECT COUNT(*) FROM (SELECT family_id FROM eligible GROUP BY family_id HAVING COUNT(DISTINCT selected)>1)"
        ).fetchone()[0])
        if sampled_family_split_overlap:
            raise RuntimeError("Family sampling selected only part of at least one family.")

        schema = _make_schema()
        parquet_outputs = {
            "full_manifest": output_root / "full_manifest.parquet",
            "subset": output_root / "subset.parquet",
            "purchase": output_root / "purchase_subset.parquet",
        }
        temp_outputs = {key: path.with_name(f".{path.name}.tmp") for key, path in parquet_outputs.items()}
        writers: dict[str, Any] = {}
        category_counts: dict[str, Counter[str]] = {name: Counter() for name in ("train", "validation", "test")}
        sampled_category_counts: dict[str, Counter[str]] = {name: Counter() for name in ("train", "validation", "test")}
        for split_name, category_id, count in connection.execute(
            "SELECT split, category_id, COUNT(*) FROM eligible GROUP BY split, category_id ORDER BY split, category_id"
        ):
            category_counts[str(split_name)][str(category_id)] = int(count)
        for split_name, category_id, count in connection.execute(
            "SELECT split, category_id, COUNT(*) FROM eligible WHERE selected=1 GROUP BY split, category_id ORDER BY split, category_id"
        ):
            sampled_category_counts[str(split_name)][str(category_id)] = int(count)
        for rows in _iter_chunks(connection, "SELECT asin, title, normalized_title, variant_title, category_id, label, family_id, split, selected, purchase FROM eligible ORDER BY idx"):
            values: dict[str, list[Any]] = {field: [] for field in schema.names}
            purchase_asin: list[str] = []
            purchase_values: list[float | None] = []
            for asin, title, normalized, variant, category_id, label, family_id, split_name, selected, purchase in rows:
                row = (asin, title, normalized, variant or "", category_id, label, family_id, split_name, bool(selected))
                for field, value in zip(schema.names, row):
                    values[field].append(value)
                if selected:
                    purchase_asin.append(asin)
                    purchase_values.append(purchase)
            table = pa.Table.from_pydict(values, schema=schema)
            if "full_manifest" not in writers:
                writers["full_manifest"] = pq.ParquetWriter(temp_outputs["full_manifest"], schema, compression="zstd")
                writers["subset"] = pq.ParquetWriter(temp_outputs["subset"], schema, compression="zstd")
                purchase_schema = pa.schema([("asin", pa.string()), ("bought_in_last_month", pa.float64())])
                writers["purchase"] = pq.ParquetWriter(temp_outputs["purchase"], purchase_schema, compression="zstd")
            writers["full_manifest"].write_table(table)
            selected_table = table.filter(pa.array(values["selected"], type=pa.bool_()))
            writers["subset"].write_table(selected_table)
            if purchase_asin:
                purchase_table = pa.Table.from_pydict({"asin": purchase_asin, "bought_in_last_month": purchase_values}, schema=purchase_schema)
                writers["purchase"].write_table(purchase_table)
        for writer in writers.values():
            writer.close()
        if not writers:
            raise RuntimeError("Manifest writer produced no tables.")
        for key, path in parquet_outputs.items():
            os.replace(temp_outputs[key], path)

        split_summaries: dict[str, dict[str, Any]] = {}
        for name, counts in split_counts.items():
            total = counts["rows"]
            split_summaries[name] = {
                "rows": total,
                "families": counts["families"],
                "positive_rows": counts["positives"],
                "negative_rows": total - counts["positives"],
                "positive_prevalence": counts["positives"] / total if total else None,
                "category_rows": dict(sorted(category_counts[name].items())),
                "sampled_category_rows": dict(sorted(sampled_category_counts[name].items())),
            }
        if hash_file(archive) != source_hash:
            raise RuntimeError("Dataset source changed during preparation; output should not be used.")
        identity = _preparation_identity(config, source_hash)
        identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
        audit = {
            "source_archive": str(archive),
            "source_path": str(archive),
            "source_format": "zip_csv" if zipfile.is_zipfile(archive) else "csv",
            "source_member": member if zipfile.is_zipfile(archive) else archive.name,
            "source_archive_sha256": source_hash,
            "preparation_identity": identity,
            "preparation_identity_sha256": identity_digest,
            "counts": dict(sorted(audit_counts.items())),
            "bestseller_badge_cleanup_sensitivity": {
                "changed_raw_rows": audit_counts["bestseller_badge_removed_rows"],
                "status": "identical_input_titles" if audit_counts["bestseller_badge_removed_rows"] == 0 else "requires_validation_only_sensitivity_diagnostic",
                "test_split_must_not_be_used_for_cleanup_choice": True,
            },
            "eligible_rows": n_products,
            "positive_rows": audit_counts["eligible_positive_products"],
            "negative_rows": audit_counts["eligible_negative_products"],
            "positive_prevalence": audit_counts["eligible_positive_products"] / n_products,
            "family_count": family_count,
            "split_fractions": {"train": split_fractions[0], "validation": split_fractions[1], "test": 1 - sum(split_fractions)},
            "split_summary": split_summaries,
            "sample_fraction": sample_fraction,
            "sampled_rows": selected_rows,
            "sampled_positive_rows": selected_positive,
            "sampled_negative_rows": selected_rows - selected_positive,
            "sampled_positive_prevalence": selected_positive / selected_rows if selected_rows else None,
            "sampled_families": selected_family_count,
            "grouping": {
                "exact_title_groups": exact_groups,
                "exact_union_edges": exact_edges,
                "near_duplicate_comparisons": near_comparisons,
                "near_duplicate_union_edges": near_matches,
                "near_duplicate_blocks_capped": capped_count,
                "capped_blocks_path": str(capped_path),
                "variant_min_tokens": int(group_cfg["variant_min_tokens"]),
                "rare_token_max_frequency": max_frequency,
                "near_duplicate_block_cap": block_cap,
                "near_duplicate_sequence_ratio": float(group_cfg["near_duplicate_sequence_ratio"]),
                "near_duplicate_token_jaccard": float(group_cfg["near_duplicate_token_jaccard"]),
            },
            "category_map": {
                "category_name_to_id": category_name_to_id,
                "category_id_to_name": category_id_to_name,
            },
            "purchase_audit": {
                "reported_rows": audit_counts["purchase_reported_rows"],
                "missing_rows": audit_counts["purchase_missing_rows"],
                "valid_rows": audit_counts["purchase_valid_rows"],
                "zero_rows_ambiguous": audit_counts["purchase_zero_rows"],
                "nonzero_observed_rows": audit_counts["purchase_nonzero_rows"],
                "invalid_rows": audit_counts["purchase_invalid_rows"],
                "used_for_fitting_or_selection": False,
                "duplicate_asin_aggregation": "maximum valid reported count; descriptive business analysis only",
            },
            "files": {key: str(path) for key, path in parquet_outputs.items()},
        }
        atomic_write_json(output_root / "prepare_audit.json", audit)
        atomic_write_json(output_root / "group_rules.json", {
            "seed": seed,
            "family_hash": "sha256(seed + lexicographically smallest ASIN in the transitive family), first 16 hex characters",
            "split_hash": "sha256(seed + family_id), 70/15/15 default; no class or category balancing",
            "sample_hash": "sha256(seed + family_id), selected independently of label and category",
            "asin_pattern": ASIN_RE.pattern,
            "bestseller_badge_regex": BESTSELLER_BADGE_RE.pattern,
            "normalized_title": "NFKC, lowercase token sequence; HTML and explicit bestseller badge text removed",
            "variant_title": "remove common colors, sizes, dimensions, quantities; require at least configured substantive tokens",
            "near_duplicate": "same 3 tokens among at most 4 rare tokens (global product frequency cap); SequenceMatcher and token Jaccard thresholds; oversized blocks skipped and listed",
            "near_duplicate_block_cap": block_cap,
        })
        return audit
    finally:
        connection.close()
        tmp_dir.cleanup()


def prepare_supplier_rows(frame: Any, category_map: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate label-free supplier input and apply the shared title/category rules."""
    required = {"product_id", "title"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Supplier input is missing columns: {sorted(missing)}")
    name_to_id = category_map.get("category_name_to_id", {})
    result: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in frame.to_dict(orient="records"):
        product_id = _text_or_empty(row.get("product_id"))
        title = clean_title(row.get("title"))
        normalized = normalize_title(title)
        if not product_id:
            raise ValueError("Supplier input has a blank product_id.")
        if product_id in seen_ids:
            raise ValueError(f"Supplier input repeats product_id {product_id!r}.")
        if not normalized:
            raise ValueError(f"Supplier product {product_id!r} has an empty title after cleaning.")
        seen_ids.add(product_id)
        raw_category = normalize_category(row.get("categoryName"))
        supplied_category_id = _text_or_empty(row.get("category_id"))
        if raw_category:
            category_id = name_to_id.get(raw_category, supplied_category_id or "cat-unknown")
        else:
            category_id = supplied_category_id or "cat-unknown"
        result.append({
            "product_id": product_id,
            "title": title,
            "normalized_title": normalized,
            "category_id": category_id,
            "price": row.get("price"),
        })
    return result

