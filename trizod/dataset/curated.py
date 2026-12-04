"""Reader of the hand-curated, committed TSVs of ``trizod/dataset/data``."""

from __future__ import annotations

from pathlib import Path


def load_curated(path: Path, cls, columns, key, noun: str, field: str, allowed) -> dict:
    """Read a curated TSV (``#`` lines are comments) as ``{key(row): row}``,
    each row an instance of the dataclass ``cls`` whose fields are ``columns``.

    Raises ``ValueError`` on a malformed header, a ``field`` outside
    ``allowed`` or a duplicated key (a ``noun``), rather than silently applying
    the wrong list.
    """
    out: dict = {}
    header = None
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if header is None:
            header = tuple(fields)
            if header != columns:
                raise ValueError(f"{path}:{lineno}: header {header} != {columns}")
            continue
        if len(fields) != len(columns):
            raise ValueError(
                f"{path}:{lineno}: expected {len(columns)} tab-separated "
                f"fields, got {len(fields)}"
            )
        row = cls(*(f.strip() for f in fields))
        value = getattr(row, field)
        if value not in allowed:
            raise ValueError(f"{path}:{lineno}: {field} {value!r} not in {allowed}")
        if key(row) in out:
            raise ValueError(f"{path}:{lineno}: duplicate {noun} {key(row)}")
        out[key(row)] = row
    if header is None:
        raise ValueError(f"{path}: no header row")
    return out
