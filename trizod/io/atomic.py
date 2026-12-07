"""Atomic file writes.

Write to a unique temp sibling and ``os.replace`` it into place on clean exit,
so an interrupted or concurrent write can never leave a half-written file that a
later run would read as valid (issue #20). On error the temp file is removed
rather than left behind.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


@contextmanager
def atomic_write(path: Path, mode: str = "wb") -> Iterator[IO]:
    """Yield a handle to a temp file that is atomically renamed to ``path``.

    Usage mirrors ``path.open(mode)``; both text and binary consumers work
    (``json.dump(obj, fh)`` and ``np.savez(fh, ...)`` alike):

        with atomic_write(path, "w") as fh:
            json.dump(obj, fh)

    The temp file is named after the process ID, so writers in different
    processes never share one.
    """
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open(mode) as fh:
            yield fh
        tmp_path.replace(path)  # os.replace: atomic on one file system
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
