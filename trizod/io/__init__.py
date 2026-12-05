"""I/O helpers for TriZOD.

- :mod:`trizod.io.str_writer`: re-referenced backbone shifts as NMR-STAR text
  (:func:`write_rereferenced_str`, re-exported here).
- :mod:`trizod.io.fasta`: FASTA read and write.
- :mod:`trizod.io.atomic`: atomic file writes.
"""

from trizod.io.str_writer import write_rereferenced_str

__all__ = ["write_rereferenced_str"]
