"""POTENCI prediction cache.

Content-addressed JSON cache for POTENCI random-coil predictions, keyed by
sequence + experimental conditions (temperature, pH, ionic strength) + whether
the pH correction was applied + the version of the POTENCI code and
coefficient tables. Extracted from ``trizod.trizod`` so the cache can be used
without importing the CLI module; ``trizod.trizod`` re-exports these names for
backward compatibility.
"""

import hashlib
import json
import logging

from trizod.io.atomic import atomic_write
from trizod.potenci.potenci import uses_ph_corr
from trizod.provenance import potenci_cache_version


def _potenci_cache_key(seq, temperature, pH, ion, use_ph_corr=None):
    """Content-based cache key for POTENCI predictions.

    ``use_ph_corr`` is the flag given to ``get_pred_shifts``; None stands for
    the scorer's rule, :func:`trizod.potenci.potenci.uses_ph_corr`. The POTENCI
    version is part of the key too: a prediction made by other POTENCI code or
    from other coefficient tables is a miss, not a stale hit.
    """
    if use_ph_corr is None:
        use_ph_corr = uses_ph_corr(pH)
    raw = (
        f"{seq}|{temperature}|{pH}|{ion}|ph_corr={int(bool(use_ph_corr))}"
        f"|{potenci_cache_version()}"
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _cache_path(cache_dir, seq, temperature, pH, ion, use_ph_corr):
    key = _potenci_cache_key(seq, temperature, pH, ion, use_ph_corr)
    return cache_dir / "potenci" / f"{key}.json"


def load_potenci_cache(cache_dir, seq, temperature, pH, ion, use_ph_corr=None):
    """Load cached POTENCI predictions if available."""
    if not cache_dir:
        return None
    cache_path = _cache_path(cache_dir, seq, temperature, pH, ion, use_ph_corr)
    if cache_path.exists():
        try:
            with cache_path.open() as f:
                raw = json.load(f)
            # JSON keys are strings — convert back to (int, str) tuples
            return {(int(k.split(",")[0]), k.split(",")[1]): v for k, v in raw.items()}
        except Exception:
            logging.getLogger("trizod").debug(
                f"POTENCI cache file {cache_path} corrupt, ignoring"
            )
    return None


def save_potenci_cache(
    cache_dir, seq, temperature, pH, ion, predshiftdct, use_ph_corr=None
):
    """Save POTENCI predictions to cache."""
    if not cache_dir:
        return
    cache_path = _cache_path(cache_dir, seq, temperature, pH, ion, use_ph_corr)
    # Convert (int, str) tuple keys to strings for JSON
    raw = {f"{k[0]},{k[1]}": v for k, v in predshiftdct.items()}
    with atomic_write(cache_path, "w") as f:
        json.dump(raw, f)
