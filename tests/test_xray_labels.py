"""The X-ray labels of the threshold calibration
(``scripts/validation/threshold_calibration/xray/01_map_and_label.py``).

A chain's UniProt accessions are the release's: the evidence tiers walked with
the sequence check, so a chain whose first tier names a binding partner's
accession (BMRB 6023: calmodulin carrying calcineurin's) is mapped through the
next tier instead of losing its labels (review 2026-12).
"""

import importlib.util

import pandas as pd

from trizod import paths
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xrefs as xr

from ._uniprot_fixtures import ASYN, CAM, seqs_of

_spec = importlib.util.spec_from_file_location(
    "xray_map_and_label",
    paths.ROOT
    / "scripts"
    / "validation"
    / "threshold_calibration"
    / "xray"
    / "01_map_and_label.py",
)
ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ml)


def _uni(acc, origin):
    return xr.Xref(xr.UNIPROT, acc, "author", None, None, origin, "UNP", acc)


def test_a_partner_accession_falls_through_to_the_next_tier():
    uni = seqs_of(
        us.Entry("P37840", "reviewed", (), 9606, 1, ASYN),
        us.Entry("P0DP23", "reviewed", (), 9606, 1, CAM),
    )
    xrefs = {
        # the entity names the partner (alpha-synuclein); the entry names calmodulin
        "6023": xr.EntryXrefs(
            entity={"1": [_uni("P37840", xr.ENTITY_ORIGIN)]},
            entry=[_uni("P0DP23", "Assembly_db_link")],
            polypeptide_entities={"1"},
        ),
    }
    f = pd.DataFrame(
        {"entry_id": ["6023", "9"], "entity_id": ["1", "1"], "sequence": [CAM, ASYN]}
    )
    accs, srcs, candidates = ml.chain_accessions(f, xrefs, None, uni)
    assert accs == [["P0DP23"], []]
    assert srcs == ["author", None]
    assert candidates == {"P37840", "P0DP23"}
