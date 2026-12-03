"""Shared sequences and helpers of the UniProt tests (``test_uniprot_*.py``,
``test_parquet_uniprot.py``, ``test_xrefs.py``, ``test_xray_labels.py``)."""

from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xrefs as xr

#: alpha-synuclein, P37840
ASYN = (
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAV"
    "AQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
)
#: calmodulin, P0DP23 (unrelated to alpha-synuclein)
CAM = (
    "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADGNGTIDFPEFLTMMARK"
    "MKDTDSEEEIREAFRVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAK"
)
#: ubiquitin, one copy of P0CG48's four
UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
#: hen lysozyme, in neither fixture database
LYSO = (
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNL"
    "CNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)


def mutate(seq: str, pos: int, aa: str) -> str:
    """``seq`` with the residue at 1-based ``pos`` replaced by ``aa``."""
    assert seq[pos - 1] != aa
    return seq[: pos - 1] + aa + seq[pos:]


def seqs_of(*entries: us.Entry) -> us.UniProtSequences:
    """A UniProt file held in memory."""
    return us.UniProtSequences({e.accession: e for e in entries}, {})


def asyn_cam_seqs() -> us.UniProtSequences:
    """Alpha-synuclein (P37840), calmodulin (P0DP23) and P99OLD, merged into
    P37840."""
    return seqs_of(
        us.Entry("P37840", "reviewed", (), 9606, 1, ASYN),
        us.Entry("P0DP23", "reviewed", (), 9606, 1, CAM),
        us.Entry("P99OLD", "merged", ("P37840",), None, None, ""),
    )


def uniprot_link(
    acc: str,
    source: str = "author",
    origin: str = xr.ENTITY_ORIGIN,
    identity: float | None = None,
    coverage: float | None = None,
) -> xr.Xref:
    """A UniProt cross-reference of a chain (default: the entity's own,
    author-supplied)."""
    return xr.Xref(xr.UNIPROT, acc, source, identity, coverage, origin, "UNP", acc)
