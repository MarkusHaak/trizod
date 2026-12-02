"""Shared sequences and helpers of the UniProt tests (``test_uniprot_*.py``)."""

from trizod.bmrb import uniprot_source as us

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
