"""Which chain represents a sequence (``trizod dataset build``) and a cluster
(``trizod dataset representatives``): the shipped training chains."""

from __future__ import annotations

import pandas as pd
import pytest

from tests._stubs import TIERS, run_build, scored_record
from trizod.dataset import representatives
from trizod.dataset.build import compute_quality
from trizod.io.fasta import read_fasta
from trizod.offsets import off_sigma_col

SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

# --------------------------------------------------------------------------- #
# the quality ranking of identical sequences
# --------------------------------------------------------------------------- #


def test_compute_quality_puts_tier_then_shifts_then_offset():
    df = pd.DataFrame(
        {
            "tier_rank": [4, 1],
            "n_bb_pos": [30, 100],
            "n_bb_types": [5, 7],
            "max_potenci_off": [0.25, 1.5],
        }
    )
    assert list(compute_quality(df)["quality_score"]) == [4_000_149.75, 1_000_698.5]


def _record(entry: str, n_bb_pos: int = 30, offset: float = 0.1) -> dict:
    rec = scored_record(f"{entry}_1_1_1", SEQ, n_bb_pos)
    rec[off_sigma_col("CA")] = offset
    return rec


@pytest.mark.parametrize(
    ("strict", "unfiltered", "best"),
    [
        # a stricter tier beats more shifts
        ([_record("2", n_bb_pos=20)], [_record("1", n_bb_pos=33)], "2"),
        # more shifts
        ([_record("1", n_bb_pos=20), _record("2")], [], "2"),
        # the smaller offset, by size
        ([_record("1", offset=-1.5), _record("2", offset=0.5)], [], "2"),
        # nothing between them: the ID decides, not the file order
        ([_record("2"), _record("1")], [], "1"),
    ],
)
def test_the_best_record_represents_the_sequence(tmp_path, strict, unfiltered, best):
    by_tier = {t: list(strict) for t in TIERS}
    by_tier["unfiltered"] += unfiltered
    final = run_build(tmp_path, by_tier)
    for tier in TIERS:
        assert read_fasta(final / tier / f"{tier}.fasta") == {f"{best}_1_1_1": SEQ}


# --------------------------------------------------------------------------- #
# the cluster representatives
# --------------------------------------------------------------------------- #

#: (global_repr_ID, ID, is_seq_repr_tier, quality, seq)
RANKED = [
    ("1_1_1_1", "1_1_1_1", True, 10.0, "AAAA"),
    ("1_1_1_1", "11_1_1_1", False, 99.0, "AAAA"),  # not its sequence's record
    ("2_1_1_1", "22_1_1_1", True, 30.0, "CCCC"),  # named after its global repr
    ("3_1_1_1", "3_1_1_1", True, 20.0, "DDDD"),
    ("9_1_1_1", "9_1_1_1", True, 50.0, "EEEE"),
    ("5_1_1_1", "5_1_1_1", True, 50.0, "FFFF"),
    ("7_1_1_1", "7_1_1_1", True, 1.0, "GGGG"),
]
#: mmseqs representative -> members
CLUSTERS = {
    "1_1_1_1": ["1_1_1_1", "3_1_1_1", "2_1_1_1"],
    "9_1_1_1": ["9_1_1_1", "5_1_1_1"],  # equal quality
    "7_1_1_1": ["7_1_1_1"],
}
BEST = {"1_1_1_1": "2_1_1_1", "9_1_1_1": "5_1_1_1", "7_1_1_1": "7_1_1_1"}


def _work_dir(work, clusters):
    (work / "mmseqs").mkdir(parents=True)
    ranked = pd.DataFrame(
        RANKED,
        columns=["global_repr_ID", "ID", "is_seq_repr_tier", "quality_score", "seq"],
    ).assign(n_bb_pos=4, n_bb_types=5, max_potenci_off=0.1, max_total_off_ppm=0.05)
    for tier in TIERS:
        tier_dir = work / "final_dataset" / tier
        tier_dir.mkdir(parents=True)
        ranked.assign(tier=tier).to_csv(
            tier_dir / f"{tier}_all_ranked.tsv", sep="\t", index=False
        )
        (work / "mmseqs" / f"train_{tier}_clu.tsv").write_text(
            "".join(f"{r}\t{m}\n" for r, members in clusters.items() for m in members)
        )
    return work / "mmseqs"


def test_every_cluster_is_represented_by_its_best_member(tmp_path):
    mmseqs = _work_dir(tmp_path, CLUSTERS)
    representatives.main(["--work-dir", str(tmp_path)])

    seqs = {gid: seq for gid, _, is_repr, _, seq in RANKED if is_repr}
    for tier in TIERS:
        fasta = read_fasta(mmseqs / f"train_{tier}_best.fasta")
        assert fasta == {best: seqs[best] for best in BEST.values()}

        clu = pd.read_csv(mmseqs / f"train_{tier}_clu_best.tsv", sep="\t")
        got = clu.groupby("cluster_repr")["member"].agg(set).to_dict()
        assert got == {r: set(members) for r, members in CLUSTERS.items()}
        assert dict(zip(clu["cluster_repr"], clu["best_repr"])) == BEST
        assert clu["best_repr"].eq(clu["cluster_repr"].map(BEST)).all()

        changed = pd.read_csv(
            mmseqs / f"cluster_repr_overrides_{tier}.tsv", sep="\t"
        ).set_index("mmseqs_repr")
        assert changed["score_best_repr"].to_dict() == {
            r: best for r, best in BEST.items() if r != best
        }
        assert changed["quality_diff_vs_mmseqs"].to_dict() == {
            "1_1_1_1": 20.0,
            "9_1_1_1": 0.0,
        }


def test_a_tie_does_not_depend_on_the_order_of_the_cluster_file(tmp_path):
    reordered = {r: members[::-1] for r, members in CLUSTERS.items()}
    mmseqs = _work_dir(tmp_path, reordered)
    representatives.main(["--work-dir", str(tmp_path)])
    fasta = read_fasta(mmseqs / "train_strict_best.fasta")
    assert set(fasta) == set(BEST.values())


def test_a_member_outside_the_ranked_table_is_an_error(tmp_path):
    _work_dir(tmp_path, {**CLUSTERS, "8_1_1_1": ["8_1_1_1"]})
    with pytest.raises(SystemExit, match="8_1_1_1"):
        representatives.main(["--work-dir", str(tmp_path)])
