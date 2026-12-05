"""Test-set leakage criterion: coverage of the TEST chain, not of both chains.

A training chain leaks when an alignment to a held-out test chain reaches
>= 30 % identity over >= 80 % of the *test* chain. The original stage-2 search
used ``--cov-mode 0`` (>= 80 % of BOTH chains), so a longer training construct
that contains a test protein survived, and so did a pair whose length ratio is
below 0.8 (27177_1_1_1, 124 aa, vs test 27176_1_1_1, 99 aa, 79.8 % identity).

The fixtures below rebuild both cases from seeded random sequences:

* containment   - a 120-aa test chain embedded in a 420-aa training construct
* length ratio  - a 99-aa test chain vs a 124-aa training chain at 79.8 %
                  identity (99/124 = 0.798 < 0.8)
* deletion      - the mirror case: a 99-aa training chain that is a 124-aa test
                  chain minus a 25-residue internal loop. The alignment spans the
                  whole test chain (mmseqs coverage counts the gap) at 79.8 %
                  identity, but the training chain is shorter than 80 % of the
                  test chain, so any mmseqs coverage threshold above 0 skips the
                  pair before alignment.
* fragment      - a training chain that is exactly the first half of a test
                  chain: the test chain CONTAINS a shorter training chain. Not a
                  leak under the "test" rule (50 % of the test chain), a leak
                  under the "either" rule (100 % of the training chain), and an
                  exact-substring containment the release gate always rejects
* mutated fragment - the second half of the same test chain with a
                  substitution every 8th residue: a leak only under "either",
                  and no shared 20-mer, so the substring check passes it
* unrelated     - a random training chain (no leak)

Leakage rules (decision D2, ``trizod.dataset.mmseqs.LEAKAGE_RULES``):
"test" = >= 80 % of the test chain; "either" (default) = >= 80 % of the test
chain or of the training chain, i.e. of the shorter one. Whatever the rule, the
release gate also fails on exact-substring containment of >= 20 aa in either
direction, and it checks the rule the redundancy step recorded.

mmseqs-dependent tests skip cleanly when the binary is not on PATH.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._mmseqs_helpers import (
    AA,
    fake_run,
    leakage_row,
    rand_seq,
    requires_mmseqs,
    substitute,
    write_chezod117,
)
from trizod.dataset import mmseqs as mm
from trizod.dataset import package_release, redundancy
from trizod.dataset import release_info as ri
from trizod.dataset import testset_crosswalk as cw
from trizod.dataset.paths import resolve_paths
from trizod.io.fasta import read_fasta, write_fasta

CONTAIN_TEST = "100_1_1_1"
CONTAIN_TRAIN = "900_1_1_1"
RATIO_TEST = "101_1_1_1"
RATIO_TRAIN = "901_1_1_1"
FRAG_TEST = "102_1_1_1"
FRAG_TRAIN = "902_1_1_1"
UNRELATED_TRAIN = "903_1_1_1"
DELETION_TEST = "103_1_1_1"
DELETION_TRAIN = "904_1_1_1"
MUTFRAG_TRAIN = "906_1_1_1"


def _shares_kmer(a: str, b: str, k: int) -> bool:
    return any(a[i : i + k] in b for i in range(len(a) - k + 1))


def _fixture_seqs() -> tuple[dict[str, str], dict[str, str]]:
    rng = random.Random(20261030)
    contain_test = rand_seq(rng, 120)
    ratio_test = rand_seq(rng, 99)
    frag_test = rand_seq(rng, 100)
    test = {
        CONTAIN_TEST: contain_test,
        RATIO_TEST: ratio_test,
        FRAG_TEST: frag_test,
    }
    # 20 of 99 positions mutated, spread over the chain so the local alignment
    # spans the whole test chain: 79/99 = 79.8 % identity.
    ratio_train = substitute(ratio_test, list(range(2, 99, 5))[:20]) + rand_seq(rng, 25)
    train = {
        CONTAIN_TRAIN: rand_seq(rng, 150) + contain_test + rand_seq(rng, 150),
        RATIO_TRAIN: ratio_train,
        FRAG_TRAIN: frag_test[:50],
        UNRELATED_TRAIN: rand_seq(rng, 200),
    }
    # drawn last so the sequences above stay as they were
    deletion_test = rand_seq(rng, 124)
    test[DELETION_TEST] = deletion_test
    train[DELETION_TRAIN] = deletion_test[:50] + deletion_test[75:]
    # no further random draws: derived from frag_test so the above stay fixed
    train[MUTFRAG_TRAIN] = substitute(frag_test[50:], list(range(3, 50, 8)))
    assert not _shares_kmer(train[MUTFRAG_TRAIN], frag_test, 20)
    assert train[FRAG_TRAIN] in frag_test
    assert len(train[RATIO_TRAIN]) == 124 and len(test[RATIO_TEST]) == 99
    assert len(train[DELETION_TRAIN]) == 99 and len(test[DELETION_TEST]) == 124
    assert contain_test in train[CONTAIN_TRAIN]
    return train, test


@pytest.fixture
def fastas(tmp_path: Path) -> tuple[Path, Path]:
    train, test = _fixture_seqs()
    train_fa = tmp_path / "train.fasta"
    test_fa = tmp_path / "test.fasta"
    write_fasta(train, train_fa)
    write_fasta(test, test_fa)
    return train_fa, test_fa


def _make_bundle(root: Path, train: dict[str, str], test: dict[str, str]) -> Path:
    """Minimal staged-bundle layout as assert_no_leakage reads it."""
    bundle = root / "bundle"
    chezod = dict(list(test.items())[:1])
    trizod = dict(list(test.items())[1:])
    (bundle / "test").mkdir(parents=True)
    write_fasta(chezod, bundle / "test" / "CheZOD117_test_set.fasta")
    write_fasta(trizod, bundle / "test" / "TriZOD_test_set.fasta")
    for tier in ("strict", "tolerant"):
        (bundle / "train" / tier).mkdir(parents=True)
        write_fasta(train, bundle / "train" / tier / f"train_{tier}_best.fasta")
        write_fasta(train, bundle / "train" / tier / f"train_{tier}.fasta")
    return bundle


# ---------------------------------------------------------------- command


def test_leakage_search_cmd_requires_test_chain_coverage(tmp_path):
    cmd = mm.leakage_search_cmd(
        tmp_path / "train.fa", tmp_path / "test.fa", tmp_path / "hits.tsv", tmp_path
    )
    assert cmd[:2] == ["mmseqs", "easy-search"]
    # orientation: query = training chains, target = test chains ...
    assert cmd[2] == str(tmp_path / "train.fa")
    assert cmd[3] == str(tmp_path / "test.fa")
    # ... so --cov-mode 1 (coverage of the target) is coverage of the TEST chain
    assert cmd.count("--cov-mode") == 1
    assert cmd[cmd.index("--cov-mode") + 1] == "1"
    # no coverage threshold inside mmseqs: any -c > 0 also skips a pair by
    # length ratio before alignment; the 80 % is applied to the parsed span
    assert cmd[cmd.index("-c") + 1] == "0"
    # no identity threshold inside mmseqs either (validation 2026-11-17c,
    # E20/E22): the 30 % is applied to every parsed alignment by is_leak
    assert cmd[cmd.index("--min-seq-id") + 1] == "0"
    # the rest of the shared option block is unchanged
    for flag, val in [
        ("--alignment-mode", "3"),
        ("-s", "7.5"),
        ("--comp-bias-corr", "0"),
        ("--mask", "0"),
    ]:
        assert cmd[cmd.index(flag) + 1] == val
    fmt = cmd[cmd.index("--format-output") + 1].split(",")
    assert {"tstart", "tend", "tlen"} <= set(fmt)


def _row(train_id, test_id, tstart, tend, tlen, pident=50.0) -> str:
    return leakage_row(
        query=train_id,
        target=test_id,
        pident=pident,
        evalue=1e-10,
        bits=100,
        qstart=1,
        qend=tend - tstart + 1,
        qlen=tend - tstart + 1,
        tstart=tstart,
        tend=tend,
        tlen=tlen,
    )


def test_test_coverage_is_the_exact_aligned_span(tmp_path):
    """Test coverage is (tend - tstart + 1) / tlen, compared unrounded: mmseqs
    prints tcov with 3 decimals, so 2000/2501 = 0.79968 would read 0.800."""
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        _row("t_edge", "T1", 1, 2000, 2501)  # 0.79968: not a leak
        + _row("t_exact", "T2", 3, 10, 10)  # 8/10 = 0.8: a leak
        + _row("t_half", "T3", 1, 50, 100)  # 0.5: not a leak
    )
    hits = {h.train_id: h for h in mm.parse_leakage_hits(tsv)}
    assert hits["t_edge"].test_cov == pytest.approx(2000 / 2501)
    assert hits["t_exact"].test_cov == pytest.approx(0.8)
    leaks = {h.train_id for h in hits.values() if mm.is_leak(h, rule="test")}
    assert leaks == {"t_exact"}


def test_common_block_still_bidirectional():
    """Stage 1 and the 50/80 clustering keep --cov-mode 0 (unchanged)."""
    assert mm.COMMON[mm.COMMON.index("--cov-mode") + 1] == "0"


# ------------------------------------------------- old criterion (control)


@requires_mmseqs
def test_bidirectional_coverage_misses_containment_and_length_ratio(fastas, tmp_path):
    """Control: the pre-fix stage-2 flags (--cov-mode 0) miss both leak types,
    so the fixtures really reproduce the bug the fix targets."""
    train_fa, test_fa = fastas
    hits = tmp_path / "old_hits.tsv"
    subprocess.run(
        [
            "mmseqs",
            "easy-search",
            str(train_fa),
            str(test_fa),
            str(hits),
            str(tmp_path / "old_tmp"),
            "--min-seq-id",
            "0.3",
            "-c",
            "0.8",
            *mm.COMMON,
            "--format-output",
            "query,target",
        ],
        check=True,
        capture_output=True,
    )
    found = {ln.split("\t", 1)[0] for ln in hits.read_text().splitlines() if ln}
    assert CONTAIN_TRAIN not in found
    assert RATIO_TRAIN not in found


@requires_mmseqs
def test_target_coverage_threshold_skips_shorter_training_chain(fastas, tmp_path):
    """Control: with --cov-mode 1 -c 0.8, mmseqs skips a training chain shorter
    than 80 % of the test chain before alignment, although its alignment spans
    the whole test chain. This is why the leakage search runs with -c 0."""
    train_fa, test_fa = fastas
    hits = tmp_path / "c08_hits.tsv"
    subprocess.run(
        [
            "mmseqs",
            "easy-search",
            str(train_fa),
            str(test_fa),
            str(hits),
            str(tmp_path / "c08_tmp"),
            "--min-seq-id",
            "0.3",
            "-c",
            "0.8",
            *mm.with_cov_mode(mm.COMMON, 1),
            "--format-output",
            "query,target",
        ],
        check=True,
        capture_output=True,
    )
    found = {ln.split("\t", 1)[0] for ln in hits.read_text().splitlines() if ln}
    assert {CONTAIN_TRAIN, RATIO_TRAIN} <= found
    assert DELETION_TRAIN not in found


# --------------------------------------------------------------- stage 2


@requires_mmseqs
def test_leak_search_reports_test_chain_coverage(fastas, tmp_path):
    train_fa, test_fa = fastas
    raw = tmp_path / "hits.tsv"
    hits = mm.find_leaks(
        train_fa, test_fa, raw, tmp_path / "tmp", tmp_path / "log", rule="test"
    )
    pairs = {(h.train_id, h.test_id): h for h in hits}
    assert set(pairs) == {
        (CONTAIN_TRAIN, CONTAIN_TEST),
        (RATIO_TRAIN, RATIO_TEST),
        (DELETION_TRAIN, DELETION_TEST),
    }
    # mmseqs reports the half-length fragment too (no coverage threshold
    # inside mmseqs); the test-coverage filter is what drops it
    raw_ids = {ln.split("\t", 1)[0] for ln in raw.read_text().splitlines() if ln}
    assert FRAG_TRAIN in raw_ids
    contain = pairs[(CONTAIN_TRAIN, CONTAIN_TEST)]
    assert contain.test_cov >= 0.99 and contain.train_cov < 0.5
    assert contain.pident == pytest.approx(100.0)
    ratio = pairs[(RATIO_TRAIN, RATIO_TEST)]
    assert ratio.test_cov >= 0.8
    assert 30.0 <= ratio.pident < 80.0
    assert (ratio.train_len, ratio.test_len) == (124, 99)
    deletion = pairs[(DELETION_TRAIN, DELETION_TEST)]
    assert deletion.test_cov == pytest.approx(1.0)
    assert deletion.pident == pytest.approx(79.8, abs=0.1)
    assert (deletion.train_len, deletion.test_len) == (99, 124)


@requires_mmseqs
def test_stage2_drops_containment_and_length_ratio_leaks(fastas, tmp_path):
    train_fa, test_fa = fastas
    removed = redundancy.stage2_search_removal(
        train_fa,
        test_fa,
        tmp_path / "hits.tsv",
        tmp_path / "tmp",
        tmp_path / "log",
        rule="test",
    )
    assert removed == {CONTAIN_TRAIN, RATIO_TRAIN, DELETION_TRAIN}
    # the "test" criterion is coverage of the TEST chain: a training fragment
    # that covers half of a test chain is not a leak, nor is an unrelated chain
    assert FRAG_TRAIN not in removed
    assert MUTFRAG_TRAIN not in removed
    assert UNRELATED_TRAIN not in removed


# ------------------------------------------------------- packaging gate


@requires_mmseqs
def test_gate_fails_on_containment_and_reports_pairs(tmp_path):
    train, test = _fixture_seqs()
    bundle = _make_bundle(tmp_path, train, test)
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="test")
    msg = str(exc.value)
    assert "LEAKAGE GATE FAILED" in msg
    for tid in (
        CONTAIN_TRAIN,
        CONTAIN_TEST,
        RATIO_TRAIN,
        RATIO_TEST,
        DELETION_TRAIN,
        DELETION_TEST,
    ):
        assert tid in msg
    # the exact half-length fragment is reported by the substring check, not
    # by the (default, test-coverage) rule; the mutated one by neither
    assert FRAG_TRAIN in msg
    assert MUTFRAG_TRAIN not in msg and UNRELATED_TRAIN not in msg


@requires_mmseqs
def test_gate_fails_on_length_ratio_pair_alone(tmp_path):
    train, test = _fixture_seqs()
    train = {k: train[k] for k in (RATIO_TRAIN, MUTFRAG_TRAIN, UNRELATED_TRAIN)}
    bundle = _make_bundle(tmp_path, train, test)
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="test")
    assert RATIO_TRAIN in str(exc.value) and RATIO_TEST in str(exc.value)


@requires_mmseqs
def test_gate_fails_on_shorter_training_chain_spanning_test_chain(tmp_path):
    train, test = _fixture_seqs()
    train = {k: train[k] for k in (DELETION_TRAIN, MUTFRAG_TRAIN, UNRELATED_TRAIN)}
    bundle = _make_bundle(tmp_path, train, test)
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="test")
    msg = str(exc.value)
    assert DELETION_TRAIN in msg and DELETION_TEST in msg
    assert MUTFRAG_TRAIN not in msg


@requires_mmseqs
def test_gate_passes_clean_bundle_and_leaves_it_untouched(tmp_path, capsys):
    train, test = _fixture_seqs()
    clean = {k: train[k] for k in (MUTFRAG_TRAIN, UNRELATED_TRAIN)}
    bundle = _make_bundle(tmp_path, clean, test)
    before = sorted(p.relative_to(bundle) for p in bundle.rglob("*"))
    package_release.assert_no_leakage(bundle, rule="test")
    after = sorted(p.relative_to(bundle) for p in bundle.rglob("*"))
    assert before == after  # no mmseqs scratch left inside the bundle
    out = capsys.readouterr().out
    assert "leakage gate: OK" in out
    assert "80 %" in out  # the coverage criterion is stated in the report
    assert "rule 'test'" in out  # ... with the rule it was checked under
    assert "exact-substring" in out and "20 aa" in out


def test_gate_still_fails_on_exact_sequence_match(tmp_path):
    _, test = _fixture_seqs()
    leaked = {"905_1_1_1": test[FRAG_TEST]}
    bundle = _make_bundle(tmp_path, leaked, test)
    with pytest.raises(SystemExit, match="exact-sequence"):
        package_release.assert_no_leakage(bundle, rule="test")


# ===================================================== leakage rule (D2)


def _hit(test_cov: float, train_cov: float) -> mm.LeakageHit:
    return mm.LeakageHit(
        train_id="tr",
        test_id="te",
        pident=50.0,
        evalue=1e-10,
        bits=100.0,
        train_cov=train_cov,
        test_cov=test_cov,
        train_len=100,
        test_len=100,
    )


def test_leakage_rules_and_default():
    """Two rules; decision D2 makes "either" the default, because the "test" rule
    leaves training chains that sit inside longer test chains (and so fails the
    release's own substring gate)."""
    assert mm.LEAKAGE_RULES == ("test", "either")
    assert mm.DEFAULT_LEAKAGE_RULE == "either"
    assert mm.SUBSTRING_MIN_LEN == 20


def test_leakage_search_aligns_every_pair_without_the_kmer_prefilter(tmp_path):
    """The k-mer prefilter at -s 7.5 misses weak homologs (30-50 % identity) that
    meet the criterion; --prefilter-mode 2 aligns every training x test pair,
    which costs seconds at this database size."""
    cmd = mm.leakage_search_cmd(
        tmp_path / "train.fa", tmp_path / "test.fa", tmp_path / "hits.tsv", tmp_path
    )
    assert cmd.count("--prefilter-mode") == 1
    assert cmd[cmd.index("--prefilter-mode") + 1] == "2"


@pytest.mark.parametrize(
    ("test_cov", "train_cov", "as_test", "as_either"),
    [
        (1.0, 0.3, True, True),  # training construct contains the test chain
        (0.5, 1.0, False, True),  # test chain contains the training chain
        (0.8, 0.8, True, True),  # boundary, both sides
        (0.79, 0.79, False, False),  # below on both sides
        (0.79, 0.8, False, True),  # boundary on the training side only
    ],
)
def test_is_leak_per_rule(test_cov, train_cov, as_test, as_either):
    hit = _hit(test_cov, train_cov)
    assert mm.is_leak(hit) is as_either  # default rule ("either", decision D2)
    assert mm.is_leak(hit, rule="test") is as_test
    assert mm.is_leak(hit, rule="either") is as_either


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError, match="leakage rule"):
        mm.is_leak(_hit(1.0, 1.0), rule="both")


def test_leakage_rule_record_roundtrip(tmp_path):
    assert mm.read_leakage_record(tmp_path) is None
    path = mm.write_leakage_rule(tmp_path, "either")
    assert path == tmp_path / mm.LEAKAGE_RULE_FILE
    rec = json.loads(path.read_text())
    assert rec["rule"] == "either"
    assert rec["min_seq_id"] == 0.3 and rec["min_coverage"] == 0.8
    assert "training chain" in rec["coverage_of"]
    assert mm.read_leakage_record(tmp_path) == rec
    with pytest.raises(ValueError, match="leakage rule"):
        mm.write_leakage_rule(tmp_path, "both")


@requires_mmseqs
def test_stage2_either_rule_drops_training_chain_inside_test_chain(fastas, tmp_path):
    """A test chain that CONTAINS a shorter training chain (51677 with
    51674-51676 in the audit): missed by "test", caught by "either"."""
    train_fa, test_fa = fastas
    by_rule = {
        rule: redundancy.stage2_search_removal(
            train_fa,
            test_fa,
            tmp_path / f"{rule}_hits.tsv",
            tmp_path / f"{rule}_tmp",
            tmp_path / f"{rule}.log",
            rule=rule,
        )
        for rule in ("test", "either")
    }
    by_test, by_either = by_rule["test"], by_rule["either"]
    assert FRAG_TRAIN not in by_test and MUTFRAG_TRAIN not in by_test
    assert by_either == by_test | {FRAG_TRAIN, MUTFRAG_TRAIN}
    assert UNRELATED_TRAIN not in by_either


@requires_mmseqs
def test_find_leaks_reports_training_chain_coverage(fastas, tmp_path):
    train_fa, test_fa = fastas
    hits = mm.find_leaks(
        train_fa,
        test_fa,
        tmp_path / "h.tsv",
        tmp_path / "tmp",
        tmp_path / "log",
        rule="either",
    )
    pairs = {(h.train_id, h.test_id): h for h in hits}
    frag = pairs[(FRAG_TRAIN, FRAG_TEST)]
    assert frag.train_cov == pytest.approx(1.0) and frag.test_cov < 0.8
    assert frag.pident == pytest.approx(100.0)
    mut = pairs[(MUTFRAG_TRAIN, FRAG_TEST)]
    assert mut.train_cov >= 0.8 and mut.test_cov < 0.8


# ------------------------------------------------- substring containment


def test_substring_containments_both_directions():
    test = {"T1": "M" + "ACDEFGHIKLMNPQRSTVWYACDEF" + "W" * 10, "T2": "Q" * 40}
    train = {
        "a.fasta:inside_test": "ACDEFGHIKLMNPQRSTVWY",  # 20 aa inside T1
        "a.fasta:too_short": "CDEFGHIKLMNPQRSTVWY",  # 19 aa inside T1
        "a.fasta:contains_test": "GG" + test["T1"] + "GG",  # T1 inside it
        "a.fasta:unrelated": "HHHHHHHHHHHHHHHHHHHHHHHHH",
    }
    found = package_release.find_substring_containments(train, test)
    got = {(c.train_label, c.test_id, c.direction, c.length) for c in found}
    assert got == {
        ("a.fasta:inside_test", "T1", "train in test", 20),
        ("a.fasta:contains_test", "T1", "test in train", len(test["T1"])),
    }


def test_substring_check_threshold_is_configurable():
    test = {"T1": "ACDEFGHIKLMNPQRSTVWYW"}
    train = {"x:short": "ACDEFGHIKL"}  # 10 aa inside T1
    assert package_release.find_substring_containments(train, test) == []
    found = package_release.find_substring_containments(train, test, min_len=10)
    assert [(c.train_label, c.direction) for c in found] == [
        ("x:short", "train in test")
    ]


@requires_mmseqs
def test_gate_fails_on_substring_containment_under_test_rule(tmp_path):
    """The exact half-length fragment passes the test-coverage rule (50 % of
    the test chain) but the gate still fails it: substring containment of
    >= 20 aa is rejected whatever the rule."""
    train, test = _fixture_seqs()
    train = {k: train[k] for k in (FRAG_TRAIN, UNRELATED_TRAIN)}
    bundle = _make_bundle(tmp_path, train, test)
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="test")
    msg = str(exc.value)
    assert "exact-substring containment" in msg
    assert FRAG_TRAIN in msg and FRAG_TEST in msg
    assert "train in test" in msg
    assert "0 (training record, test chain) pairs" in msg  # coverage rule: clean


@requires_mmseqs
def test_gate_rule_either_rejects_what_rule_test_passes(tmp_path, capsys):
    train, test = _fixture_seqs()
    train = {k: train[k] for k in (MUTFRAG_TRAIN, UNRELATED_TRAIN)}
    bundle = _make_bundle(tmp_path, train, test)
    package_release.assert_no_leakage(bundle, rule="test")
    assert "leakage gate: OK" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="either")
    msg = str(exc.value)
    assert MUTFRAG_TRAIN in msg and FRAG_TEST in msg
    assert "rule 'either'" in msg
    assert UNRELATED_TRAIN not in msg


# ------------------------------------- package step: the recorded rule


#: An original CheZOD117 sequence (unrelated to every fixture chain), as the
#: SETH FASTA under data/external/chezod/seth_github holds them.
ORIGINAL_CHEZOD = "hmbdi"


def _write_chezod117_original(root: Path, records: dict | None = None) -> Path:
    if records is None:
        records = {ORIGINAL_CHEZOD: rand_seq(random.Random(117), 82)}
    return write_chezod117(root, None, records).chezod117_original


def _make_release_inputs(
    root: Path, train: dict[str, str], test: dict[str, str], rule: str | None
) -> Path:
    """A minimal repo root + work dir that ``package_release.main`` accepts."""
    work = root / "work"
    (root / "docs" / "dataset").mkdir(parents=True)
    (root / "docs" / "dataset" / "bundle-README.md").write_text("# bundle\n")
    items = list(test.items())
    write_chezod117(root, dict(items[:1]), None)
    _write_chezod117_original(root)
    (work / "testset").mkdir(parents=True)
    write_fasta(dict(items[1:]), work / "testset" / "TriZOD_test_set.fasta")
    (work / "testset" / "TriZOD_test_set_labels.tsv").write_text("id\tlabel\n")
    mm_dir = work / "mmseqs"
    mm_dir.mkdir(parents=True)
    clusters = "".join(f"{k}\t{k}\n" for k in train)
    for tier in package_release.TIERS:
        write_fasta(train, mm_dir / f"train_{tier}_best.fasta")
        write_fasta(train, mm_dir / f"train_{tier}.fasta")
        (mm_dir / f"train_{tier}_clu_best.tsv").write_text(clusters)
        (mm_dir / f"train_{tier}_clu.tsv").write_text(clusters)
        scored = root / "data" / "interim" / "scored" / tier
        scored.mkdir(parents=True)
        (scored / "scores.json").write_text('{"ID": "x"}\n')
    if rule is not None:
        mm.write_leakage_rule(mm_dir, rule)
    return work


def _package(root: Path, work: Path, *extra: str) -> Path:
    package_release.main(
        ["--version", "t", "--work-dir", str(work), "--root", str(root), *extra]
    )
    return work / "release_bundle" / "trizod-dataset-t"


@requires_mmseqs
def test_package_gate_checks_the_rule_the_build_recorded(tmp_path):
    train, test = _fixture_seqs()
    clean_for_test = {k: train[k] for k in (MUTFRAG_TRAIN, UNRELATED_TRAIN)}

    root_t = tmp_path / "rule_test"
    work_t = _make_release_inputs(root_t, clean_for_test, test, "test")
    manifest = json.loads((_package(root_t, work_t) / "MANIFEST.json").read_text())
    leak = manifest["leakage"]
    assert leak["rule"] == "test"
    assert leak["recorded_by_build"] is True
    assert leak["substring_gate_min_len"] == 20
    assert leak["gate"] == "passed"

    root_e = tmp_path / "rule_either"
    work_e = _make_release_inputs(root_e, clean_for_test, test, "either")
    with pytest.raises(SystemExit) as exc:
        _package(root_e, work_e)
    assert MUTFRAG_TRAIN in str(exc.value)
    bundle = work_e / "release_bundle" / "trizod-dataset-t"
    assert not (bundle / "MANIFEST.json").exists()  # no manifest for a failed gate


def test_package_refuses_a_rule_other_than_the_recorded_one(tmp_path):
    train, test = _fixture_seqs()
    work = _make_release_inputs(
        tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test, "test"
    )
    with pytest.raises(SystemExit, match="recorded"):
        _package(tmp_path, work, "--leakage-rule", "either")


def test_package_requires_a_recorded_rule_or_an_explicit_one(tmp_path):
    train, test = _fixture_seqs()
    work = _make_release_inputs(
        tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test, None
    )
    with pytest.raises(SystemExit, match="leakage rule"):
        _package(tmp_path, work)


@requires_mmseqs
def test_package_explicit_rule_without_record_is_marked_unrecorded(tmp_path):
    train, test = _fixture_seqs()
    work = _make_release_inputs(
        tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test, None
    )
    bundle = _package(tmp_path, work, "--leakage-rule", "either")
    leak = json.loads((bundle / "MANIFEST.json").read_text())["leakage"]
    assert leak["rule"] == "either" and leak["recorded_by_build"] is False


# ------------------------------------------ redundancy step end to end


def _make_redundancy_inputs(root: Path) -> Path:
    train, test = _fixture_seqs()
    rng = random.Random(7)
    pool = dict(train)
    pool.update({f"95{i}_1_1_1": rand_seq(rng, 80 + 7 * i) for i in range(6)})
    work = root / "work"
    for tier in redundancy.TIERS:  # every tier holds the whole pool (nested)
        d = work / "final_dataset" / tier
        d.mkdir(parents=True)
        write_fasta(pool, d / f"{tier}.fasta")
    items = list(test.items())
    write_chezod117(root, dict(items[:1]), None)
    _write_chezod117_original(root)
    (work / "testset").mkdir(parents=True)
    write_fasta(dict(items[1:]), work / "testset" / "TriZOD_test_set.fasta")
    return work


#: Homologue of an original CheZOD117 sequence, in every pool of the run below.
HMBDI_HOMOLOG = "34812_1_1_1"


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    """One ``redundancy.main`` under the default rule, shared by the read-only
    tests of its ``mmseqs/`` dir. Every pool also holds a former test chain
    with a homologue (named in a stale retired-chain file) and a homologue of
    an original CheZOD117 sequence."""
    root = tmp_path_factory.mktemp("redundancy")
    work = _make_redundancy_inputs(root)
    former = _add_former_test_chain(work)
    write_fasta({FORMER: former}, work / "testset" / STALE_FILE)
    hmbdi = read_fasta(resolve_paths(root=root).chezod117_original)[ORIGINAL_CHEZOD]
    for tier in redundancy.TIERS:
        fa = work / "final_dataset" / tier / f"{tier}.fasta"
        write_fasta({**read_fasta(fa), HMBDI_HOMOLOG: "G" + hmbdi}, fa)
    redundancy.main(["--work-dir", str(work), "--root", str(root)])
    return work / "mmseqs"


@requires_mmseqs
def test_redundancy_applies_and_records_the_default_rule(default_run):
    assert mm.read_leakage_record(default_run)["rule"] == mm.DEFAULT_LEAKAGE_RULE
    kept = set(read_fasta(default_run / "unfiltered_no_testset.fasta"))
    leaks = {CONTAIN_TRAIN, RATIO_TRAIN, DELETION_TRAIN, FRAG_TRAIN, MUTFRAG_TRAIN}
    assert not leaks & kept
    assert UNRELATED_TRAIN in kept


def _hit_lines(tsv: Path) -> set[str]:
    return {ln for ln in tsv.read_text().splitlines() if ln.strip()}


@requires_mmseqs
def test_redundancy_stage2_searches_once_and_matches_per_tier_searches(
    tmp_path, monkeypatch
):
    """Stage 2 runs one easy-search, on the unfiltered superset; each tier's
    hits are that search restricted to the tier's IDs. Checked against a
    separate search of every (nested, strictly smaller) tier FASTA -- what the
    step ran before. The search is the same under both rules (only the parsed
    hits are filtered differently), so one rule suffices."""
    rule = "test"
    work = _make_redundancy_inputs(tmp_path)
    final = work / "final_dataset"
    pool = read_fasta(final / "unfiltered" / "unfiltered.fasta")
    ids = sorted(pool)
    # nested tiers, each leak in a different one
    keep = {
        "tolerant": [i for i in ids if i != CONTAIN_TRAIN],
        "moderate": [i for i in ids if i not in (CONTAIN_TRAIN, FRAG_TRAIN)],
        "strict": [RATIO_TRAIN, MUTFRAG_TRAIN, UNRELATED_TRAIN, ids[-1]],
    }
    for tier, members in keep.items():
        write_fasta({i: pool[i] for i in members}, final / tier / f"{tier}.fasta")

    searches = []
    real_find_leaks = redundancy.find_leaks

    def counting_find_leaks(train_fa, *args, **kwargs):
        searches.append(Path(train_fa).name)
        return real_find_leaks(train_fa, *args, **kwargs)

    monkeypatch.setattr(redundancy, "find_leaks", counting_find_leaks)
    argv = ["--work-dir", str(work), "--root", str(tmp_path), "--leakage-rule", rule]
    redundancy.main(argv)
    monkeypatch.undo()
    assert searches == ["unfiltered.fasta"]

    out = work / "mmseqs"
    assert mm.read_leakage_record(out)["rule"] == rule
    combined = out / "combined_testset.fasta"
    unfiltered_kept = set(read_fasta(out / "unfiltered_no_testset.fasta"))
    assert not {CONTAIN_TRAIN, RATIO_TRAIN, DELETION_TRAIN} & unfiltered_kept
    # rule "test" keeps a training chain inside a test chain
    assert {FRAG_TRAIN, MUTFRAG_TRAIN, UNRELATED_TRAIN} <= unfiltered_kept
    unfiltered_removed = set(pool) - unfiltered_kept
    for tier in redundancy.TIERS:
        fa = final / tier / f"{tier}.fasta"
        tier_ids = set(read_fasta(fa))
        own = tmp_path / f"own_{tier}_hits.tsv"
        own_hits = {
            h.train_id
            for h in mm.find_leaks(
                fa, combined, own, tmp_path / f"own_{tier}", tmp_path / "log", rule
            )
        }
        assert _hit_lines(out / f"{tier}_testset_hits.tsv") == _hit_lines(own), tier
        kept = set(read_fasta(out / f"{tier}_no_testset.fasta"))
        assert not kept & own_hits, tier
        # removed = (stage-1 | stage-2) restricted to the tier, as before
        assert kept == tier_ids - unfiltered_removed, tier


@requires_mmseqs
def test_redundancy_refuses_a_tier_that_is_not_nested(tmp_path):
    work = _make_redundancy_inputs(tmp_path)
    strict_fa = work / "final_dataset" / "strict" / "strict.fasta"
    write_fasta({"999_1_1_1": AA * 3}, strict_fa)
    with pytest.raises(SystemExit, match="not a subset"):
        redundancy.main(["--work-dir", str(work), "--root", str(tmp_path)])


# ------------------------------------------------------- CLI + script


@pytest.mark.parametrize("command", ["redundancy", "package"])
def test_the_cli_refuses_an_unknown_leakage_rule(command):
    from typer.testing import CliRunner

    from trizod.cli.main import app

    r = CliRunner().invoke(app, ["dataset", command, "--leakage-rule", "both"])
    assert r.exit_code == 2
    assert "invalid choice: 'both'" in r.output


def earlier_test_sets(data: Path) -> list[Path]:
    """The earlier test sets finalize crosswalks, under the data root ``data``."""
    return cw.local_files(cw.default_set_specs(data))


def write_earlier_test_sets(data: Path) -> None:
    for f in earlier_test_sets(data):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")


def write_stub_uv(
    bindir: Path, log: Path, fail: str | None = None, envlog: Path | None = None
) -> None:
    """A stub ``uv`` in ``bindir`` that logs its arguments to ``log``, one call
    at a time (step 2 of the build runs two at once, and two long lines written
    together interleave); runs the build's queries of
    ``trizod.dataset.release_info`` (the dated inputs, the version) with this
    Python; fails the calls matching the case pattern ``fail``; and writes the
    TRIZOD_* variables the calibration step sees to ``envlog``."""
    bindir.mkdir(exist_ok=True)
    stub = bindir / "uv"
    stub.write_text(
        "#!/bin/sh\n"
        f'until mkdir "{log}.lock" 2>/dev/null; do sleep 0.01; done\n'
        f'echo "$*" >> "{log}"\n'
        f'rmdir "{log}.lock"\n'
        # uv run -q python -c CODE ARGS
        f'case "$*" in *release_info*) shift 3; exec "{sys.executable}" "$@";; esac\n'
        + (f'case "$*" in {fail}) exit 3;; esac\n' if fail else "")
        + (
            f'case "$*" in *compute.py*) env | grep "^TRIZOD_" | sort > "{envlog}";; '
            "esac\n"
            if envlog
            else ""
        )
    )
    stub.chmod(0o755)


def _run_build_script(
    tmp_path: Path,
    *args: str,
    fail: str | None = None,
    check: bool = True,
    env_extra: dict | None = None,
    allow_dirty: bool = True,
) -> tuple[list[str], subprocess.CompletedProcess]:
    """Run a copy of scripts/build_dataset.sh with stub uv/mmseqs that log
    their arguments, on a stub snapshot, xref-source folder and data root;
    returns the logged ``uv`` calls and the run. ``fail``: a case pattern of
    the uv calls that fail. ``env_extra``: the caller's environment; the stub
    writes the TRIZOD_* variables the calibration step sees to compute.env.
    ``allow_dirty``: pass --allow-dirty, else run from a clean git checkout."""
    repo = Path(__file__).resolve().parents[1]
    code = tmp_path / "repo"
    (code / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy(repo / "scripts" / "build_dataset.sh", code / "scripts")
    if not allow_dirty:
        git = ["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t"]
        own = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "build"]):
            subprocess.run([*git, *cmd], check=True, env=own)
    snap = tmp_path / "bmrb_entries_2030-01-01"
    snap.mkdir(exist_ok=True)
    (snap / "BMRB_SNAPSHOT.json").write_text("{}\n")
    xref = tmp_path / "xref"
    xref.mkdir(exist_ok=True)
    (xref / "MANIFEST.json").write_text("{}\n")
    data = tmp_path / "data_root"
    for d in ("chezod", "chezod117"):
        (data / "data" / "external" / d).mkdir(parents=True, exist_ok=True)
    uniprot = data / ri.UNIPROT_SOURCE  # the default
    uniprot.mkdir(parents=True, exist_ok=True)
    (uniprot / "MANIFEST.json").write_text("{}\n")
    write_earlier_test_sets(data)
    labels = tmp_path / "xray.parquet", tmp_path / "hetnoe.parquet"
    for f in (*labels, tmp_path / "chains_filtered.parquet"):
        f.write_text("")
    bindir = tmp_path / "bin"
    log = tmp_path / "uv.log"
    log.unlink(missing_ok=True)
    write_stub_uv(bindir, log, fail, envlog=tmp_path / "compute.env")
    (bindir / "mmseqs").write_text(
        f'#!/bin/sh\necho "$*" >> "{tmp_path / "mmseqs.log"}"\necho 18-test\n'
    )
    (bindir / "mmseqs").chmod(0o755)
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        **(env_extra or {}),
    }
    run = subprocess.run(
        [
            "bash",
            str(code / "scripts" / "build_dataset.sh"),
            "--bmrb-dir",
            str(snap),
            "--xref-sources",
            str(xref),
            "--out",
            str(tmp_path / "out"),
            "--data-root",
            str(data),
            "--xray-labels",
            str(labels[0]),
            "--hetnoe-labels",
            str(labels[1]),
            *(["--allow-dirty"] if allow_dirty else []),
            "--version",
            "9.9",
            *args,
        ],
        check=check,
        env=env,
        capture_output=True,
        text=True,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return calls, run


def test_build_script_runs_the_release_from_one_checkout(tmp_path):
    calls, _ = _run_build_script(tmp_path)
    out = tmp_path / "out"
    scoring = [c for c in calls if c.startswith("run trizod --input-dir")]
    assert len(scoring) == 4 and all("--rereference-mode both" in c for c in scoring)
    assert any("trizod.dataset.scored write" in c for c in calls)
    chain = [
        c.split(" --root")[0]
        for c in calls
        if " trizod dataset " in c or "trizod.dataset.finalize" in c
    ]
    assert chain == [
        "run trizod dataset build",
        "run trizod dataset test-set",
        "run trizod dataset redundancy",
        "run trizod dataset representatives",
        "run trizod dataset package --version 9.9",
        "run --with pyarrow python -m trizod.dataset.finalize --parquet "
        f"{out}/parquet/trizod_dataset.parquet --shifts "
        f"{out}/parquet-uncalibrated/trizod_shifts.parquet --bundle "
        f"{out}/build/release_bundle/trizod-dataset-9.9 --bmrb-dir "
        f"{tmp_path}/bmrb_entries_2030-01-01 --out {out}/release --force "
        f"--crosswalk-root {tmp_path}/data_root --pkl-dir "
        f"{out}/root/tmp/bmrb_entries --calibration-input "
        f"{out}/parquet-uncalibrated/trizod_dataset.parquet --xref-sources "
        f"{tmp_path}/xref",
    ]
    red = next(c for c in calls if "dataset redundancy" in c)
    pkg = next(c for c in calls if "dataset package" in c)
    assert red.endswith("--leakage-rule either") and pkg.endswith(
        "--leakage-rule either"
    )
    # step 2 builds both tables without calibration, step 4 the main table with it
    parquet = [c for c in calls if "build_parquet_dataset.py" in c]
    assert len(parquet) == 3
    assert not any("--calibration" in c for c in parquet[:2])
    assert f"--calibration {out}/calibration" in parquet[2]
    # the calibration runs on this build's work dir and snapshot
    cal = next(c for c in calls if "framework/compute.py" in c)
    assert f"--build-dir {out}/build " in cal
    assert f"--bmrb-dir {tmp_path}/bmrb_entries_2030-01-01 " in cal
    fin = next(c for c in calls if "trizod.dataset.finalize" in c)
    assert (
        f"--calibration-input {out}/parquet-uncalibrated/trizod_dataset.parquet" in fin
    )
    assert "--scoring-commit" not in fin  # the bundle's stamp names it
    # no step runs on another snapshot than the one given
    assert (out / "root" / "data" / "raw" / "bmrb_entries").resolve() == (
        tmp_path / "bmrb_entries_2030-01-01"
    )


#: The stamp check refuses the scores.
REFUSE_SCORES = '*"scored check"*'


def test_build_script_refuses_scores_of_other_code(tmp_path):
    scored = tmp_path / "out" / "root" / "data" / "interim" / "scored" / "strict"
    scored.mkdir(parents=True)
    (scored / "scores.json").write_text("{}\n")
    calls, run = _run_build_script(tmp_path, fail=REFUSE_SCORES, check=False)
    assert run.returncode != 0 and "--rescore" in run.stderr
    assert not any("dataset build" in c for c in calls)
    calls, run = _run_build_script(tmp_path, "--rescore", fail=REFUSE_SCORES)
    assert sum(c.startswith("run trizod --input-dir") for c in calls) == 4


def test_build_script_reuses_only_scores_of_committed_code(tmp_path):
    (tmp_path / "out" / "root" / "data" / "interim" / "scored").mkdir(parents=True)
    calls, _ = _run_build_script(tmp_path, allow_dirty=False)
    check = next(c for c in calls if "scored check" in c)
    assert check.endswith(" --require-clean")
    # a dry run (--allow-dirty) may reuse scores of uncommitted code
    calls, _ = _run_build_script(tmp_path)
    check = next(c for c in calls if "scored check" in c)
    assert "--require-clean" not in check


def test_build_script_reads_the_mmseqs_version_once(tmp_path):
    calls, _ = _run_build_script(tmp_path)
    assert sum("mm.mmseqs_version()" in c for c in calls) == 1
    assert not (tmp_path / "mmseqs.log").exists()  # the script runs no mmseqs


def test_build_script_needs_the_dated_snapshot(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TRIZOD_BMRB_DIR": ""}
    repo = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        ["bash", str(repo / "scripts" / "build_dataset.sh"), "--out", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0 and "--bmrb-dir" in run.stderr


def test_redundancy_removes_search_logs_of_the_old_per_tier_layout(tmp_path):
    # stage 2 now writes one search log; older runs left one per tier
    from trizod.dataset.redundancy import STALE_SEARCH_LOGS, remove_stale_outputs

    for name in STALE_SEARCH_LOGS:
        (tmp_path / name).write_text("old run\n")
    kept = tmp_path / "unfiltered_easy_search.log"
    kept.write_text("current run\n")

    remove_stale_outputs(tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [kept.name]


# --------------------- the leakage targets (dataset release 0.4.1)
#
# The leakage targets are the TriZOD test set and CheZOD117 (its released
# chains and the 117 original sequences), nothing else. Until v0.4.0 a pinned
# chain that left the test set stayed a leakage target in
# testset/TriZOD_test_retired.fasta; a file of that name left in an old work
# dir is read by no step, so such a chain and its homologues are ordinary
# chains.

FORMER = "980_1_1_1"
FORMER_HOMOLOG = "981_1_1_1"
STALE_FILE = "TriZOD_test_retired.fasta"


def _add_former_test_chain(work: Path) -> str:
    """A former test chain and a ~90 %-identity homologue, in every pool."""
    rng = random.Random(1980)
    former = rand_seq(rng, 110)
    homolog = substitute(former, list(range(4, 110, 9)))
    for tier in redundancy.TIERS:
        fa = work / "final_dataset" / tier / f"{tier}.fasta"
        pool = read_fasta(fa)
        pool.update({FORMER: former, FORMER_HOMOLOG: homolog})
        write_fasta(pool, fa)
    return former


@requires_mmseqs
def test_a_former_test_chain_is_no_leakage_target(default_run):
    assert FORMER not in read_fasta(default_run / "combined_testset.fasta")
    for tier in redundancy.TIERS:
        kept = set(read_fasta(default_run / f"{tier}_no_testset.fasta"))
        assert {FORMER, FORMER_HOMOLOG} <= kept, tier


def test_leakage_targets_are_the_test_set_and_chezod117_only(tmp_path):
    testset_dir = tmp_path / "testset"
    testset_dir.mkdir()
    (testset_dir / STALE_FILE).write_text("")
    chezod = tmp_path / "CheZOD117_test_set.fasta"
    original = tmp_path / "CheZOD117_test_set_sequences.fasta"
    assert redundancy.leakage_target_sources(chezod, testset_dir) == [
        chezod,
        testset_dir / "TriZOD_test_set.fasta",
    ]
    assert redundancy.leakage_target_sources(chezod, testset_dir, original) == [
        chezod,
        original,
        testset_dir / "TriZOD_test_set.fasta",
    ]


@requires_mmseqs
def test_package_stages_no_former_test_chains(tmp_path):
    # a stale file naming a training chain: neither staged nor a gate target
    train, test = _fixture_seqs()
    clean = {k: train[k] for k in (UNRELATED_TRAIN,)}
    work = _make_release_inputs(tmp_path, clean, test, "test")
    write_fasta({FORMER: clean[UNRELATED_TRAIN]}, work / "testset" / STALE_FILE)
    bundle = _package(tmp_path, work)
    assert not (bundle / "test" / STALE_FILE).exists()
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    assert set(manifest["test_sets"]) == {
        "CheZOD117",
        "CheZOD117_original",
        "TriZOD_test",
    }


# ------------------- both search directions, bit floor (release audit E22)
#
# 26357_1_1_1 (130 aa, redundant at the tolerant tier) and CheZOD117 chain
# 19135_1_1_1 (467 aa), both as deposited at BMRB: the alignment scores 130
# bits either way, but spans 76 % of the training chain with the training chain
# as query and 80 % with the test chain as query. Only the reverse search
# finds the pair.

REVERSE_TRAIN = "26357_1_1_1"
REVERSE_TEST = "19135_1_1_1"
REVERSE_PAIR = {
    REVERSE_TRAIN: (
        "MQTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKAGSKDNIKHVPGGGSVQIVYKP"
        "VDLSKVTSKAGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSCIGSLDNITHVPGGGNKKIE"
    ),
    REVERSE_TEST: (
        "MADERKDEGKAPHWTSASLTEAAAHPHSPEMKDQGGSGEGLSRSANGFPYREEEEGAFGEHGSQGTYSDT"
        "KENGINGELTSADRETAEEVSARIVQVVTAEAVAVLKGEQEKEAQHKDQPAALPLAAEETVNLPPSPPPS"
        "PASEQTAALEEATSGESAQAPSAFKQAKDKVTDGITKSPEKRSSLPRPSSILPPRRGVSGDREENSFSLN"
        "SSISSARRTTRSEPIRRAGKSGTSTPTTPGSTAITPGTPPSYSSRTPGTPGTPSYPRTPGTPKSGILVPS"
        "EKKVAIIRTPPKSPATPKQLRLINQPLPDLKNVKSKIGSTDNIKYQPKGGQVQIVTKKIDLSHVTSKCGS"
        "LKNIRHRPGGGRVKIESVKLDFKEKAQAKVGSLDNAHHVPGGGNVKIDSQKLNFREHAKARVDHGAEIIT"
        "QSPSRSSVASPRRLSNVSSSGSINLLESPQLATLAEDVTAALAKQGL"
    ),
}


def _reverse_pair_fastas(tmp_path: Path) -> tuple[Path, Path]:
    train_fa, test_fa = tmp_path / "train.fasta", tmp_path / "test.fasta"
    write_fasta({REVERSE_TRAIN: REVERSE_PAIR[REVERSE_TRAIN]}, train_fa)
    write_fasta({REVERSE_TEST: REVERSE_PAIR[REVERSE_TEST]}, test_fa)
    return train_fa, test_fa


def _bits_hit(bits: float) -> mm.LeakageHit:
    return mm.LeakageHit(
        train_id="tr",
        test_id="te",
        pident=40.0,
        evalue=1e-3,
        bits=bits,
        train_cov=1.0,
        test_cov=1.0,
        train_len=100,
        test_len=100,
    )


@pytest.mark.parametrize(("bits", "leak"), [(26.9, False), (27.0, True), (40, True)])
def test_the_significance_floor_is_a_bit_score(bits, leak):
    # the E-value is ignored: it depends on the query length and the size of
    # the target database, i.e. on the search direction
    assert mm.is_leak(_bits_hit(bits)) is leak
    assert mm.LEAKAGE_MIN_BITS == 27.0


def test_the_search_reports_every_alignment_above_the_floor(tmp_path):
    cmd = mm.leakage_search_cmd(
        tmp_path / "a.fa", tmp_path / "b.fa", tmp_path / "h.tsv", tmp_path
    )
    assert float(cmd[cmd.index("-e") + 1]) == mm.LEAKAGE_SEARCH_EVALUE >= 10
    assert "bits" in mm.LEAKAGE_FORMAT.split(",")


def test_a_reverse_hit_is_keyed_training_then_test(tmp_path):
    tsv = tmp_path / "rev.tsv"
    # test chain T (query, 50 aa) aligned over residues 1-50 of training chain
    # R (target, 200 aa)
    tsv.write_text(
        leakage_row(
            query="T",
            target="R",
            pident=55.0,
            evalue=1e-9,
            bits=60,
            qstart=1,
            qend=50,
            qlen=50,
            tstart=1,
            tend=50,
            tlen=200,
        )
    )
    (hit,) = mm.parse_leakage_hits(tsv, reverse=True)
    assert (hit.train_id, hit.test_id, hit.direction) == ("R", "T", mm.REVERSE)
    assert hit.test_cov == pytest.approx(1.0) and hit.train_cov == pytest.approx(0.25)
    assert (hit.train_len, hit.test_len) == (200, 50)


def test_find_leaks_takes_the_union_of_both_directions(tmp_path, monkeypatch):
    # a synthetic pair only the reverse search reports above the thresholds
    # (the forward one spans 76 % of the training chain), and one only the
    # forward search does
    fwd = leakage_row(
        query="R1",
        target="T1",
        pident=62.0,
        evalue=1e-37,
        bits=130,
        qstart=32,
        qend=130,
        qlen=130,
        tstart=299,
        tend=398,
        tlen=467,
    ) + leakage_row(
        query="R2",
        target="T2",
        pident=40.0,
        evalue=1e-5,
        bits=40,
        qstart=1,
        qend=90,
        qlen=90,
        tstart=1,
        tend=90,
        tlen=95,
    )
    rev = leakage_row(
        query="T1",
        target="R1",
        pident=57.1,
        evalue=1e-37,
        bits=130,
        qstart=306,
        qend=410,
        qlen=467,
        tstart=7,
        tend=110,
        tlen=130,
    )
    monkeypatch.setattr(mm, "run", fake_run(fwd, rev))
    (tmp_path / "train.fa").write_text(">R1\n" + "A" * 130 + "\n")
    (tmp_path / "test.fa").write_text(">T1\n" + "A" * 467 + "\n")
    hits = mm.find_leaks(
        tmp_path / "train.fa",
        tmp_path / "test.fa",
        tmp_path / "hits.tsv",
        tmp_path / "tmp",
        tmp_path / "log",
    )
    got = {(h.train_id, h.test_id): h.direction for h in hits}
    assert got == {("R1", "T1"): mm.REVERSE, ("R2", "T2"): mm.FORWARD}
    # the forward alignment alone would not have counted
    (fwd_r1,) = [
        h for h in mm.parse_leakage_hits(tmp_path / "hits.tsv") if h.train_id == "R1"
    ]
    assert not mm.is_leak(fwd_r1)
    assert mm.reverse_hits_path(tmp_path / "hits.tsv").read_text() == rev


def test_a_search_whose_evalue_cap_could_hide_a_pair_fails(tmp_path):
    tsv = tmp_path / "hits.tsv"
    query = tmp_path / "q.fa"
    query.write_text(">q\n" + "A" * 2000 + "\n")
    # k = E * 2**bits / qlen = 1e3: a 27-bit alignment of the 2000-aa query
    # would get E = 1e3 * 2000 * 2**-27 = 0.015 -- fine under a cap of 100 ...
    tsv.write_text(
        leakage_row(
            query="q",
            target="t",
            pident=50,
            evalue=1e3 * 100 / 2**40,
            bits=40,
            qstart=1,
            qend=100,
            qlen=100,
            tstart=1,
            tend=100,
            tlen=100,
        )
    )
    assert mm.check_evalue_headroom(tsv, query) == pytest.approx(1e3 * 2000 / 2**27)
    # ... but not under a cap of 0.01
    with pytest.raises(RuntimeError, match="LEAKAGE_SEARCH_EVALUE"):
        mm.check_evalue_headroom(tsv, query, cap=0.01)
    # a long identical pair: E underflows to 0 and 2**bits would overflow
    with tsv.open("a") as fh:
        fh.write(
            leakage_row(
                query="q",
                target="u",
                pident=100,
                evalue=0.0,
                bits=3000,
                qstart=1,
                qend=2000,
                qlen=2000,
                tstart=1,
                tend=2000,
                tlen=2000,
            )
        )
    assert mm.check_evalue_headroom(tsv, query) == pytest.approx(1e3 * 2000 / 2**27)


@requires_mmseqs
def test_only_the_reverse_search_finds_the_real_pair(tmp_path):
    train_fa, test_fa = _reverse_pair_fastas(tmp_path)
    hits = mm.find_leaks(
        train_fa, test_fa, tmp_path / "h.tsv", tmp_path / "tmp", tmp_path / "log"
    )
    assert [(h.train_id, h.test_id, h.direction) for h in hits] == [
        (REVERSE_TRAIN, REVERSE_TEST, mm.REVERSE)
    ]
    assert hits[0].train_cov >= 0.8 and hits[0].bits >= mm.LEAKAGE_MIN_BITS
    forward = mm.parse_leakage_hits(tmp_path / "h.tsv")
    assert forward and not any(mm.is_leak(h) for h in forward)


@requires_mmseqs
def test_stage2_removes_the_training_partner_of_a_reverse_hit(tmp_path):
    train_fa, test_fa = _reverse_pair_fastas(tmp_path)
    removed = redundancy.stage2_search_removal(
        train_fa, test_fa, tmp_path / "h.tsv", tmp_path / "tmp", tmp_path / "log"
    )
    assert removed == {REVERSE_TRAIN}  # the training chain, never the test chain


@requires_mmseqs
def test_the_gate_fails_on_a_pair_only_the_reverse_search_finds(tmp_path):
    bundle = _make_bundle(
        tmp_path,
        {REVERSE_TRAIN: REVERSE_PAIR[REVERSE_TRAIN]},
        {"1_1_1_1": AA * 5, REVERSE_TEST: REVERSE_PAIR[REVERSE_TEST]},
    )
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="either")
    assert REVERSE_TRAIN in str(exc.value) and REVERSE_TEST in str(exc.value)


def _add_cluster_tables(bundle: Path, tier: str, members: dict[str, str]) -> None:
    """A redundant row: listed in the tier's cluster tables under a training
    representative, its sequence only in scores.json."""
    rep = next(iter(read_fasta(bundle / "train" / tier / f"train_{tier}_best.fasta")))
    header = "cluster_repr\tmember\tbest_repr\tmember_quality\n"
    rows = [f"{rep}\t{rep}\t{rep}\t1\n"] + [f"{rep}\t{m}\t{rep}\t0\n" for m in members]
    (bundle / "train" / tier / "clusters_best.tsv").write_text(header + "".join(rows))
    (bundle / "train" / tier / "clusters.tsv").write_text(
        "".join(f"{rep}\t{m}\n" for m in [rep, *members])
    )
    scores = bundle / "scores" / tier
    scores.mkdir(parents=True, exist_ok=True)
    (scores / "scores.json").write_text(
        "".join(json.dumps({"ID": m, "seq": q}) + "\n" for m, q in members.items())
    )


def test_training_records_include_every_cluster_member(tmp_path):
    train, test = _fixture_seqs()
    bundle = _make_bundle(tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test)
    _add_cluster_tables(bundle, "strict", {"907_1_1_1": "MKV" * 30})
    records = package_release.training_records(bundle)
    assert records["strict/clusters_best.tsv:907_1_1_1"] == "MKV" * 30
    assert records["strict/clusters.tsv:907_1_1_1"] == "MKV" * 30
    assert (
        records["strict/train_strict_best.fasta:" + UNRELATED_TRAIN]
        == (train[UNRELATED_TRAIN])
    )


def test_a_cluster_member_without_a_sequence_fails_the_gate(tmp_path):
    train, test = _fixture_seqs()
    bundle = _make_bundle(tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test)
    _add_cluster_tables(bundle, "strict", {"907_1_1_1": "MKV" * 30})
    (bundle / "scores" / "strict" / "scores.json").write_text("")
    with pytest.raises(SystemExit, match="no sequence"):
        package_release.training_records(bundle)


@requires_mmseqs
def test_the_gate_reads_the_redundant_rows(tmp_path):
    # the training FASTAs are clean; a redundant member of a cluster contains
    # a test chain -- the gate used to read the FASTAs only and missed it
    train, test = _fixture_seqs()
    bundle = _make_bundle(tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test)
    _add_cluster_tables(bundle, "tolerant", {CONTAIN_TRAIN: train[CONTAIN_TRAIN]})
    with pytest.raises(SystemExit) as exc:
        package_release.assert_no_leakage(bundle, rule="either")
    assert f"tolerant/clusters_best.tsv:{CONTAIN_TRAIN}" in str(exc.value)


def test_the_package_step_stages_the_original_chezod117_sequences(tmp_path):
    train, test = _fixture_seqs()
    work = _make_release_inputs(
        tmp_path, {UNRELATED_TRAIN: train[UNRELATED_TRAIN]}, test, "either"
    )
    # an exact copy of an original CheZOD117 sequence in training fails the
    # gate, though it is no release chain
    original = read_fasta(resolve_paths(root=tmp_path).chezod117_original)
    copy = {"908_1_1_1": original[ORIGINAL_CHEZOD]}
    mm_dir = work / "mmseqs"
    for tier in package_release.TIERS:
        write_fasta(copy, mm_dir / f"train_{tier}_best.fasta")
        write_fasta(copy, mm_dir / f"train_{tier}.fasta")
        (mm_dir / f"train_{tier}_clu.tsv").write_text("908_1_1_1\t908_1_1_1\n")
        (mm_dir / f"train_{tier}_clu_best.tsv").write_text("908_1_1_1\t908_1_1_1\n")
    with pytest.raises(SystemExit, match="exact-sequence"):
        _package(tmp_path, work)
    bundle = work / "release_bundle" / "trizod-dataset-t"
    staged = bundle / "test" / package_release.CHEZOD117_ORIGINAL_FASTA
    assert read_fasta(staged) == original


@requires_mmseqs
def test_redundancy_removes_a_homologue_of_an_original_chezod117_sequence(default_run):
    # "hmbdi" is an original CheZOD117 sequence that is no release chain
    # (release audit E23: 34812_1_1_1, hmbdi plus one N-terminal Gly, was in
    # the moderate training set)
    assert ORIGINAL_CHEZOD in read_fasta(default_run / "combined_testset.fasta")
    for tier in redundancy.TIERS:
        kept = read_fasta(default_run / f"{tier}_no_testset.fasta")
        assert HMBDI_HOMOLOG not in kept, tier


def test_redundancy_requires_the_original_chezod117_sequences(tmp_path):
    work = _make_redundancy_inputs(tmp_path)
    (resolve_paths(root=tmp_path).chezod117_original).unlink()
    with pytest.raises(SystemExit, match="original CheZOD117"):
        redundancy.main(["--work-dir", str(work), "--root", str(tmp_path)])


def test_the_rule_record_names_the_bit_floor_and_both_directions(tmp_path):
    rec = json.loads(mm.write_leakage_rule(tmp_path, "either").read_text())
    assert rec["min_bits"] == mm.LEAKAGE_MIN_BITS
    assert "both" in rec["directions"]


@pytest.mark.parametrize(
    "version", ["18-8cc5c", "18.8cc5c", mm.RELEASE_MMSEQS, " 18-8cc5c\n"]
)
def test_every_form_of_the_release_version_names_its_build(version):
    assert mm.mmseqs_build(version) == "8cc5c"
    assert mm.mmseqs_build("20-ae60e") != mm.mmseqs_build(mm.RELEASE_MMSEQS)


def test_the_version_warning_uses_a_version_already_read(monkeypatch, capsys):
    def no_run():
        raise AssertionError("mmseqs version run again")

    monkeypatch.setattr(mm, "mmseqs_version", no_run)
    mm.warn_mmseqs_version(found="18.8cc5c")
    assert "WARNING" not in capsys.readouterr().out
    mm.warn_mmseqs_version(found="20-ae60e")
    assert "WARNING: mmseqs on PATH is 20-ae60e" in capsys.readouterr().out
