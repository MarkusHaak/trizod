"""Path contract for the dataset-build chain.

Thin wrapper over :mod:`trizod.paths` (the repo-wide source of truth). Keeps the
``resolve_paths(work_dir=..., root=...)`` contract the CLI modules rely on, so a
build can be redirected with ``--work-dir`` / ``--root`` while defaulting to the
canonical ``data/interim/build`` work area and the ``data/{raw,external,interim,
processed}`` tiers.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

from trizod import paths

#: The committed pinned TriZOD test set, part of the package.
PINNED_TESTSET = Path(__file__).resolve().parent / "pinned" / "TriZOD_test_set.fasta"


def repo_root() -> Path:
    """Repository root (delegates to :func:`trizod.paths.repo_root`)."""
    return paths.repo_root()


def add_path_arguments(ap: argparse.ArgumentParser) -> None:
    """Add ``--work-dir`` and ``--root``, the two arguments of
    :func:`resolve_paths`, to the option parser ``ap`` of a chain step."""
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="dataset build dir (default: <root>/data/interim/build)",
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help="repository root (default: auto-detected)",
    )


def resolve_paths(work_dir=None, root=None) -> SimpleNamespace:
    """Resolve every named path the dataset-build chain reads or writes.

    Args:
        work_dir: output/intermediate root (default ``data/interim/build``).
        root:     root holding ``data/`` and ``tmp/`` (default: the repository
                  root). The pinned test set always comes from this code
                  (:data:`PINNED_TESTSET`), whatever ``root`` is.
    """
    layout = paths.layout(root)
    work_dir = (
        Path(work_dir).resolve() if work_dir is not None else layout.interim_build
    )
    return SimpleNamespace(
        root=layout.root,
        work_dir=work_dir,
        # repo-root inputs
        scored=layout.interim_scored,
        pkl_dir=layout.pkl_dir,
        chezod117=layout.ext_chezod117 / "CheZOD117_test_set.fasta",
        # the CheZOD117 / CheZOD1174 sequences as SETH published them
        # (github.com/DagmarIlz/SETH); 2 of the 117 are no release chain
        chezod117_original=layout.ext_chezod
        / "seth_github"
        / "CheZOD117_test_set_sequences.fasta",
        chezod1174=layout.ext_chezod
        / "seth_github"
        / "CheZOD1174_training_set_sequences.fasta",
        chezod1325_txt=layout.ext_chezod_1325 / "allseqs1325.txt",
        # the pinned test set shipped with this code, never one under --root
        # (an older pin there would be resolved and gated without notice)
        pinned_testset=PINNED_TESTSET,
        # work-dir artifacts
        final_dataset=work_dir / "final_dataset",
        mmseqs=work_dir / "mmseqs",
        testset=work_dir / "testset",
        release_bundle=work_dir / "release_bundle",
        # deploy-fasta output
        deploy_out=layout.processed_deploy / "disorder_trizod.fasta",
    )
