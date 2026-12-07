#!/usr/bin/env bash
# Build a TriZOD dataset release end to end from ONE commit of this checkout:
#
#   0. score    the four tiers (trizod score, --rereference-mode both) and stamp
#               the scores with this checkout's scoring code and the snapshot
#               (python -m trizod.dataset.scored write)
#   1. chain    trizod dataset build -> test-set -> redundancy -> representatives
#               -> package (leakage rule 'either', MMseqs2 18-8cc5c)
#   2. parquet  both Parquets without calibration, side by side
#               (scripts/build_parquet_dataset.py; UniProt accessions checked
#               against the dated UniProt sequences, unlinked chains searched
#               with MMseqs2)
#   3. calibrate the G cuts on that Parquet (threshold framework, on this
#               build's work dir and snapshot; its caches go to root/tmp)
#   4. parquet  trizod_dataset.parquet again, with the calibration
#   5. finalize the deposit folder (trizod dataset finalize)
#
# Scores are reused only when their SCORED_BY.json stamp shows this checkout's
# scoring code, BMRB parser and snapshot, and a clean commit (python -m
# trizod.dataset.scored check --require-clean; --allow-dirty drops the last).
# Scores without such a stamp stop the build; --rescore scores again. Reused
# scores keep the commit that scored them: the release names it as the scoring
# commit, and this commit as the dataset-chain and build commit.
#
# Usage:
#   scripts/build_dataset.sh --bmrb-dir <snapshot> --xref-sources <dir> --out <dir> [options]
#
# Required:
#   --bmrb-dir DIR       the dated BMRB snapshot (bmr<ID>/bmr<ID>_3.str and
#                        BMRB_SNAPSHOT.json), e.g. data/raw/bmrb_entries_2026-11-11
#                        (default: $TRIZOD_BMRB_DIR)
#   --xref-sources DIR   the dated cross-reference sources of
#                        scripts/fetch_xref_sources.py, e.g.
#                        data/external/xref_sources/2026-11-13
#   --out DIR            the build folder: root/ (data root: links to the inputs,
#                        data/interim/scored, the caches tmp/), build/ (dataset
#                        chain and bundle), parquet-uncalibrated/ (both tables,
#                        no calibration), calibration/, parquet/ (the calibrated
#                        trizod_dataset.parquet), release/ (the deposit)
# Options:
#   --data-root DIR      checkout holding data/external/{chezod,chezod117},
#                        data/release (earlier test sets) and the calibration
#                        labels (default: $TRIZOD_DATA_ROOT, else this checkout)
#   --uniprot-source DIR the dated UniProt sequences of
#                        scripts/fetch_uniprot_sequences.py, passed to every
#                        Parquet build (default: <data root>/UNIPROT_SOURCE of
#                        trizod/dataset/release_info.py)
#   --xray-labels FILE   X-ray calibration labels; chains_filtered.parquet must lie
#                        next to it (default: <data root>/XRAY_LABELS of
#                        release_info.py)
#   --hetnoe-labels FILE hetNOE calibration labels (default: <data root>/
#                        HETNOE_LABELS of release_info.py)
#   --construct-caveats TSV, --ionic-drivers TSV
#                        known-issue inputs of finalize (else "not assessed")
#   --seed-cache DIR     a tmp/ of an earlier build: its POTENCI cache (keyed by
#                        sequence and conditions) is copied in to save time
#   --version V          bundle name (default: the dataset version in
#                        trizod/dataset/release_info.py)
#   --rescore            score again even when the scores carry a matching stamp
#   --allow-dirty        build from uncommitted code, and reuse scores of it (dry
#                        runs only: the commits are then recorded as -dirty)
#   --any-mmseqs         accept another MMseqs2 than 18-8cc5c (dry runs only)
#
# Requirements: uv; MMseqs2 18-8cc5c first on PATH (the release binary, e.g.
# tools/mmseqs-18-8cc5c/mmseqs/bin). Scoring the four tiers of an 18k-entry
# snapshot takes hours.
set -euo pipefail

CALLER="$PWD"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "build_dataset.sh: $*" >&2; exit 1; }
need_val() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }

BMRB="${TRIZOD_BMRB_DIR:-}"
XREF=""
UNIPROT=""
OUT=""
DATA="${TRIZOD_DATA_ROOT:-$CODE}"
XRAY=""
HETNOE=""
CAVEATS=""
IONIC=""
SEED_CACHE=""
VERSION=""
RESCORE=0
ALLOW_DIRTY=0
ANY_MMSEQS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bmrb-dir) need_val "$@"; BMRB="$2"; shift ;;
    --xref-sources) need_val "$@"; XREF="$2"; shift ;;
    --uniprot-source) need_val "$@"; UNIPROT="$2"; shift ;;
    --out) need_val "$@"; OUT="$2"; shift ;;
    --data-root) need_val "$@"; DATA="$2"; shift ;;
    --xray-labels) need_val "$@"; XRAY="$2"; shift ;;
    --hetnoe-labels) need_val "$@"; HETNOE="$2"; shift ;;
    --construct-caveats) need_val "$@"; CAVEATS="$2"; shift ;;
    --ionic-drivers) need_val "$@"; IONIC="$2"; shift ;;
    --seed-cache) need_val "$@"; SEED_CACHE="$2"; shift ;;
    --version) need_val "$@"; VERSION="$2"; shift ;;
    --rescore) RESCORE=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --any-mmseqs) ANY_MMSEQS=1 ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { print; next } { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done

[ -n "$BMRB" ] || die "--bmrb-dir (or TRIZOD_BMRB_DIR) is required: the dated snapshot"
[ -n "$XREF" ] || die "--xref-sources is required: the dated cross-reference sources"
[ -n "$OUT" ] || die "--out is required"
# paths are taken relative to the caller's directory: abs resolves a directory
# that must exist (and fails without one), absf makes a file path absolute
# without checking it (an empty one stays empty)
abs() { (cd "$CALLER" && cd "$1" 2>/dev/null && pwd); }
absf() { case "$1" in ""|/*) echo "$1" ;; *) echo "$CALLER/$1" ;; esac; }
BMRB="$(abs "$BMRB")" || die "no snapshot directory $BMRB"
XREF="$(abs "$XREF")" || die "no xref-source directory $XREF"
DATA="$(abs "$DATA")" || die "no data root $DATA"
XRAY="$(absf "$XRAY")"; HETNOE="$(absf "$HETNOE")"
CAVEATS="$(absf "$CAVEATS")"; IONIC="$(absf "$IONIC")"
SEED_CACHE="$(absf "$SEED_CACHE")"; OUT="$(absf "$OUT")"
cd "$CODE"
command -v uv >/dev/null || die "uv not found in PATH"
# The release's dated inputs under the data root (trizod.dataset.release_info:
# the UniProt sequences, the X-ray and hetNOE labels) and the first earlier test
# set finalize crosswalks (testset_crosswalk.default_set_specs) that is missing.
DATED="$(uv run -q python -c '
import sys
from pathlib import Path
from trizod.dataset import release_info as ri
from trizod.dataset import testset_crosswalk as cw
root = Path(sys.argv[1])
for p in (ri.UNIPROT_SOURCE, ri.XRAY_LABELS, ri.HETNOE_LABELS):
    print(root / p)
print(next((f for f in cw.local_files(cw.default_set_specs(root)) if not f.is_file()), ""))
' "$DATA")" || die "cannot read the release's dated inputs (above)"
{ read -r UNIPROT_DEFAULT; read -r XRAY_DEFAULT; read -r HETNOE_DEFAULT
  read -r MISSING_EARLIER || true; } <<< "$DATED"
if [ -z "$UNIPROT" ]; then
  [ -d "$UNIPROT_DEFAULT" ] || die "no UniProt sequences at $UNIPROT_DEFAULT: pass --uniprot-source DIR (a dated folder of scripts/fetch_uniprot_sequences.py)"
  UNIPROT="$UNIPROT_DEFAULT"
fi
UNIPROT="$(abs "$UNIPROT")" || die "no UniProt source directory $UNIPROT"
[ -f "$BMRB/BMRB_SNAPSHOT.json" ] || die "$BMRB has no BMRB_SNAPSHOT.json: not a dated snapshot"
[ -f "$XREF/MANIFEST.json" ] || die "$XREF has no MANIFEST.json"
[ -f "$UNIPROT/MANIFEST.json" ] || die "$UNIPROT has no MANIFEST.json: not a dated UniProt source"
XRAY="${XRAY:-$XRAY_DEFAULT}"
HETNOE="${HETNOE:-$HETNOE_DEFAULT}"
XRAY_CHAINS="$(dirname "$XRAY")/chains_filtered.parquet"  # label-time sequences
for f in "$XRAY" "$XRAY_CHAINS" "$HETNOE"; do
  [ -f "$f" ] || die "missing calibration labels: $f"
done
for d in chezod chezod117; do
  [ -d "$DATA/data/external/$d" ] || die "missing $DATA/data/external/$d (pass --data-root)"
done
[ -z "$MISSING_EARLIER" ] || die "missing $MISSING_EARLIER, an earlier test set (pass --data-root)"
for f in "$CAVEATS" "$IONIC"; do [ -z "$f" ] || [ -f "$f" ] || die "missing $f"; done

command -v mmseqs >/dev/null || die "mmseqs not found in PATH"
# the MMseqs2 on PATH, read once: fails unless it is the release build
if ! MMSEQS="$(uv run -q python -c '
import sys
from trizod.dataset import mmseqs as mm
v = mm.mmseqs_version()
print((v or "not runnable").splitlines()[0])
sys.exit(0 if v and mm.mmseqs_build(v) == mm.mmseqs_build(mm.RELEASE_MMSEQS) else 1)')"
then
  msg="mmseqs on PATH is $MMSEQS, not 18-8cc5c (the release's)"
  [ "$ANY_MMSEQS" = 1 ] && echo "WARNING: $msg" >&2 || die "$msg; --any-mmseqs for a dry run"
fi
if ! git -C "$CODE" rev-parse --verify -q HEAD >/dev/null 2>&1; then
  [ "$ALLOW_DIRTY" = 1 ] && echo "WARNING: $CODE is no git checkout: no commit is recorded" >&2 \
    || die "$CODE is no git checkout: a release is built from one commit"
elif [ -n "$(git -C "$CODE" status --porcelain)" ]; then
  [ "$ALLOW_DIRTY" = 1 ] && echo "WARNING: uncommitted changes: the commits are recorded as -dirty" >&2 \
    || die "uncommitted changes in $CODE: a release is built from one clean commit (--allow-dirty for a dry run)"
fi
[ -n "$VERSION" ] || VERSION="$(uv run -q python -c 'from trizod.dataset.release_info import DATASET_VERSION as v; print(v)')"

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
R="$OUT/root"
WD="$OUT/build"
U="$OUT/parquet-uncalibrated"
CAL="$OUT/calibration"
P="$OUT/parquet"
SCORED="$R/data/interim/scored"
TIERS=(unfiltered tolerant moderate strict)
mkdir -p "$R/data/raw" "$R/data/external" "$R/data/interim" "$R/tmp" "$U" "$P"
ln -sfn "$BMRB" "$R/data/raw/bmrb_entries"
for d in chezod chezod117; do ln -sfn "$DATA/data/external/$d" "$R/data/external/$d"; done
if [ -n "$SEED_CACHE" ] && [ -d "$SEED_CACHE/potenci" ] && [ ! -e "$R/tmp/potenci" ]; then
  cp -R "$SEED_CACHE/potenci" "$R/tmp/potenci"
fi

echo "code:     $(git -C "$CODE" log --oneline -1 2>/dev/null || echo 'no commit')"
echo "snapshot: $BMRB"
echo "uniprot:  $UNIPROT"
echo "mmseqs:   $MMSEQS"
echo "out:      $OUT"
T0=$(date +%s)
elapsed() { echo "$(( ($(date +%s) - T0) / 60 )) min"; }

# ---- 0. scoring: reuse only scores of this code and snapshot ----
score=1  # 0 once the existing scores pass the stamp check
CHECK_ARGS=(--scored-dir "$SCORED" --bmrb-dir "$BMRB")
[ "$ALLOW_DIRTY" = 1 ] || CHECK_ARGS+=(--require-clean)
if [ "$RESCORE" = 0 ] && [ -e "$SCORED" ]; then
  if uv run -q python -m trizod.dataset.scored check "${CHECK_ARGS[@]}"; then
    score=0
  else
    die "$SCORED holds scores this checkout cannot use (above); pass --rescore to score again"
  fi
fi
if [ "$score" = 1 ]; then
  rm -f "$SCORED/SCORED_BY.json"
  for t in "${TIERS[@]}"; do
    echo "== 0. score $t ($(elapsed))"
    mkdir -p "$SCORED/$t"
    uv run trizod --input-dir "$R/data/raw/bmrb_entries" --filter-defaults "$t" \
      --rereference-mode both --output-format json \
      --output-prefix "$SCORED/$t/scores" --cache-dir "$R/tmp"
  done
  uv run python -m trizod.dataset.scored write --scored-dir "$SCORED" --bmrb-dir "$BMRB"
else
  echo "== 0. scoring reused: $SCORED carries this code's stamp"
fi

# ---- 1. the dataset chain ----
echo "== 1. dataset chain ($(elapsed))"
uv run trizod dataset build --root "$R" --work-dir "$WD"
uv run trizod dataset test-set --root "$R" --work-dir "$WD"
uv run trizod dataset redundancy --root "$R" --work-dir "$WD" --leakage-rule either
uv run trizod dataset representatives --root "$R" --work-dir "$WD"
uv run trizod dataset package --version "$VERSION" --root "$R" --work-dir "$WD" --leakage-rule either
BUN="$WD/release_bundle/trizod-dataset-$VERSION"

PARQUET_ARGS=(--in-bundle "$BUN" --composition-csv "$WD/final_dataset/_composition_cache.csv"
  --pkl-dir "$R/tmp/bmrb_entries" --bmrb-dir "$BMRB" --xref-sources "$XREF"
  --uniprot-source "$UNIPROT" --root "$R")

# ---- 2. both Parquets, uncalibrated, side by side ----
echo "== 2. Parquets without calibration ($(elapsed))"
uv run --with pyarrow python scripts/build_parquet_dataset.py "${PARQUET_ARGS[@]}" \
  --out "$U/trizod_dataset.parquet" &
MAIN_PID=$!
uv run --with pyarrow python scripts/build_parquet_dataset.py "${PARQUET_ARGS[@]}" \
  --shifts-out "$U/trizod_shifts.parquet" &
SHIFTS_PID=$!
failed=""
wait "$MAIN_PID" || failed="the main table"
wait "$SHIFTS_PID" || failed="${failed:+$failed and }the shift table"
[ -z "$failed" ] || die "step 2: $failed failed (output above)"

# ---- 3. calibrate the cuts on it ----
# Every input is passed, so no TRIZOD_* variable of the caller selects another
# build. The replicate validation reads the deposited conditions from this
# snapshot (--bmrb-dir) through the paper scripts; the paper configuration's
# build variables are unset for it (they go together or not at all), and its
# scan caches go to this build's tmp/.
echo "== 3. threshold calibration ($(elapsed))"
env -u TRIZOD_BUILD_DIR -u TRIZOD_RELEASE_DIR -u TRIZOD_BUNDLE -u TRIZOD_REBUILD_LOG \
  TRIZOD_CACHE_DIR="$R/tmp" \
  uv run --extra figures --with pyarrow python \
  scripts/validation/threshold_calibration/framework/compute.py \
  --scored-dir "$SCORED" --build-dir "$WD" --bmrb-dir "$BMRB" \
  --release "$U/trizod_dataset.parquet" --shifts "$U/trizod_shifts.parquet" \
  --xray-labels "$XRAY" --xray-chains "$XRAY_CHAINS" --hetnoe-labels "$HETNOE" \
  --out "$CAL"

# ---- 4. the release Parquet, calibrated (the shift table of step 2 ships as
# it is: it holds no calibration) ----
echo "== 4. Parquet with calibration ($(elapsed))"
uv run --with pyarrow python scripts/build_parquet_dataset.py "${PARQUET_ARGS[@]}" \
  --calibration "$CAL" --out "$P/trizod_dataset.parquet"

# ---- 5. the deposit ----
echo "== 5. finalize ($(elapsed))"
FINALIZE_ARGS=(--parquet "$P/trizod_dataset.parquet" --shifts "$U/trizod_shifts.parquet"
  --bundle "$BUN" --bmrb-dir "$BMRB" --out "$OUT/release" --force
  --crosswalk-root "$DATA" --pkl-dir "$R/tmp/bmrb_entries"
  --calibration-input "$U/trizod_dataset.parquet" --xref-sources "$XREF")
[ -z "$CAVEATS" ] || FINALIZE_ARGS+=(--construct-caveats "$CAVEATS")
[ -z "$IONIC" ] || FINALIZE_ARGS+=(--ionic-drivers "$IONIC")
# python -m, not the `trizod` console script: the console script runs the
# project's own interpreter, which does not see the --with overlay.
uv run --with pyarrow python -m trizod.dataset.finalize "${FINALIZE_ARGS[@]}"

echo "== done after $(elapsed): deposit in $OUT/release (nothing uploaded)"
