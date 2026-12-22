"""Create or update the Zenodo draft of a TriZOD release through the Zenodo REST API.

It never publishes: publishing stays a deliberate click on the draft page.

The token is read from the macOS keychain (service ``zenodo-token``), else from
$ZENODO_TOKEN, and is never printed. Create it at zenodo.org > Applications >
Personal access tokens with the scopes deposit:write and deposit:actions, then store it:

    security add-generic-password -a "$USER" -s zenodo-token -w

(the command prompts for the token, so it never lands in the shell history).

The files are the output folder of ``trizod dataset finalize``, uploaded as they
are; the record metadata comes from the repository's ``.zenodo.json``
(``--metadata`` to use another file); a person's affiliations, joined with
"; " there, become one entry per institution. The record page opens on
README.md (the draft's default preview). Every file is checked, against the
folder's SHA256SUMS and the metadata's version, before anything on Zenodo
changes.

A new version goes in two rounds, because the deposit names its version DOI
(LICENSE.md, croissant.json, MANIFEST.json): ``new-version`` reserves the DOI;
write it into ``CITATION.cff`` (in place of ``RESERVE-AT-DRAFT``) and set
``date-released`` there on publication; re-run ``trizod dataset finalize``;
then ``fill`` the draft with the new folder.

The code has a record of its own, a software record, made by ``new-record`` from
``zenodo_software.json`` next to this script and a source archive of the code tag
(``git archive``). ``new-record`` has no default metadata: ``.zenodo.json``
describes the dataset, whose records are versions of one concept.

Usage:
    # new version of the latest published record: metadata, then all files
    uv run --with requests python scripts/release/zenodo_draft.py new-version \\
        --record <latest record id> --files <release folder> --dry-run
    # fill an existing draft: metadata, then replace all its files (or --metadata-only)
    uv run --with requests python scripts/release/zenodo_draft.py fill \\
        --draft <deposition id> --files <release folder> [--metadata-only]
    # replace some files in an existing draft
    uv run --with requests python scripts/release/zenodo_draft.py replace-files \\
        --draft <deposition id> <release folder>/README.md ...
    # a record of its own (the code's software record): metadata, then the files
    git archive --format=zip --prefix=trizod-<version>/ -o trizod-v<version>.zip v<version>
    uv run --with requests python scripts/release/zenodo_draft.py new-record \\
        --metadata scripts/release/zenodo_software.json \\
        --tag-url https://github.com/MarkusHaak/trizod/tree/v<version> \\
        trizod-v<version>.zip --dry-run
    # show a draft's state (metadata summary, files, reserved DOI)
    uv run --with requests python scripts/release/zenodo_draft.py show --draft <deposition id>
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

API = "https://zenodo.org/api"

# Keys of zenodo.json the legacy deposit API accepts in "metadata".
METADATA_KEYS = (
    "title",
    "description",
    "version",
    "creators",
    "keywords",
    "license",
    "upload_type",
    "related_identifiers",
    "notes",
    "communities",
    "contributors",
    "language",
)
#: The record metadata: the repository's GitHub-Zenodo file.
METADATA = Path(__file__).resolve().parents[2] / ".zenodo.json"
#: The file the record page opens with (the upload form's "default preview").
DEFAULT_PREVIEW = "README.md"
#: The records API (InvenioRDM) serialisation; the legacy deposit API has no
#: default preview.
RDM_JSON = "application/vnd.inveniordm.v1+json"


def _token() -> str:
    """The Zenodo token: the keychain's, else $ZENODO_TOKEN; stops without one."""
    # The keychain wins: a ZENODO_TOKEN left in the shell profile for another
    # project may lack the rights on this record (it answered 403).
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", "zenodo-token", "-w"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    tok = os.environ.get("ZENODO_TOKEN")
    if tok:
        return tok.strip()
    sys.exit(
        "No Zenodo token: store one with "
        '`security add-generic-password -a "$USER" -s zenodo-token -w` '
        "or set ZENODO_TOKEN."
    )


def _session():
    """A requests session that sends the token (requests is imported here: the
    tests and --dry-run need no network library)."""
    import requests

    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {_token()}"
    return s


def _check(r, what: str):
    """The JSON of response ``r`` (empty: {}); stops on an HTTP error."""
    if not r.ok:
        sys.exit(f"{what} failed: HTTP {r.status_code} {r.text[:500]}")
    return r.json() if r.content else {}


def _call(send, what: str, tries: int = 7):
    """send() -> response; retried on connection errors and HTTP 5xx (Zenodo overload)."""
    import requests

    err = ""
    for i in range(tries):
        try:
            r = send()
        except requests.RequestException as e:
            err = f"{type(e).__name__}: {e}"[:200]
        else:
            if r.status_code < 500:
                return _check(r, what)
            err = f"HTTP {r.status_code}"
        if i < tries - 1:
            wait = min(120, 10 * 2**i)
            print(f"  {what}: {err}; retry in {wait} s", flush=True)
            time.sleep(wait)
    sys.exit(f"{what} failed after {tries} tries: {err}")


def _digest(path: Path, algorithm: str) -> str:
    """The hex digest of the file at ``path``."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, algorithm).hexdigest()


def _read_deposition(s, draft_id: int) -> dict:
    """The deposition ``draft_id`` as the legacy deposit API shows it."""
    return _call(lambda: s.get(f"{API}/deposit/depositions/{draft_id}"), "read draft")


def _require_files(paths: list[Path]) -> None:
    """Stop before anything on Zenodo changes if a path is not a file."""
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        sys.exit(
            f"not a file: {missing}. Nothing was changed on Zenodo. Pass each path "
            "as its own argument (zsh does not split an unquoted $VAR)."
        )


def release_files(folder: Path, version: str | None) -> list[Path]:
    """The files of a finalized deposit: ``SHA256SUMS`` and what it lists, each
    with its hash, nothing else in the folder, and the release being ``version``
    (``croissant.json``)."""
    on_disk = {p.name: p for p in folder.iterdir()} if folder.is_dir() else {}
    if not on_disk:
        sys.exit(f"{folder} holds no files; nothing was changed on Zenodo")
    if "SHA256SUMS" not in on_disk:
        sys.exit(f"{folder} holds no SHA256SUMS; nothing was changed on Zenodo")
    sums, problems = {}, []
    lines = on_disk["SHA256SUMS"].read_text().splitlines()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue  # a blank line lists no file
        sha, sep, name = line.partition("  ")
        if not sep:
            problems.append(f"SHA256SUMS line {i} is not '<sha256>  <name>': {line!r}")
            continue
        sums[name] = sha
    problems += [
        f"not in SHA256SUMS: {n}" for n in on_disk.keys() - {"SHA256SUMS", *sums}
    ]
    for name, sha in sums.items():
        p = on_disk.get(name)
        if p is None:
            problems.append(f"missing: {name}")
        elif _digest(p, "sha256") != sha:
            problems.append(f"another SHA-256 than in SHA256SUMS: {name}")
    if not problems and "croissant.json" not in on_disk:
        problems.append("no croissant.json, whose version the release must match")
    if not problems:
        released = json.loads(on_disk["croissant.json"].read_text()).get("version")
        if released != version:
            problems.append(f"release {released}, but the metadata say {version}")
    if problems:
        sys.exit(f"{folder}: {sorted(problems)}. Nothing was changed on Zenodo.")
    return [on_disk[n] for n in sorted(on_disk)]


def split_affiliations(creators: list[dict]) -> list[dict]:
    """``creators`` (records API) with one affiliation entry per institution.

    ``.zenodo.json`` joins a person's affiliations with "; ", because the legacy
    deposit API takes one string. A record that lists each institution on its
    own numbers it once for all its authors, as the paper does. Entries with an
    ``id`` (a ROR identifier) are kept as they are; repeats are dropped."""
    out = []
    for c in creators:
        if "affiliations" not in c:
            out.append(c)
            continue
        affs = []
        for a in c["affiliations"]:
            if "id" in a or "name" not in a:
                parts = [a]
            else:
                parts = [{"name": n.strip()} for n in a["name"].split(";") if n.strip()]
            for x in parts:
                if x not in affs:
                    affs.append(x)
        out.append({**c, "affiliations": affs})
    return out


def finish_record_draft(s, draft_id: int, preview: str | None = None) -> None:
    """Set what only the records API sets: one affiliation entry per institution
    (:func:`split_affiliations`) and, with ``preview``, the file the record page
    opens on.

    Its PUT replaces the whole draft, so it sends back what it read, the licence
    by its id only (the API refuses the ``icon`` it returns)."""
    rdm = {"Accept": RDM_JSON, "Content-Type": "application/json"}
    url = f"{API}/records/{draft_id}/draft"
    d = _call(lambda: s.get(url, headers=rdm), "read draft (records API)")
    if d.get("is_published"):
        sys.exit("that record is published; change it in a new version")
    md = dict(d["metadata"])
    md["rights"] = [
        {"id": r["id"]} if "id" in r else {k: v for k, v in r.items() if k != "icon"}
        for r in md.get("rights", [])
    ]
    if "creators" in md:
        md["creators"] = split_affiliations(md["creators"])
    body = {k: d[k] for k in ("access", "pids", "custom_fields") if k in d}
    body["metadata"] = md
    if preview:
        body["files"] = {"enabled": True, "default_preview": preview}
    else:
        files = d.get("files") or {"enabled": True}
        body["files"] = {
            k: files[k] for k in ("enabled", "default_preview") if k in files
        }
    got = _call(
        lambda: s.put(url, headers=rdm, data=json.dumps(body)),
        "update draft (records API)",
    )
    if got.get("errors"):
        sys.exit(f"update draft (records API): Zenodo reports {got['errors']}")
    print("  affiliations: one entry per institution")
    if preview:
        print(f"  default preview: {preview}")


def set_default_preview(s, draft_id: int, name: str = DEFAULT_PREVIEW) -> None:
    """Open the record page on ``name`` (:func:`finish_record_draft`)."""
    finish_record_draft(s, draft_id, preview=name)


def load_metadata(meta_path: Path, tag_url: str | None) -> dict:
    """The deposit metadata from ``meta_path`` (a ``.zenodo.json``): its
    ``METADATA_KEYS``, today's date, a DOI to reserve and, with ``tag_url``,
    the code tag as a related identifier."""
    z = json.loads(Path(meta_path).read_text())
    md = {k: z[k] for k in METADATA_KEYS if k in z}
    md["publication_date"] = datetime.date.today().isoformat()
    md["prereserve_doi"] = True
    if tag_url:
        rel = md.setdefault("related_identifiers", [])
        if not any(r.get("identifier") == tag_url for r in rel):
            rel.append(
                {
                    "identifier": tag_url,
                    "relation": "isSupplementTo",
                    "scheme": "url",
                    "resource_type": "software",
                }
            )
    return md


def show(s, draft: int) -> dict:
    """Print a draft's state, metadata summary and files; return it."""
    d = _read_deposition(s, draft)
    md = d.get("metadata", {})
    pre = md.get("prereserve_doi", {})
    print(f"draft {d['id']}: state {d.get('state')}, submitted {d.get('submitted')}")
    print(f"  title:   {md.get('title')}")
    print(f"  version: {md.get('version')}  licence: {md.get('license')}")
    print(f"  creators: {[c.get('name') for c in md.get('creators', [])]}")
    print(f"  reserved DOI: {pre.get('doi') if isinstance(pre, dict) else pre}")
    print(
        f"  files ({len(d.get('files', []))}): {[f['filename'] for f in d.get('files', [])]}"
    )
    print(f"  edit page: https://zenodo.org/uploads/{d['id']}")
    return d


def upload(s, draft: dict, paths: list[Path], dry: bool) -> None:
    """Upload ``paths`` into the draft's bucket, each checked by its MD5."""
    bucket = draft["links"]["bucket"]
    for p in paths:
        size = p.stat().st_size
        print(f"  upload {p.name} ({size / 1e6:.1f} MB)", flush=True)
        if dry:
            continue

        def send(p=p):
            with p.open("rb") as fh:
                return s.put(f"{bucket}/{p.name}", data=fh)

        got = _call(send, f"upload {p.name}")
        want = _digest(p, "md5")
        if got.get("checksum", "").split(":")[-1] != want:
            sys.exit(
                f"checksum mismatch for {p.name}: {got.get('checksum')} vs md5:{want}"
            )


def _summary(md: dict) -> str:
    """One line on the deposit metadata ``md``."""
    return (
        f"  metadata: {md['title']!r}, version {md.get('version')}, "
        f"{len(md.get('creators', []))} creators, licence {md.get('license')}"
    )


def new_record(
    s, paths: list[Path], meta: Path, tag_url: str | None, dry: bool
) -> str | None:
    """Create a record of its own (its own concept DOI, not a version of another)
    from ``meta`` with ``paths`` as its files, as a draft; return its DOI."""
    _require_files(paths)
    md = load_metadata(meta, tag_url)
    print(f"new record: {len(paths)} file{'' if len(paths) == 1 else 's'}")
    print(f"{_summary(md)}, type {md.get('upload_type')}")
    if dry:
        upload(s, {"links": {"bucket": "<bucket>"}}, paths, dry=True)
        print("dry run: nothing sent")
        return None
    draft = _call(
        lambda: s.post(f"{API}/deposit/depositions", json={"metadata": md}),
        "new record",
    )
    upload(s, draft, paths, False)
    doi = reserve_doi(s, draft["id"])
    show(s, draft["id"])
    print("Draft saved, NOT published. Review it on the edit page, then publish there.")
    return doi


def new_version(
    s, record: int, files_dir: Path, tag_url: str | None, dry: bool, meta: Path
):
    """Create a new version draft of ``record`` and :func:`fill` it."""
    md = load_metadata(meta, tag_url)
    paths = release_files(files_dir, md.get("version"))
    print(f"new version of record {record}: {len(paths)} files from {files_dir}")
    print(_summary(md))
    if dry:
        upload(s, {"links": {"bucket": "<bucket>"}}, paths, dry=True)
        print("dry run: nothing sent")
        return
    # The records API creates the version (the legacy newversion action answers 403
    # for a token without deposit:actions); the legacy deposit API fills it.
    r = _call(lambda: s.post(f"{API}/records/{record}/versions"), "new version")
    fill(s, int(r["id"]), files_dir, tag_url, upload_files=True, meta=meta)


def fill(
    s,
    draft_id: int,
    files_dir: Path,
    tag_url: str | None,
    upload_files: bool,
    meta: Path = METADATA,
):
    """Set the draft's metadata from ``meta``; with upload_files, replace all its
    files. Ends in the records API: one affiliation entry per institution, and
    the record page opens on README.md when the draft has one."""
    md = load_metadata(meta, tag_url)
    paths = release_files(files_dir, md.get("version")) if upload_files else []
    draft = _read_deposition(s, draft_id)
    if draft.get("submitted"):
        sys.exit("that deposition is published; files can only change in a new version")
    if isinstance(draft["metadata"].get("prereserve_doi"), dict):
        md.pop("prereserve_doi")  # already reserved; keep that DOI
    draft = _call(
        lambda: s.put(draft["links"]["self"], json={"metadata": md}), "set metadata"
    )
    if upload_files:
        for f in draft.get("files", []):
            _call(lambda f=f: s.delete(f["links"]["self"]), f"delete {f['filename']}")
        upload(s, draft, paths, False)
    reserve_doi(s, draft_id)
    has_readme = DEFAULT_PREVIEW in _filenames(show(s, draft["id"]))
    finish_record_draft(s, draft_id, DEFAULT_PREVIEW if has_readme else None)
    print("Draft saved, NOT published. Review it on the edit page, then publish there.")


def _filenames(deposition: dict) -> set[str]:
    """The names of a deposition's files."""
    return {f["filename"] for f in deposition.get("files", [])}


def reserve_doi(s, draft_id: int) -> str:
    """Reserve the draft's DOI in the records API ("Get a DOI now!" on the upload page).

    The legacy view reports a ``prereserve_doi`` that the records API has not reserved;
    without this step the upload form still says "No, I need one"."""
    rdm = {"Accept": RDM_JSON}
    d = _call(
        lambda: s.get(f"{API}/records/{draft_id}/draft", headers=rdm), "read pids"
    )
    doi = (d.get("pids") or {}).get("doi", {}).get("identifier")
    if not doi:
        d = _call(
            lambda: s.post(f"{API}/records/{draft_id}/draft/pids/doi", headers=rdm),
            "reserve DOI",
        )
        doi = d["pids"]["doi"]["identifier"]
    print(f"  DOI reserved in the records API: {doi}")
    return doi


def replace_files(s, draft_id: int, paths: list[Path], dry: bool):
    """Replace the draft's files named like ``paths`` with them (and keep
    README.md the default preview)."""
    _require_files(paths)
    d = _read_deposition(s, draft_id)
    if d.get("submitted"):
        sys.exit("that deposition is published; files can only change in a new version")
    names = {p.name for p in paths}
    for f in d.get("files", []):
        if f["filename"] in names:
            print(f"  delete {f['filename']}")
            if not dry:
                _call(
                    lambda f=f: s.delete(f["links"]["self"]), f"delete {f['filename']}"
                )
    upload(s, d, paths, dry)
    if not dry:
        on_draft = _filenames(show(s, draft_id))
        if DEFAULT_PREVIEW in names and DEFAULT_PREVIEW in on_draft:
            set_default_preview(s, draft_id)


def main(argv=None):
    """Run one subcommand (module docstring: usage)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    new_cmd = sub.add_parser("new-version")
    new_cmd.add_argument("--record", type=int, required=True)
    new_cmd.add_argument("--files", type=Path, required=True)
    new_cmd.add_argument("--tag-url", default=None)
    new_cmd.add_argument("--dry-run", action="store_true")
    new_cmd.add_argument("--metadata", type=Path, default=METADATA)
    # no default metadata: .zenodo.json describes the dataset, whose records are versions
    record_cmd = sub.add_parser("new-record")
    record_cmd.add_argument("--metadata", type=Path, required=True)
    record_cmd.add_argument("paths", type=Path, nargs="+")
    record_cmd.add_argument("--tag-url", default=None)
    record_cmd.add_argument("--dry-run", action="store_true")
    replace_cmd = sub.add_parser("replace-files")
    replace_cmd.add_argument("--draft", type=int, required=True)
    replace_cmd.add_argument("paths", type=Path, nargs="+")
    replace_cmd.add_argument("--dry-run", action="store_true")
    show_cmd = sub.add_parser("show")
    show_cmd.add_argument("--draft", type=int, required=True)
    fill_cmd = sub.add_parser("fill")
    fill_cmd.add_argument("--draft", type=int, required=True)
    fill_cmd.add_argument("--files", type=Path, required=True)
    fill_cmd.add_argument("--tag-url", default=None)
    fill_cmd.add_argument("--metadata-only", action="store_true")
    fill_cmd.add_argument("--metadata", type=Path, default=METADATA)
    args = ap.parse_args(argv)
    if args.cmd == "new-version" and args.dry_run:
        new_version(
            None, args.record, args.files, args.tag_url, dry=True, meta=args.metadata
        )
        return
    if args.cmd == "new-record" and args.dry_run:
        new_record(None, args.paths, args.metadata, args.tag_url, dry=True)
        return
    s = _session()
    if args.cmd == "new-record":
        new_record(s, args.paths, args.metadata, args.tag_url, dry=False)
    elif args.cmd == "new-version":
        new_version(
            s, args.record, args.files, args.tag_url, dry=False, meta=args.metadata
        )
    elif args.cmd == "fill":
        fill(
            s,
            args.draft,
            args.files,
            args.tag_url,
            not args.metadata_only,
            meta=args.metadata,
        )
    elif args.cmd == "replace-files":
        replace_files(s, args.draft, args.paths, args.dry_run)
    else:
        show(s, args.draft)


if __name__ == "__main__":
    main()
