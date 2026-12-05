r"""Word counts per main-text section of the TriZOD draft, with the number macros expanded.

Usage: python scripts/manuscript/wordcount.py <manuscript-draft dir> <scratch output dir>
Prints JSON per section; writes the expanded section files and counts.json to the output dir.
Requires texcount (TeX Live) on PATH.

Counted: Abstract, Introduction, Results, Discussion, Methods, end matter, and the legend
(the ``\caption{}``) of every display item that ``Article.tex`` inputs -- ``sections/fig<n>.tex``
and ``sections/table<n>.tex`` (Figs. 1-5 and Table 1 in the story-blueprint draft). The JSON
ends with a ``Totals`` entry: the NCS main text (Introduction + Results + Discussion) with and
without headings (texcount and whitespace split), and the summed legend words.

texcount sees \nChainsScored{} as a macro and skips it; the rendered text has a number there.
So each section is pre-processed: macros -> their values (from every numbers*.tex file that
``Article.tex`` inputs), draft markers resolved
(\provisional/\ownerdraft -> their text; \authornote/\needsnumber/\placeholder -> removed
and counted separately), then texcount runs on the result.
"""

import json
import pathlib
import re
import subprocess
import sys

#: Draft markers whose content is not main text: removed, and their words counted apart.
REMOVED_MARKERS = ("authornote", "needsnumber", "placeholder")


def read_macros(D: pathlib.Path) -> dict[str, str]:
    """Plain-text value of every ``\\newcommand`` in the number files ``Article.tex``
    inputs (thousands separators, minus signs and TeX commands removed)."""
    macros = {}
    # every number file Article.tex inputs (numbers/numbers.tex, numbers/numbers_threshold.tex,
    # ...); publication/tools/docstats.py copies them flat next to Article.tex
    article = (D / "Article.tex").read_text()
    number_files = []
    for f in re.findall(
        r"^[^%\n]*\\input\{([^}]*numbers[^}]*)\}", article, re.MULTILINE
    ):
        f = f if f.endswith(".tex") else f + ".tex"
        number_files.append(D / f if (D / f).exists() else D / pathlib.Path(f).name)
    if not number_files:
        raise SystemExit(f"{D / 'Article.tex'} inputs no numbers*.tex file")
    for numbers in number_files:
        for line in numbers.read_text().splitlines():
            m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*(%.*)?$", line)
            if m:
                v = m.group(2)
                v = v.replace("{,}", ",").replace("\\ensuremath{-}", "-")
                v = re.sub(r"\\[A-Za-z]+\s*", "", v).replace("{", "").replace("}", "")
                if "%" in v and "\\%" not in v:
                    v = v.replace("%", "\\%")
                macros[m.group(1)] = v
    return macros


def strip_comments(t):
    """``t`` without TeX comments; ``%TC`` lines (texcount instructions) stay."""
    return "\n".join(
        re.sub(r"(?<!\\)%.*", "", l) if not l.lstrip().startswith("%TC") else l
        for l in t.splitlines()
    )


def arg_span(t, i):
    """t[i] == '{' ; return index after the matching brace."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{" and t[j - 1] != "\\":
            depth += 1
        elif t[j] == "}" and t[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced")


def process(t, removed, macros):
    """``t`` as texcount should see it: the REMOVED_MARKERS cut out (their content goes to
    ``removed[cmd]``), ``\\ownerdraft`` and ``\\provisional`` replaced by their text and
    the number macros by their values."""
    # remove markers whose content is not main text
    for cmd in REMOVED_MARKERS:
        while True:
            m = re.search(r"\\" + cmd + r"\s*\{", t)
            if not m:
                break
            e = arg_span(t, m.end() - 1)
            removed[cmd].append(t[m.end() : e - 1])
            t = t[: m.start()] + t[e:]
    # \ownerdraft{XX}{text} -> text
    while True:
        m = re.search(r"\\ownerdraft\s*\{[^{}]*\}\s*\{", t)
        if not m:
            break
        e = arg_span(t, m.end() - 1)
        t = t[: m.start()] + t[m.end() : e - 1] + t[e:]
    # \provisional{x} -> x
    while True:
        m = re.search(r"\\provisional\s*\{", t)
        if not m:
            break
        e = arg_span(t, m.end() - 1)
        t = t[: m.start()] + t[m.end() : e - 1] + t[e:]

    # number macros
    def rep(m):
        name = m.group(1)
        return macros[name] if name in macros else m.group(0)

    return re.sub(r"\\([A-Za-z]+)(\{\})?", rep, t)


def texcount(path):
    """texcount's word and math counts of the file ``path`` (0 for a count it omits)."""
    full = subprocess.run(
        ["texcount", "-utf8", str(path)], capture_output=True, text=True, check=False
    ).stdout

    def g(k):
        m = re.search(k + r":\s*(\d+)", full)
        return int(m.group(1)) if m else 0

    return {
        "text": g("Words in text"),
        "headers": g("Words in headers"),
        "captions": g("Words outside text \\(captions, etc.\\)"),
        "math_inline": g("Number of math inlines"),
        "math_display": g("Number of math displayed"),
    }


def sections(D: pathlib.Path) -> dict[str, str]:
    """The counted parts of the draft ``D`` (comments stripped), in the order of the JSON."""
    sec = D / "sections"
    front = strip_comments((sec / "front.tex").read_text())
    abstract = front[
        front.index("\\begin{abstract}") + len("\\begin{abstract}") : front.index(
            "\\end{abstract}"
        )
    ]
    intro = front[front.index("\\end{abstract}") + len("\\end{abstract}") :]
    intro = intro.replace("\\ifdefined\\afterabstract\\afterabstract\\fi", "")
    parts = {
        "Abstract": abstract,
        "Introduction": intro,
        "Results": strip_comments((sec / "results_a.tex").read_text())
        + "\n"
        + strip_comments((sec / "results_b.tex").read_text()),
        "Discussion": strip_comments((sec / "discussion.tex").read_text()),
        # filled below; the key holds its place before the legends
        "Methods (M1-M11, statistics, LLM statement)": "",
    }
    # every display item Article.tex inputs: figures, then tables, by number
    inputs = re.findall(
        r"\\input\{sections/((?:fig|table)\d+)(?:\.tex)?\}",
        strip_comments((D / "Article.tex").read_text()),
    )
    display = sorted(
        dict.fromkeys(inputs),
        key=lambda n: (n.startswith("table"), int(re.sub(r"\D", "", n))),
    )
    for n in display:
        label = f"Fig. {n[3:]}" if n.startswith("fig") else f"Table {n[5:]}"
        parts[f"{label} legend"] = strip_comments((sec / f"{n}.tex").read_text())
    mb = strip_comments((sec / "methods_b.tex").read_text())
    cut = mb.index("\\section*{Data availability}")
    parts["Methods (M1-M11, statistics, LLM statement)"] = (
        strip_comments((sec / "methods_a.tex").read_text()) + "\n" + mb[:cut]
    )
    parts["End matter (availability, acknowledgements, contributions, interests)"] = mb[
        cut:
    ]
    return parts


def caption_only(t):
    """The body of the first ``\\caption{}`` in ``t``."""
    m = re.search(r"\\caption\s*\{", t)
    e = arg_span(t, m.end() - 1)
    return t[m.end() : e - 1]


def plainwords(s):
    """Words inside removed markers (rough, whitespace split after stripping TeX)."""
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = re.sub(r"[{}$~\\]", " ", s)
    return len(s.split())


def count(parts: dict[str, str], macros: dict[str, str], OUT: pathlib.Path) -> dict:
    """Counts per part, each part's processed text written to ``OUT``, and the totals."""
    res = {}
    for name, t in parts.items():
        if name.endswith(" legend"):
            t = caption_only(t)
        removed = {cmd: [] for cmd in REMOVED_MARKERS}
        pt = process(t, removed, macros)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        f = OUT / f"{slug}.tex"
        f.write_text(pt)
        c = texcount(f)
        c["removed_authornote_words"] = sum(
            plainwords(x) for x in removed["authornote"]
        )
        c["removed_needsnumber"] = len(removed["needsnumber"])
        c["removed_placeholder_words"] = sum(
            plainwords(x) for x in removed["placeholder"]
        )
        c["n_authornote"] = len(removed["authornote"])
        c["n_placeholder"] = len(removed["placeholder"])
        # simple whitespace count of the de-TeXed prose as a cross-check
        s = re.sub(r"\\(citep|citet|cite|ref|label|eqref)\s*\{[^}]*\}", " ", pt)
        s = re.sub(r"\\(sub)*section\*?\s*\{([^}]*)\}", r" ", s)
        s = re.sub(r"\$[^$]*\$", " X ", s)
        s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
        s = re.sub(r"[{}~\\]", " ", s)
        c["split_words"] = len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])
        res[name] = c
    main_text = ("Introduction", "Results", "Discussion")
    leg = [k for k in res if k.endswith(" legend")]
    res["Totals"] = {
        "main_text_texcount": sum(res[k]["text"] for k in main_text),
        "main_text_headers": sum(res[k]["headers"] for k in main_text),
        "main_text_texcount_with_headings": sum(
            res[k]["text"] + res[k]["headers"] for k in main_text
        ),
        "main_text_split": sum(res[k]["split_words"] for k in main_text),
        "legends_counted": leg,
        # texcount puts a \caption{} body under "captions" (words outside text)
        "legends_texcount": sum(res[k]["text"] + res[k]["captions"] for k in leg),
        "legends_split": sum(res[k]["split_words"] for k in leg),
    }
    return res


def main() -> None:
    D = pathlib.Path(sys.argv[1])
    OUT = pathlib.Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    macros = read_macros(D)
    res = count(sections(D), macros, OUT)
    print(json.dumps(res, indent=1))
    (OUT / "counts.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
