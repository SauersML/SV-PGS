"""The ASHG 2026 science poster as a PowerPoint file, built on the lab's poster template (48 x 36 in): the accepted
abstract's title and authors, the simulation study's gallery figures (sim_gallery.py) with the numbers they show, and
the All of Us results once they are drawn.

    uv run --with matplotlib python docs/poster/ashg2026/sim_gallery.py     # figures/gallery and its numbers.json
    uv run --no-project --with defusedxml --with lxml --with pillow --with qrcode python docs/poster/ashg2026/build_pptx.py \
        template.pptx output.pptx docs/poster/ashg2026/figures clean.py

clean.py is any script that deletes the parts of an unpacked deck, given as a folder, that no slide refers to. Render the
output to PDF (soffice --headless --convert-to pdf) to inspect it.

The template is read from outside the repository and nothing of it is committed: its own content (another study's All
of Us results) must not enter this public repository. Its header, University of Minnesota wordmark and section bars are
kept; every text box and figure is new, set on one grid (three columns between margins at the header's left edge) in
Arial, the gallery's face, with the gallery's Okabe-Ito colours naming the two methods. The author line and
affiliations come from authors.local beside this file, untracked, so no personal name is committed.

Every simulation number in the text is read from figures/gallery/numbers.json, which sim_gallery.py writes from the
values its figures draw. The All of Us section shows figures/aou_*.png in name order (else aou_results.py's
fig_aou_effects.png and fig_aou_diseases.png), each with the first line of its .txt namesake, if any, as its picture's
description and above that file's other lines as bullets; git ignores these files, so All of Us results stay local until
they are released. Without them the section holds a dashed placeholder. The section's bullets state the matched tests
in aou_numbers.json (its "matched" rows), which is also git-ignored.
"""

from __future__ import annotations

import functools
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "ASHG draft.PH.pptx"
OUTPUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Downloads" / "ASHG SV-PGS poster.pptx"
FIGURES = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "figures"
GALLERY = FIGURES / "gallery"
IMPUTATION = FIGURES / "imputation"
CLEAN = Path(sys.argv[4]) if len(sys.argv) > 4 else None
"""The script that takes an unpacked deck's folder and deletes the parts no slide refers to."""
EMU = 914400

# ------------------------------------------------------------------ the grid, type and colours (inches, points)

MARGIN = 0.84
"""Left and right page margins: the header band's left edge."""
TOP, BOTTOM = 5.95, 35.45
"""The columns run from just under the header to the bottom margin."""
GUTTER = 0.8
LEFT, RIGHT = 11.4, 11.4
"""The outer columns' widths; the middle column, the simulation's results, takes the rest of the 48 in page."""
MIDDLE = 48 - 2 * MARGIN - 2 * GUTTER - LEFT - RIGHT
COLUMNS = ((MARGIN, LEFT), (MARGIN + LEFT + GUTTER, MIDDLE), (48 - MARGIN - RIGHT, RIGHT))
"""Each column's left edge and width."""
INSET = 0.3
"""Text sits this far inside its column, under the section bars' labels."""
BAR, BAR_SIZE = 1.25, 68
BODY, HEADLINE, GLOSS, REFERENCE, PENDING = 56, 60, 56, 36, 50
LINE_PITCH = 1.066
"""Line pitch per point of type at 90% line spacing, measured on the LibreOffice render."""
SHIFTED_PITCH = 0.25
"""Extra pitch per point of type on a line with a subscript or superscript."""
BULLET_INDENT = 0.42
AFTER = 14
"""Points of space after a bullet."""
GAPS = {"bar": 0.25, "block": 0.2, "section": 0.4}
"""Space under a section bar, between blocks of a section, and above the next bar (before the column is justified)."""
JUSTIFY_LIMIT = 2.0
"""The most extra space a section break takes when a column is spread to the bottom margin."""

INK, GREY, TEAL = "000000", "6E6E6E", "1482A5"
BLUE, VERMILLION = "0072B2", "D55E00"
"""sim_gallery.py's SV-PGS and LDpred2-auto colours; the bullets take the section bars' teal."""
SKY = "56B4E9"
COLOURS = {"blue": BLUE, "vermillion": VERMILLION, "grey": GREY, "sky": SKY}

# ------------------------------------------------------------------ the copy

TITLE = ["Enabling Polygenic Prediction from Structural", "Variants in the NIH All of Us Multi-Ancestry Biobank"]
REFERENCES = [
    "Byrska-Bishop 2022 Cell",
    "All of Us 2019 N Engl J Med",
    "Rubinacci 2023 Nat Genet",
    "Privé 2020 Bioinformatics",
]
"""Each reference's key, numbered in superscript in the order the text first cites them (``cite``): the SVs per genome
and the 1000 Genomes panel, All of Us, GLIMPSE2 and LDpred2. Figures carry no citations."""
REFERENCE_TEXT = {
    "Byrska-Bishop 2022 Cell": "Byrska-Bishop M et al. Cell 2022.",
    "All of Us 2019 N Engl J Med": "All of Us Research Program Investigators. N Engl J Med 2019.",
    "Rubinacci 2023 Nat Genet": "Rubinacci S et al. Nat Genet 2023.",
    "Privé 2020 Bioinformatics": "Privé F et al. Bioinformatics 2020.",
}
"""Each reference as the References section prints it: first author, journal and year, each checked against the
journal (Cell 185:3426; N Engl J Med 381:668; Nat Genet 55:1088; Bioinformatics 36:5424). Titles would take the
section past the Discussion's height at any size from REFERENCE up."""
SUPERSCRIPT = dict(zip(range(1, 10), "¹²³⁴⁵⁶⁷⁸⁹"))
DESIGN_SHARES = (0.0, 0.05, 0.2)
"""The shares of causal variants that are SVs over benchmarks/power/grid.py's POINTS, which
tests/test_poster_simulation.py checks against the grid."""


def cite(reference: str) -> str:
    """The superscript number of ``reference`` in REFERENCES."""
    return SUPERSCRIPT[REFERENCES.index(reference) + 1]


def listed(values: list[str]) -> str:
    """"a, b or c": the values a setting takes."""
    return f"{', '.join(values[:-1])} or {values[-1]}" if len(values) > 1 else values[0]
PLACEHOLDERS = [
    ("Change in test r² with SVs", "Held-out people"),
]


def marked(text: str) -> list[tuple[str, str]]:
    """Runs of ``text``: **bold**, {{words|colour}} bold in a figure colour (a genotype source named as its bars are
    drawn), each method's name, and the program's name *All of Us* in italics, as its style asks."""
    runs = []
    for piece in re.split(r"(\*\*.+?\*\*|\{\{.+?\}\}|SV-PGS|LDpred2-auto|All of Us)", text):
        if piece.startswith("**"):
            runs.append((piece[2:-2], "b"))
        elif piece.startswith("{{"):
            words, colour = piece[2:-2].split("|")
            runs.append((words, f"b {colour}"))
        elif piece in ("SV-PGS", "LDpred2-auto"):
            runs.append((piece, ""))
        elif piece == "All of Us":
            runs.append((piece, "i"))
        elif piece:
            runs.append((piece, ""))
    return runs


def people(count: int) -> str:
    return f"{count:,}"


def p_value(p: float) -> str:
    """A p value as the All of Us figure writes it: one significant figure below 0.01, two decimals otherwise."""
    return f"p = {p:.1g}" if p < 0.01 else f"p = {p:.2f}"


def aou_compared() -> str:
    """The All of Us comparison with LDpred2-auto, as a clause for Discussion bullet 1, when aou_vs_ldpred2.json holds
    it: the pooled change in held-out r² of SV-PGS with SVs over LDpred2-auto's, with its one-sided p."""
    path = HERE / "aou_vs_ldpred2.json"
    if not path.is_file():
        return ""
    pooled = json.loads(path.read_text())["combined"]["with_sv"]
    return f", and in All of Us ({pooled['relative']:+.0f}%, {p_value(pooled['p_one'])})"


def repeats() -> str:
    """The highest imputation r² of SVs in tandem repeats (VNTRs and STRs) from the imputation figure's numbers, as a
    second sentence for Discussion bullet 2, when figures/imputation/imputation_numbers.json holds them."""
    path = IMPUTATION / "imputation_numbers.json"
    if not path.is_file():
        return ""
    r2 = sorted(row["r2"] for row in json.loads(path.read_text())["by_context"]["rows"] if row["short"] in ("VNTR", "STR"))
    return f" Tandem repeat SVs imputed poorly (r² ≤ {r2[-1]:.2f})."


def copy(numbers: dict) -> dict:
    """The poster's sentences, each number from the gallery figure that shows it."""
    svs = numbers["fig5"]
    gains = numbers["poster_sv_gain"]["rows"]
    share, versus_rest = gains["all"]["share"], gains["well_imputed"]["versus_rest"]
    compared = aou_compared()
    return {
        # Byrska-Bishop 2022: "On average, ~9,679 SVs were discovered in each genome"
        "introduction": [f"Each genome has ~9,700 structural variants (SVs).{cite('Byrska-Bishop 2022 Cell')}",
                         "Polygenic scores rarely use SVs, so we test if imputed SVs improve accuracy."],
        "methods": ["Priors use SV type, length, frequency and imputation r²."],
        # the grid varies one or two settings at a time from its base disease: the causal SV share, the SV effects' size
        # or shape, h² 0.01, prevalence 1%, 50 or 2,000 causal variants, and which SVs are causal
        # the simulation's haplotypes are the 1000 Genomes high-coverage phased SNV/INDEL/SV panel (Byrska-Bishop 2022)
        "design": [f"{people(svs['people'])} genomes simulated from 1000 Genomes{cite('Byrska-Bishop 2022 Cell')} "
                   "chr22."],
        "grid": [f"Simulated diseases vary the causal SV share ({listed([f'{share:.0%}' for share in DESIGN_SHARES])}), "
                 "SV effects, h², prevalence and causal count."],
        # GLIMPSE2 is Rubinacci 2023; the assemblies are the accepted abstract's 12,212 phased genome assemblies
        # the forest's matched fits: SV-PGS with and without SVs on every trait, tested in its held-out people
        "aou": ["We imputed SVs from 12,212 long-read assemblies into 100,000 All of Us"
                f"{cite('All of Us 2019 N Engl J Med')} genomes with GLIMPSE2.{cite('Rubinacci 2023 Nat Genet')}"],
        # what the simulations mean. SV-PGS's AUC gain over LDpred2-auto at training N 40,000 holds without causal
        # SVs (wins' null_gain, its 95% interval above 0), so causal SVs are not its source. Imputed SVs' gain is larger
        # where the causal SVs are well imputed than where they are not (the SV-gain forest's well_imputed
        # "versus_rest", Welch's interval above 0); otherwise the poster gives imputed SVs' share of true SVs' gain
        # over every simulation with causal SVs (its "all" row, Fieller's interval)
        "discussion": [
            # each bullet fills its second line, so neither ends on a word or two
            f"SV-PGS was more accurate than LDpred2-auto{cite('Privé 2020 Bioinformatics')} both with and without "
            f"causal SVs{compared}.",
            ("Imputed SVs helped most when causal SVs were well imputed." if versus_rest[1] > 0 else
             f"Imputed SVs gave {share[0]:.0%} of the AUC gain of true SV genotypes (95% CI {share[1] * 100:.0f}–"
             f"{share[2]:.0%}).") + repeats(),
        ],
    }


def percent(value: float, sign: bool = False) -> str:
    """A change in percent to two decimals, with a minus sign for a loss and, with ``sign``, a plus sign for a gain."""
    return f"{value:{'+' if sign else ''}.2f}".replace("-", "−")


def aou_result() -> list[str]:
    """What the All of Us result means, as a Discussion bullet, when aou_numbers.json's "matched" holds the traits'
    "common" g: the pre-specified primary's change in r² as a percent of the two arms' mean r², with its 95% interval,
    over the traits it pools."""
    path = HERE / "aou_numbers.json"
    common = json.loads(path.read_text()).get("matched", {}).get("common") if path.is_file() else None
    if not common:
        return []
    return [f"In All of Us, imputed SVs changed r² by {percent(common['relative'], sign=True)}% (95% CI "
            f"{percent(common['relative_lower'])} to {percent(common['relative_upper'])}%) across {common['traits']} "
            "traits. These traits may have few SVs with large effects or poorly imputed causal SVs."]


# ------------------------------------------------------------------ DrawingML

FONT = '<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/><a:sym typeface="Arial"/>'


def emu(inches: float) -> int:
    return round(inches * EMU)


def run_size(flags: str, size: float) -> float:
    """A run's size: ``size``, or the points its "ptNN" flag names."""
    return next((float(flag[2:]) for flag in flags.split() if flag.startswith("pt")), size)


def run(text: str, flags: str, size: float, colour: str = INK) -> str:
    flags_set = set(flags.split())
    size = run_size(flags, size)
    colour = next((COLOURS[flag] for flag in flags_set if flag in COLOURS), colour)
    baseline = ' baseline="30000"' if "sup" in flags_set else (' baseline="-25000"' if "sub" in flags_set else "")
    space = ' xml:space="preserve"' if text != text.strip() else ""
    return (
        f'<a:r><a:rPr lang="en-US" sz="{round(size * 100)}" b="{int("b" in flags_set)}" i="{int("i" in flags_set)}" '
        f'u="none" strike="noStrike" cap="none"{baseline} dirty="0"><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill>'
        f'{FONT}</a:rPr><a:t{space}>{escape(text, quote=False)}</a:t></a:r>'
    )


@dataclass
class Para:
    runs: list[tuple[str, str]]
    size: float = BODY
    bullet: bool = True
    colour: str = INK
    after: float = AFTER
    align: str = "l"

    def xml(self) -> str:
        spacing = (f'<a:lnSpc><a:spcPct val="90000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef>'
                   f'<a:spcAft><a:spcPts val="{round(self.after * 100)}"/></a:spcAft>')
        if self.bullet:
            properties = (f'<a:pPr marL="{emu(BULLET_INDENT)}" marR="0" lvl="0" indent="{-emu(BULLET_INDENT)}" '
                          f'algn="{self.align}" rtl="0">{spacing}<a:buClr><a:srgbClr val="{TEAL}"/></a:buClr>'
                          '<a:buSzPct val="100000"/><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>')
        else:
            properties = (f'<a:pPr marL="0" marR="0" lvl="0" indent="0" algn="{self.align}" rtl="0">{spacing}'
                          '<a:buNone/></a:pPr>')
        return "<a:p>" + properties + "".join(run(text, flags, self.size, self.colour) for text, flags in self.runs) + "</a:p>"

    def height(self, width: float) -> float:
        room = width - (BULLET_INDENT if self.bullet else 0.0)
        shifted = any({"sub", "sup"} & set(flags.split()) for _, flags in self.runs)
        tallest = max(run_size(flags, self.size) for _, flags in self.runs)
        return wrapped_lines(self.runs, room, self.size) * tallest * (LINE_PITCH + SHIFTED_PITCH * shifted) / 72


def bullets(lines: list[str], size: float = BODY) -> list[Para]:
    return [Para(marked(text), size) for text in lines]


LIBERATION = Path("/Applications/LibreOffice.app/Contents/Resources/fonts/truetype")


@functools.cache
def face(bold: bool, italic: bool):
    from PIL import ImageFont

    name = "LiberationSans-" + {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic", (True, True): "BoldItalic"}[bold, italic]
    return ImageFont.truetype(str(LIBERATION / f"{name}.ttf"), 100)


def wrapped_lines(runs: list[tuple[str, str]], width: float, size_pt: float) -> int:
    """Lines a paragraph of ``runs`` takes at ``width`` inches, wrapped greedily at spaces."""
    words: list[tuple[str, bool, bool, float]] = []
    for text, flags in runs:
        bold, italic = "b" in flags.split(), "i" in flags.split()
        scale = run_size(flags, size_pt) / 100 / 72
        for index, piece in enumerate(text.split(" ")):
            if index:
                words.append((" ", bold, italic, scale))
            if piece:
                words.append((piece, bold, italic, scale))
    lines, used, pending = 1, 0.0, 0.0
    for piece, bold, italic, scale in words:
        length = face(bold, italic).getlength(piece) * scale
        if piece == " ":
            pending += length
            continue
        if used and used + pending + length > width:
            lines, used = lines + 1, length
        else:
            used += pending + length
        pending = 0.0
    return lines


def textbox(shape_id: int, name: str, x: float, y: float, width: float, height: float, paragraphs: str) -> str:
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{escape(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(width)}" cy="{emu(height)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="{emu(INSET)}" tIns="0" rIns="{emu(INSET)}" bIns="0" anchor="t" '
        f'anchorCtr="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>{paragraphs}</p:txBody></p:sp>'
    )


def image(shape_id: int, name: str, rel: str, x: float, y: float, width: float, height: float, description: str) -> str:
    return (
        f'<p:pic><p:nvPicPr><p:cNvPr id="{shape_id}" name="{escape(name)}" descr="{escape(description)}"/>'
        '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rel}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(width)}" cy="{emu(height)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr></p:pic>'
    )


def placeholder(shape_id: int, x: float, y: float, width: float, height: float, title: str, detail: str) -> str:
    """A dashed panel where an All of Us figure will go."""
    text = "".join(
        Para([(piece, f"{flags} {style}") for piece, style in marked(words)], size, bullet=False, colour=colour,
             after=after, align="ctr").xml()
        for words, flags, size, colour, after in (("All of Us · result pending", "b", PENDING, TEAL, 18),
                                                  (title, "b", HEADLINE, INK, 12), (detail, "", GLOSS, GREY, 0))
    )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="All of Us placeholder"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(width)}" cy="{emu(height)}"/></a:xfrm>'
        '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 4000"/></a:avLst></a:prstGeom>'
        '<a:solidFill><a:srgbClr val="F4F6F8"/></a:solidFill><a:ln w="38100"><a:solidFill><a:srgbClr val="BDBDBD"/>'
        '</a:solidFill><a:prstDash val="dash"/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="{emu(0.5)}" tIns="{emu(0.3)}" rIns="{emu(0.5)}" bIns="{emu(0.3)}" '
        f'anchor="ctr" anchorCtr="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>{text}</p:txBody></p:sp>'
    )


# ------------------------------------------------------------------ the template's slide

def shape_span(xml: str, shape_id: int) -> tuple[int, int]:
    for kind in ("sp", "pic"):
        match = re.search(rf'<p:{kind}>(?:(?!</p:{kind}>).)*?<p:cNvPr id="{shape_id}" .*?</p:{kind}>', xml, flags=re.S)
        if match:
            return match.span()
    raise KeyError(shape_id)


def replace_text(xml: str, shape_id: int, paragraphs: str) -> str:
    start, end = shape_span(xml, shape_id)
    shape = xml[start:end]
    body_start = shape.index("<a:lstStyle/>") + len("<a:lstStyle/>")
    body_end = shape.index("</p:txBody>")
    return xml[:start] + shape[:body_start] + paragraphs + shape[body_end:] + xml[end:]


def move(xml: str, shape_id: int, x: float, y: float, w: float, h: float) -> str:
    start, end = shape_span(xml, shape_id)
    shape = re.sub(
        r'<a:off x="-?\d+" y="-?\d+"/><a:ext cx="\d+" cy="\d+"/>',
        f'<a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/>',
        xml[start:end], count=1,
    )
    return xml[:start] + shape + xml[end:]


def delete(xml: str, shape_id: int) -> str:
    start, end = shape_span(xml, shape_id)
    return xml[:start] + xml[end:]


def duplicate(xml: str, shape_id: int, new_id: int, name: str) -> str:
    start, end = shape_span(xml, shape_id)
    shape = re.sub(r'<p:cNvPr id="\d+" name="[^"]*"', f'<p:cNvPr id="{new_id}" name="{name}"', xml[start:end], count=1)
    return xml[:end] + shape + xml[end:]


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[16:24]
    return int.from_bytes(data[:4], "big"), int.from_bytes(data[4:], "big")


def authors_and_affiliations() -> tuple[list[tuple[str, str]], list[str]]:
    """authors.local: "Name | 1,2" per author in order (an empty mark list for a group author), then affiliation lines
    that start with their number."""
    authors, affiliations = [], []
    for raw in (HERE / "authors.local").read_text().splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if "|" in text:
            name, marks = (part.strip() for part in text.split("|", 1))
            authors.append((name, marks))
        else:
            affiliations.append(text)
    return authors, affiliations


def header(xml: str) -> str:
    """The abstract's title (two lines, as the template sets it), then its authors and affiliations."""
    title = "".join(Para([(piece, f"b {flags}") for piece, flags in marked(text)], 92, bullet=False, colour="FFFFFF",
                         after=0).xml() for text in TITLE)
    xml = replace_text(xml, 89, title.replace('<a:spcPct val="90000"/>', '<a:spcPct val="100000"/>'))
    authors, affiliations = authors_and_affiliations()
    author_runs: list[tuple[str, str]] = []
    for position, (name, marks) in enumerate(authors):
        author_runs.extend(marked(name))
        if marks:
            author_runs.append((marks.replace(" ", ""), "sup"))
        if position < len(authors) - 1:
            author_runs.append((", ", ""))
    plain = "".join(text for text, _flags in author_runs)
    # the template's three-name line (about 56 characters at 72 pt) clears the wordmark with room for some 64
    names_size = min(72, 72 * 64 // max(len(plain), 1))
    lines = [Para(author_runs, names_size, bullet=False, colour="FFFFFF", after=3)]
    lines += [Para([(entry.split(" ", 1)[0], "sup"), (entry.split(" ", 1)[1], "")], 34, bullet=False, colour="FFFFFF",
                   after=0) for entry in affiliations]
    xml = replace_text(xml, 90, "".join(line.xml() for line in lines))
    # 3.1 in down, so the title's descenders clear the author line
    return move(xml, 90, 1.37, 3.1, 32.5, 2.45)


# ------------------------------------------------------------------ laying out the columns

@dataclass
class Block:
    """One thing in a column: a section bar, a text box, a figure, a dashed placeholder or a row of two columns.
    ``flex`` blocks share whatever height the column leaves."""

    kind: str
    content: object = None
    flex: bool = False
    gap: str = "block"
    children: list = field(default_factory=list)
    legend: Path | None = None
    """A figure's legend, whose first sentence is its picture's description."""


def gap(previous: Block, block: Block) -> float:
    return GAPS["bar"] if previous.kind == "bar" else GAPS[block.gap]


def bar(shape_id: int, text: str) -> Block:
    return Block("bar", (shape_id, text), gap="section")


def text(paragraphs: list[Para]) -> Block:
    return Block("text", paragraphs)


QR, QR_GAP = 3.5, 0.65
"""Inches: the side of the QR code to the repository (its one-module border included), and the white between it and the
References bar over it, which with that border gives a 5 in code about five modules of white above, one more than the
four-module quiet zone."""


def width_of(runs: list[tuple[str, str]], size_pt: float) -> float:
    """Inches a line of ``runs`` takes, unwrapped."""
    return sum(face("b" in flags.split(), "i" in flags.split()).getlength(text) * run_size(flags, size_pt) / 100 / 72
               for text, flags in runs)


QR_MOST, REFERENCE_AFTER = 5.5, 8
"""The largest QR side (inches) the References section grows its code to, and the points between two references."""


def references(height: float) -> list[Block]:
    """The References section in ``height`` inches (the Discussion's beside it): its bar, then the references (first
    author, journal, year) beside the QR code to the repository. Each QR side from QR to QR_MOST (in quarter inches)
    takes the largest type that fits beside it, from REFERENCE up to below the body size; the section keeps the pair
    that leaves the least white under the references and the code, the larger type on a tie."""
    room = height - BAR - GAPS["bar"]
    entries = [marked(f"{SUPERSCRIPT[index]}{REFERENCE_TEXT[key]}") for index, key in enumerate(REFERENCES, start=1)]
    largest = min(QR_MOST, room - QR_GAP + GAPS["bar"])
    best = None
    for side in (largest - 0.25 * step for step in range(int((largest - QR) / 0.25) + 1)):
        width = RIGHT - GUTTER - side
        for size in range(BODY - 6, REFERENCE - 1, -1):
            paragraphs = [Para(runs, size, bullet=False, after=REFERENCE_AFTER) for runs in entries]
            paragraphs[-1].after = 0
            used = sum(para.height(width - 2 * INSET) for para in paragraphs) + REFERENCE_AFTER * (len(entries) - 1) / 72
            if used <= room:
                white = (room - used) * width + (room - side - QR_GAP + GAPS["bar"]) * side
                if best is None or (white, -size) < best[0]:
                    best = ((white, -size), paragraphs, side, width)
                break
    if best is None:
        raise SystemExit(f"the references do not fit beside a {QR} in QR code in {room:.2f} in")
    _, paragraphs, side, width = best
    return [bar(96, "References"),
            row([Block("text", paragraphs)], [Block("qr", float(side))],
                shares=(width / (RIGHT - GUTTER), side / (RIGHT - GUTTER)))]


def row(*children: list, shares: tuple = ()) -> Block:
    """Stacks side by side, a gutter apart, each taking its share of the width (equal shares by default)."""
    return Block("row", shares or (1 / len(children),) * len(children), children=list(children))


def parts(block: Block, width: float) -> list[float]:
    """The widths of a row's stacks."""
    room = width - GUTTER * (len(block.children) - 1)
    return [room * share for share in block.content]


def figure(path: Path, flex: bool = False, legend: Path | None = None) -> Block:
    return Block("figure", path, flex=flex, legend=legend or path.with_suffix(".txt"))


class Poster:
    def __init__(self, xml: str, rels: str, media: Path) -> None:
        self.xml, self.rels, self.media = xml, rels, media
        self.shapes: list[str] = []
        self.next_id = 200
        self.images: dict[Path, str] = {}
        self.qr = Path(tempfile.mkdtemp(prefix="svpgs_qr_")) / "qr.png"
        import qrcode

        qrcode.make("https://github.com/SauersML/SV-PGS", border=1, box_size=40).save(self.qr)

    def fresh(self) -> int:
        self.next_id += 1
        return self.next_id

    def image(self, path: Path) -> str:
        """The relationship id of ``path`` copied into the deck's media, without an alpha channel when it is opaque (so
        a PDF export draws no soft mask over the white page)."""
        if path not in self.images:
            from PIL import Image

            rel = f"rIdSvpgs{len(self.images) + 1}"
            with Image.open(path) as picture:
                if picture.mode == "RGBA" and picture.getchannel("A").getextrema() == (255, 255):
                    picture.convert("RGB").save(self.media / f"svpgs_{path.name}")
                else:
                    shutil.copy(path, self.media / f"svpgs_{path.name}")
            self.rels = self.rels.replace(
                "</Relationships>",
                f'<Relationship Id="{rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                f'Target="../media/svpgs_{path.name}"/></Relationships>')
            self.images[path] = rel
        return self.images[path]

    # heights

    def natural(self, block: Block, width: float) -> float:
        if block.kind == "bar":
            return BAR
        if block.kind == "text":
            paragraphs = block.content
            return (sum(para.height(width - 2 * INSET) for para in paragraphs)
                    + sum(para.after for para in paragraphs[:-1]) / 72)
        if block.kind == "figure":
            pixels_w, pixels_h = png_size(block.content)
            return 0.0 if block.flex else width * pixels_h / pixels_w
        if block.kind == "placeholder":
            return 0.0
        if block.kind == "qr":
            return (block.content or QR) + QR_GAP - GAPS["bar"]
        if block.kind == "row":
            return max(self.stack_height(child, part) for child, part in zip(block.children, parts(block, width)))
        raise ValueError(block.kind)

    def most(self, block: Block, width: float) -> float:
        """The tallest a flex block can use: a figure as tall as the column's width lets it be, a placeholder any."""
        if block.kind == "figure":
            pixels_w, pixels_h = png_size(block.content)
            return width * pixels_h / pixels_w
        return math.inf

    def stack_height(self, blocks: list[Block], width: float) -> float:
        return (sum(self.natural(block, width) for block in blocks)
                + sum(gap(previous, block) for previous, block in zip(blocks, blocks[1:])))

    # placing

    def place(self, block: Block, x: float, y: float, width: float, height: float) -> None:
        if block.kind == "bar":
            shape_id, label = block.content
            self.xml = move(self.xml, shape_id, x, y, width, BAR)
            start, end = shape_span(self.xml, shape_id)
            shape = self.xml[start:end]
            first = re.search(r"<a:r>.*?</a:r>", shape).group(0)
            # the template's run, bold at the bars' size, once for each piece of the label (*All of Us* in italics)
            styled = re.sub(r'sz="\d+" b="[01]" i="0"', f'sz="{BAR_SIZE * 100}" b="1" i="{{italic}}"', first)
            styled = re.sub(r"<a:t>[^<]*</a:t>", '<a:t xml:space="preserve">{text}</a:t>', styled)
            runs = "".join(styled.format(italic=int("i" in flags.split()), text=escape(piece, quote=False))
                           for piece, flags in marked(label))
            shape = shape.replace(first, runs, 1)
            self.xml = self.xml[:start] + shape + self.xml[end:]
        elif block.kind == "text":
            paragraphs = "".join(para.xml() for para in block.content)
            self.shapes.append(textbox(self.fresh(), "Text", x, y, width, height, paragraphs))
        elif block.kind == "figure":
            pixels_w, pixels_h = png_size(block.content)
            shown = min(width, height * pixels_w / pixels_h)
            description = block.legend.read_text().split(". ")[0] if block.legend.is_file() else block.content.stem
            self.shapes.append(image(self.fresh(), block.content.stem, self.image(block.content), x, y, shown,
                                     shown * pixels_h / pixels_w, description))
        elif block.kind == "placeholder":
            self.shapes.append(placeholder(self.fresh(), x, y, width, height, *block.content))
        elif block.kind == "qr":
            side = block.content or QR
            self.shapes.append(image(self.fresh(), "Repository QR code", self.image(self.qr), x,
                                     y + QR_GAP - GAPS["bar"], side, side,
                                     "QR code to github.com/SauersML/SV-PGS"))
        elif block.kind == "row":
            for child, part in zip(block.children, parts(block, width)):
                self.stack(child, x, y, part, None)
                x += part + GUTTER

    def stack(self, blocks: list[Block], x: float, top: float, width: float, bottom: float | None) -> float:
        """Place ``blocks`` top down; with a ``bottom``, flex blocks share the room left (a figure no taller than the
        column's width allows), then the section breaks take what remains (up to JUSTIFY_LIMIT each), so the column
        ends on the bottom margin."""
        room = (bottom - top - self.stack_height(blocks, width)) if bottom is not None else 0.0
        if room < 0:
            raise SystemExit(f"column at x = {x:.2f} in runs {-room:.2f} in past the bottom margin")
        flexible = sorted((block for block in blocks if block.flex), key=lambda block: self.most(block, width))
        heights = {}
        for index, block in enumerate(flexible):
            heights[id(block)] = min(self.most(block, width), room / (len(flexible) - index))
            room -= heights[id(block)]
        breaks = sum(block.gap == "section" for block in blocks[1:])
        spread = min(room / breaks, JUSTIFY_LIMIT) if breaks else 0.0
        y = top
        for index, block in enumerate(blocks):
            if index:
                y += gap(blocks[index - 1], block) + (spread if block.gap == "section" else 0.0)
            height = heights[id(block)] if block.flex else self.natural(block, width)
            self.place(block, x, y, width, height)
            y += height
        return y


def aou_blocks() -> list[Block]:
    """The All of Us figures drawn locally (figures/aou_*.png), each with its .txt's title and bullets, or the
    placeholders."""
    drawn = sorted(FIGURES.glob("aou_*.png")) or [path for name in ("fig_aou_effects.png", "fig_aou_diseases.png")
                                                   if (path := FIGURES / name).is_file()]
    if not drawn:
        return [Block("placeholder", entry, flex=True) for entry in PLACEHOLDERS]
    blocks = []
    for path in drawn:
        notes = path.with_suffix(".txt")
        lines = [line.strip() for line in notes.read_text().splitlines() if line.strip()] if notes.is_file() else []
        # the first line describes the picture; any others are bullets under it
        blocks.append(figure(path, flex=True))
        if lines[1:]:
            blocks.append(text(bullets(lines[1:])))
    return blocks


def build() -> None:
    if CLEAN is None:
        raise SystemExit("usage: build_pptx.py TEMPLATE OUTPUT FIGURES CLEAN")
    numbers_path = GALLERY / "numbers.json"
    if not numbers_path.is_file():
        raise SystemExit(f"{numbers_path} is missing: run sim_gallery.py first")
    words = copy(json.loads(numbers_path.read_text()))

    work = Path(tempfile.mkdtemp(prefix="svpgs_pptx_"))
    with zipfile.ZipFile(TEMPLATE) as archive:
        archive.extractall(work)
    slide_path = work / "ppt/slides/slide1.xml"
    rels_path = work / "ppt/slides/_rels/slide1.xml.rels"
    xml = slide_path.read_text()
    rels = rels_path.read_text()

    # the old study's comments go with its content
    rels = re.sub(r'<Relationship Id="[^"]+" Type="[^"]*comments" Target="[^"]+"/>', "", rels)
    shutil.rmtree(work / "ppt/comments")
    types = work / "[Content_Types].xml"
    types.write_text(re.sub(r'<Override PartName="/ppt/comments/[^"]+"[^>]*/>', "", types.read_text()))

    # a white page, so the figures' white grounds meet it without an edge
    xml = re.sub(r"<p:bg>.*?</p:bg>", '<p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill>'
                 "<a:effectLst/></p:bgPr></p:bg>", xml, count=1, flags=re.S)
    xml = header(xml)
    # every text box, figure and caption of the template's own study; its header, wordmark and bars stay
    for shape_id in (92, 94, 98, 99, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114):
        xml = delete(xml, shape_id)
    xml = delete(duplicate(duplicate(xml, 93, 118, "Simulation results bar"), 93, 119, "All of Us bar"), 93)

    gallery = {name: GALLERY / f"{name}.png" for name in (
        "poster_wins", "poster_sv_gain", "poster_accuracy_by_training_size", "poster_imputation_accuracy",
        "poster_model")}
    discussion = [bar(95, "Discussion"), text(bullets([*words["discussion"], *aou_result()]))]
    # the poster reads Introduction and Methods (with how All of Us was imputed, beside the imputation figure), the
    # simulation's results, All of Us, then the Discussion and the References in a band across the foot of the middle
    # and right columns. The All of Us result (its common gain) adds a Discussion bullet.
    columns = [
        [
            bar(97, "Introduction"), text(bullets(words["introduction"])),
            bar(91, "Methods"), figure(gallery["poster_model"]),
            text(bullets([*words["methods"], *words["design"], *words["aou"]])),
            figure(IMPUTATION / "sv_imputation_by_context.png", flex=True),
        ],
        [
            bar(118, "Simulation results"), text(bullets(words["grid"])),
            row([figure(gallery["poster_accuracy_by_training_size"], legend=GALLERY / "fig1_accuracy_by_training_size.txt")],
                [figure(gallery["poster_wins"], legend=GALLERY / "fig2_gain_over_ldpred2.txt")]),
            row([figure(gallery["poster_sv_gain"])],
                [figure(gallery["poster_imputation_accuracy"], legend=GALLERY / "fig5_simulated_svs.txt")]),
        ],
        [bar(119, "All of Us cohort results"), *aou_blocks()],
    ]
    poster = Poster(xml, rels, work / "ppt/media")
    # the band across the foot of the middle and right columns: the Discussion under the middle column, the References
    # under the right
    across = MIDDLE + GUTTER + RIGHT
    band = [row(discussion, references(poster.stack_height(discussion, MIDDLE)),
                shares=(MIDDLE / (across - GUTTER), RIGHT / (across - GUTTER)))]
    top = BOTTOM - poster.stack_height(band, across)
    poster.stack(band, COLUMNS[1][0], top, across, None)
    for index, ((x, width), blocks) in enumerate(zip(COLUMNS, columns)):
        poster.stack(blocks, x, TOP, width, top - GAPS["section"] if index else BOTTOM)
    xml = poster.xml.replace("</p:spTree>", "".join(poster.shapes) + "</p:spTree>")
    rels = poster.rels

    # one sans-serif face throughout, which PowerPoint and LibreOffice (as metric-identical Liberation Sans) set alike
    xml = xml.replace('typeface="Century Schoolbook"', 'typeface="Arial"').replace('typeface="Merriweather"', 'typeface="Arial"')
    # the comment anchor in the slide's extensions, and every relationship the new slide no longer references (the old
    # figures, the old equation, the old references' links), so the cleanup below drops their parts too
    xml = re.sub(r"<p188:commentRel [^>]*/>", "", xml)
    xml = re.sub(r"<p:ext uri=\"[^\"]+\">\s*</p:ext>", "", xml)
    xml = re.sub(r"<p:extLst>\s*</p:extLst>", "", xml)
    kept = []
    for relationship in re.findall(r"<Relationship [^>]*/>", rels):
        rel_id = re.search(r'Id="([^"]+)"', relationship).group(1)
        structural = "slideLayout" in relationship or "notesSlide" in relationship
        if structural or f'"{rel_id}"' in xml:
            kept.append(relationship)
    rels = re.sub(r"<Relationship [^>]*/>", "", rels).replace("</Relationships>", "".join(kept) + "</Relationships>")
    slide_path.write_text(xml)
    rels_path.write_text(rels)
    subprocess.run([sys.executable, str(CLEAN), str(work)], check=True, capture_output=True)
    OUTPUT.unlink(missing_ok=True)
    subprocess.run(["zip", "-Xqr", str(OUTPUT), "."], cwd=work, check=True)
    shutil.rmtree(work)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    build()

