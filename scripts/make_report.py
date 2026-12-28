"""Build the final report, docs/BD24_Final_Report_Team24.docx, from the committed results files.

    python scripts/make_report.py

Needs python-docx and matplotlib (`requirements-report.txt`) and the bd24 package. Every table is read
from the results files in `results/` when the script runs; the figures are the
committed plots, plus the block diagram, which this script draws and saves to
`results/report_block_diagram.png`. Numbers in the running text are checked
against the results files by `scripts/audit_numbers.py`.

The layout copies the course's reference report: A4, 1-inch margins, Times New
Roman 12 pt, numbered Heading 1 / Heading 2, "Table N." captions above tables,
"Figure N." captions below figures, our method's row in bold, APA references.
"""

import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Emu, Inches, Pt, RGBColor  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # bd24: the report figures and the Step 3 recovery setting
from bd24.eval import followup, realdata  # noqa: E402
from bd24.eval.headroom import HOLD  # noqa: E402
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "BD24_Final_Report_Team24.docx"
DIAGRAM = RESULTS / "report_block_diagram.png"
GITHUB_URL = "https://github.com/NIDHI-cy/bd24-drift-ensemble"

# Plain stream names for tables and figure panels (the code names, such as cic_thinned, stay out of the report)
STREAM_NAMES = {"credit_control": "Credit card", "cic_natural": "CIC natural", "cic_thinned": "CIC thinned"}
PANEL_NAMES = {"credit_control": "Credit card (control)", "credit_drift": "Credit card (injected drift)",
               "cic_natural": "CIC natural", "cic_thinned": "CIC thinned",
               "cic_thinned_drift": "CIC thinned (injected drift)"}

FONT = "Times New Roman"
TEXT_WIDTH_DXA = 9026  # A4 width 11906 minus two 1-inch margins (1440 each)


# ---------------------------------------------------------------- results files


def md_tables(name: str) -> dict:
    """{(section, subsection): [(header, rows), ...]} for every markdown table in a results file."""
    out, h2, h3, current = {}, "", "", None
    for line in (RESULTS / name).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            h2, h3, current = line[3:].strip(), "", None
        elif line.startswith("### "):
            h3, current = line[4:].strip(), None
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if current is None:
                current = (cells, [])
                out.setdefault((h2, h3), []).append(current)
            elif not set("".join(cells)) <= set("-: "):
                current[1].append(cells)
        else:
            current = None
    return out


def table(name: str, section: str, subsection: str = "", index: int = 0) -> tuple[list, list]:
    """The index-th table under a heading; section and subsection match by prefix."""
    for (h2, h3), found in md_tables(name).items():
        if h2.startswith(section) and h3.startswith(subsection):
            return found[index]
    raise KeyError(f"{name}: no table under {section!r} / {subsection!r}")


def row(t: tuple[list, list], key: str) -> dict:
    header, rows = t
    for r in rows:
        if r[0] == key:
            return dict(zip(header, r))
    raise KeyError(f"no row {key!r}")


def short_counts(cell: str) -> str:
    """'111.000 [105.000, 124.000]' -> '111 [105, 124]' (counts are stored with 3 decimals)."""
    return re.sub(r"(\d+)\.000\b", r"\1", cell)


def median_only(cell: str) -> str:
    return cell.split(" [")[0]


def csv_rows(name: str) -> list[dict]:
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def thousands(n: int) -> str:
    return f"{n:,}"


def step5_commits() -> str:
    """The commits of the Step 5 measurement runs, from the per-run records (audit N6)."""
    from collections import Counter as Count

    runs = csv_rows("step5_measurements.csv")
    count = Count(r["commit"] for r in runs).most_common()
    env = json.loads((RESULTS / "step5_environment.json").read_text(encoding="utf-8"))
    clean = "" if env["uncommitted_changes"] else "; no uncommitted changes"
    (main, n_main), (late, n_late) = count
    return (f"commit {main} for {n_main} of {len(runs)} runs and {late} for the other {n_late} (the code change "
            f"between them touches only sleep handling in bd24/eval/step5.py){clean}")


def _number(value: str):
    if value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return value


def sig2(v: float) -> str:
    """Two significant figures, with one decimal kept from 10 up (10.7, 0.35, 0.013, 0.0034)."""
    return f"{v:.1f}" if v >= 10 else f"{v:#.2g}".rstrip(".")


def crop_title(source: Path, target: Path) -> None:
    """Copy a committed figure without the title line at its top: drop everything above the first blank
    band of rows that follows the first line of text. The plot itself is not redrawn."""
    from PIL import Image

    with Image.open(source) as im:
        grey = im.convert("L")
        w, h = grey.size
        px = grey.load()
        inked = [any(px[x, y] < 200 for x in range(w)) for y in range(min(h, 200))]
        top = inked.index(True)
        gap = inked.index(False, top)
        nxt = inked.index(True, gap)
        im.crop((0, (gap + nxt) // 2, w, h)).save(target)


def report_figures() -> None:
    """Report copies of Figures 2-6 with no title inside the image (the captions carry it). Figures 3-6 are
    drawn from the committed results files by the same plotting code as the results figures, with plain
    stream names; Figure 2 needs per-seed traces that are not committed, so its committed image is cropped."""
    crop_title(RESULTS / "final_gmean_0.002.png", RESULTS / "report_final_gmean_0.002.png")
    import pandas as pd

    rows = [{k: _number(v) for k, v in r.items() if k != "error"} for r in csv_rows("step4_full_runs.csv")]
    chosen = json.loads((RESULTS / "followup_f1_choice.json").read_text(encoding="utf-8"))["chosen"]
    here = os.getcwd()
    os.chdir(ROOT)  # the plotting code reads and writes paths under results/
    try:
        realdata.plots(rows, "report_step4", titles=PANEL_NAMES, only=("gmean", "post_drift"))
        followup.f1_figure("results/report_f1_pr.png", title=False, names=PANEL_NAMES, chosen=chosen)
        followup.f2_bursts_figure(pd.read_csv("results/followup_f2_bursts.csv"), "results/report_f2_bursts.png",
                                  title=False)
    finally:
        os.chdir(here)


# ---------------------------------------------------------------- references

# Every entry was checked against its Crossref record and its doi.org metadata
# (docs/REFERENCES_CHECK.md). Order = order of first citation.
REFERENCES = [
    ("base", "Sleeman, W. C., IV, Roseberry, M., Ghosh, P., Cano, A., & Krawczyk, B. (2024). Improved KD-tree based imbalanced big data classification and oversampling for MapReduce platforms. Applied Intelligence, 54(23), 12558–12575.", "10.1007/s10489-024-05763-w"),
    ("lukats", "Lukats, D., Zielinski, O., Hahn, A., & Stahl, F. (2025). A benchmark and survey of fully unsupervised concept drift detectors on real-world data streams. International Journal of Data Science and Analytics, 19(1), 1–31.", "10.1007/s41060-024-00620-y"),
    ("mahdi", "Mahdi, O. A., Ali, N., Pardede, E., Alazab, A., Al-Quraishi, T., & Das, B. (2024). Roadmap of concept drift adaptation in data stream mining, years later. IEEE Access, 12, 21129–21146.", "10.1109/ACCESS.2024.3358817"),
    ("alencar", "Alencar, B., Cassales, G., Gomes, H. M., Prazeres, C., Rios, T., Bifet, A., & Rios, R. (2026). Concept drift detection in delayed and partially labeled data streams: An experimental survey. Digital Signal Processing, 182, Article 106325.", "10.1016/j.dsp.2026.106325"),
    ("seth", "Seth, S., Chahal, K. K., & Singh, G. (2024). Concept drift–based intrusion detection for evolving data stream classification in IDS: Approaches and comparative study. The Computer Journal, 67(7), 2529–2547.", "10.1093/comjnl/bxae023"),
    ("guerrero", "Guerrero Cano, J. V., Aguiar, G. J., & Cano, A. (2026). Anticipating to change: A proactive approach for concept drift adaptation in data streams. Machine Learning, 115(1), Article 3.", "10.1007/s10994-025-06945-4"),
    ("eliades", "Eliades, C., & Papadopoulos, H. (2024). ICM ensemble with novel betting functions for concept drift. Machine Learning, 113(9), 6911–6944.", "10.1007/s10994-024-06593-0"),
    ("chambers", "Chambers, L., Gaber, M. M., & Ghomeshi, H. (2025). DeepStreamEnsemble: Streaming adaptation to concept drift in deep neural networks. International Journal of Machine Learning and Cybernetics, 16(5–6), 3955–3976.", "10.1007/s13042-024-02492-x"),
    ("yu", "Yu, Z., Huang, S., Yang, K., Lv, J., & Chen, C. L. P. (2025). Ensemble approaches for dynamic data stream classification under label scarcity. IEEE Transactions on Big Data, 11(6), 3047–3060.", "10.1109/TBDATA.2025.3570072"),
    ("lin", "Lin, M., Yu, Z., Yang, K., & Chen, C. L. P. (2025). Hybrid ensemble framework for imbalanced data streams with concept drift. IEEE Transactions on Big Data, 11(6), 3430–3442.", "10.1109/TBDATA.2025.3594239"),
    ("usman", "Usman, M., & Chen, H. (2024). Intensive class imbalance learning in drifting data streams. IEEE Transactions on Emerging Topics in Computational Intelligence, 8(5), 3503–3517.", "10.1109/TETCI.2024.3399657"),
    ("farooq", "Farooq, H., Usman, M., & Chen, H. (2025). MinoRare: Handling rare minority instances in imbalanced and drifting data streams through adaptive instance weighting scheme. IEEE Transactions on Big Data, 11(6), 3395–3412.", "10.1109/TBDATA.2025.3594302"),
    ("palli", "Palli, A. S., Jaafar, J., Md Saad, M. H., Mokhtar, A. A., Gomes, H. M., Soomro, A. A., & Gilal, A. R. (2025). Smart adaptive ensemble model for multiclass imbalanced nonstationary data streams. Scientific Reports, 15(1), Article 21140.", "10.1038/s41598-025-05122-w"),
    ("zhang", "Zhang, T., Liu, S., Huang, S., Zhang, P., Chen, X., Zhu, J., & Yu, W. (2025). Adaptive resampling and weighted ensemble method for dynamic imbalance data stream classification. The Journal of Supercomputing, 81(8), Article 999.", "10.1007/s11227-025-07482-6"),
    ("sharief", "Sharief, F., Ijaz, H., Shojafar, M., & Naeem, M. A. (2025). Multi-class imbalanced data handling with concept drift in fog computing: A taxonomy, review, and future directions. ACM Computing Surveys, 57(1), 1–48.", "10.1145/3689627"),
    ("nouri", "Nouri, Z., Kiani, V., & Fadishei, H. (2024). Rarity updated ensemble with oversampling: An ensemble approach to classification of imbalanced data streams. Statistical Analysis and Data Mining: The ASA Data Science Journal, 17(1), Article e11662.", "10.1002/sam.11662"),
    ("mujahid", "Mujahid, M., Kına, E., Rustam, F., Villar, M. G., Alvarado, E. S., De La Torre Diez, I., & Ashraf, I. (2024). Data oversampling and imbalanced datasets: An investigation of performance for machine learning and feature engineering. Journal of Big Data, 11(1), Article 87.", "10.1186/s40537-024-00943-4"),
    ("sun", "Sun, H., Li, J., & Zhu, X. (2025). A novel expandable borderline SMOTE over-sampling method for class imbalance problem. IEEE Transactions on Knowledge and Data Engineering, 37(5), 2183–2199.", "10.1109/TKDE.2025.3544284"),
    ("shrigondekar", "Shrigondekar, A., Peng, B. J., Dong, S., Lim, J., Wang, H., Gao, B., Marnadi, E., Teoh, J., Okutubo, B. M., Zhu, L., Liu, Y., Xia, C., Bothra, A., Mittal, S., Ramasamy, K., Armbrust, M., Emekci, F., Huang, S. S., Shankar, S., & Roy, I. (2026). A decade of Apache Spark Structured Streaming: How we evolved the architecture to meet real-world needs. Proceedings of the VLDB Endowment, 19(12), 4156–4168.", "10.14778/3827998.3828023"),
    ("khattach", "Khattach, O., Moussaoui, O., & Hassine, M. (2025). End-to-end architecture for real-time IoT analytics and predictive maintenance using stream processing and ML pipelines. Sensors, 25(9), Article 2945.", "10.3390/s25092945"),
    ("garcia", "García-Gil, D., García, S., Xiong, N., & Herrera, F. (2024). Smart data driven decision trees ensemble methodology for imbalanced big data. Cognitive Computation, 16(4), 1572–1588.", "10.1007/s12559-024-10295-z"),
    ("talukder", "Talukder, M. A., Islam, M. M., Uddin, M. A., Hasan, K. F., Sharmin, S., Alyami, S. A., & Moni, M. A. (2024). Machine learning-based network intrusion detection for big and imbalanced data using oversampling, stacking feature embedding and feature extraction. Journal of Big Data, 11(1), Article 33.", "10.1186/s40537-024-00886-w"),
    ("kennedy", "Kennedy, R. K. L., Villanustre, F., Khoshgoftaar, T. M., & Salekshahrezaee, Z. (2024). Synthesizing class labels for highly imbalanced credit card fraud detection data. Journal of Big Data, 11(1), Article 38.", "10.1186/s40537-024-00897-7"),
    ("adwin", "Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. In Proceedings of the 2007 SIAM International Conference on Data Mining (pp. 443–448). SIAM.", "10.1137/1.9781611972771.42"),
    ("page", "Page, E. S. (1954). Continuous inspection schemes. Biometrika, 41(1–2), 100–115.", "10.1093/biomet/41.1-2.100"),
    ("armbrust", "Armbrust, M., Das, T., Torres, J., Yavuz, B., Zhu, S., Xin, R., Ghodsi, A., Stoica, I., & Zaharia, M. (2018). Structured Streaming: A declarative API for real-time applications in Apache Spark. In Proceedings of the 2018 International Conference on Management of Data (pp. 601–613). ACM.", "10.1145/3183713.3190664"),
    ("dalpozzolo", "Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. In 2015 IEEE Symposium Series on Computational Intelligence (pp. 159–166). IEEE.", "10.1109/SSCI.2015.33"),
    ("openml", "Vanschoren, J., van Rijn, J. N., Bischl, B., & Torgo, L. (2014). OpenML: Networked science in machine learning. ACM SIGKDD Explorations Newsletter, 15(2), 49–60.", "10.1145/2641190.2641198"),
    ("sharafaldin", "Sharafaldin, I., Habibi Lashkari, A., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. In Proceedings of the 4th International Conference on Information Systems Security and Privacy (pp. 108–116). SciTePress.", "10.5220/0006639801080116"),
    ("engelen", "Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: The CICIDS2017 case study. In 2021 IEEE Security and Privacy Workshops (pp. 7–12). IEEE.", "10.1109/SPW53761.2021.00009"),
    ("liu", "Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. In 2022 IEEE Conference on Communications and Network Security (pp. 254–262). IEEE.", "10.1109/CNS56114.2022.9947235"),
]
NUMBER_OF = {key: i + 1 for i, (key, _, _) in enumerate(REFERENCES)}


def cite(*keys: str) -> str:
    return "[" + ", ".join(str(NUMBER_OF[k]) for k in keys) + "]"


# ---------------------------------------------------------------- document layout


def set_font(style, size=None, bold=None, color_black=False):
    font = style.font
    font.name = FONT
    if size is not None:
        font.size = Pt(size)
    if bold is not None:
        font.bold = bold
    if color_black:
        font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(attr), None)


def setup(doc) -> None:
    section = doc.sections[0]
    section.page_width, section.page_height = Emu(11906 * 635), Emu(16838 * 635)  # A4, in twips
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(1))
    section.different_first_page_header_footer = True

    styles = doc.styles
    set_font(styles["Normal"], 12)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    for name, size, before, after in (("Heading 1", 14, 16, 6), ("Heading 2", 12, 10, 4)):
        s = styles[name]
        set_font(s, size, bold=True, color_black=True)
        s.font.italic = False
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
    caption = styles["Caption"]
    set_font(caption, 10, bold=True, color_black=True)
    caption.font.italic = False
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(6)
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.keep_with_next = True
    for name in ("List Number", "List Bullet"):
        set_font(styles[name], 12)

    # Footer: centred page number; the title page has its own, empty footer
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def add_runs(p, text, size=None, bold=None):
    """**bold** spans become bold runs."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        run = p.add_run(part)
        if size:
            run.font.size = Pt(size)
        if bold is not None:
            run.font.bold = bold
        elif i % 2:
            run.font.bold = True


def para(doc, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, style=None, size=None, bold=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if text:
        add_runs(p, text, size=size, bold=bold)
    return p


def heading(doc, text, level):
    return doc.add_paragraph(text, style=f"Heading {level}")


def bullets(doc, items, style="List Bullet"):
    for item in items:
        para(doc, item, align=WD_ALIGN_PARAGRAPH.LEFT, style=style)


class Counter:
    table = 0
    figure = 0


def caption_table(doc, text):
    Counter.table += 1
    doc.add_paragraph(f"Table {Counter.table}. {text}", style="Caption")
    return Counter.table


def caption_figure(doc, text):
    Counter.figure += 1
    p = doc.add_paragraph(f"Figure {Counter.figure}. {text}", style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = False
    return Counter.figure


def _cell_props(cell, width_dxa, shade=None):
    tcpr = cell._tc.get_or_add_tcPr()
    w = OxmlElement("w:tcW")
    w.set(qn("w:w"), str(width_dxa))
    w.set(qn("w:type"), "dxa")
    tcpr.append(w)
    if shade:
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:color"), "auto")
        sh.set(qn("w:fill"), shade)
        tcpr.append(sh)


def _row_props(tr, header=False):
    trpr = tr._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:cantSplit"))
    if header:
        trpr.append(OxmlElement("w:tblHeader"))


def grid(doc, header, rows, widths, bold_rows=(), size=9.5, note=None, keep=False):
    """A 'Table Grid' table like the reference: fixed layout, shaded bold header row, 9.5 pt.

    keep=True keeps the whole table on one page (where it fits); otherwise only the header row stays
    with the first data row."""
    total = sum(widths)
    widths = [round(w * TEXT_WIDTH_DXA / total) for w in widths]
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    for col, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        col.set(qn("w:w"), str(w))
    for r_i, values in enumerate([header] + rows):
        tr = t.rows[r_i]
        _row_props(tr, header=r_i == 0)
        bold = r_i == 0 or (r_i - 1) in bold_rows
        for c_i, value in enumerate(values):
            cell = tr.cells[c_i]
            _cell_props(cell, widths[c_i], "E7E6E6" if r_i == 0 else None)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            if r_i == 0 or (keep and r_i < len(rows)):
                p.paragraph_format.keep_with_next = True
            run = p.add_run(re.sub(r"(?<![\w.\])])-(?=\d)", "\u2212", str(value)))
            run.font.size = Pt(size)
            run.font.bold = bold
    if note:
        p = para(doc, note, align=WD_ALIGN_PARAGRAPH.LEFT, size=10)
        p.paragraph_format.space_before = Pt(2)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path: Path, text: str, width_in=6.3, max_height_in=7.6):
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    width = min(width_in, max_height_in * w / h)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    return caption_figure(doc, text)


# ---------------------------------------------------------------- block diagram


def draw_block_diagram(path: Path) -> None:
    """Kafka producer -> Spark micro-batches -> the core pipeline on the driver -> state save."""
    fig, ax = plt.subplots(figsize=(10, 5.9), dpi=200)
    ax.set_xlim(-1, 100)
    ax.set_ylim(0, 59)
    ax.axis("off")
    ink, edge = "#1f1f1f", "#5f5f5f"
    system_fill, core_fill, region_fill = "#ececec", "#dbe8f5", "#f6f9fc"

    def box(x, y, w, h, title, sub, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    linewidth=1.0, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.2, weight="bold", color=ink)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.4, color=ink, linespacing=1.15)

    def path_arrow(points, dashed=False):
        """Straight segments through the points, with an arrow head at the last one."""
        style = (0, (4, 3)) if dashed else "-"
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=ink, linewidth=1.1, linestyle=style, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=11, linewidth=1.1,
                                     color=ink, linestyle=style, shrinkA=0, shrinkB=0))

    # Streaming system (top row)
    box(2, 41, 24, 10, "Kafka producer", "replays a stream in time order;\none topic, one partition", system_fill)
    box(33, 41, 31, 10, "Spark Structured Streaming", "1,000-row micro-batches, foreachBatch,\ncheckpointed offsets",
        system_fill)
    box(71, 41, 25, 10, "Collect to driver", "rows sorted by position;\nbatch ID checked", system_fill)
    path_arrow([(26.6, 46), (32.4, 46)])
    path_arrow([(64.6, 46), (70.4, 46)])

    # Core pipeline on the driver
    ax.add_patch(FancyBboxPatch((1, 1.0), 97, 35.5, boxstyle="round,pad=0.2,rounding_size=1.5",
                                linewidth=0.9, edgecolor="#8aa6c1", facecolor=region_fill, linestyle="--"))
    ax.text(97, 2.6, "Spark driver: bd24.core pipeline, the same code as the local runner",
            fontsize=8.2, style="italic", color=ink, ha="right", va="center")
    top = [("1  Predict", "weighted vote of\n10 SGD members"), ("2  Score", "prequential G-mean and\nrecall (predict first)"),
           ("3  Detect", "ADWIN per class on errors;\nratio detector (log only)"), ("4  Weights", "per-class recall\nof each member")]
    bottom = [("8  Save state", "model, detectors, buffer\nand batch ID, atomically"), ("7  Train", "incremental update\n(partial_fit)"),
              ("6  Oversample", "random, minority to 1:1\n(training data only)"), ("5  Replace", "on a drift alarm: clear old\nrows, replace worst 3 of 10")]
    xs = [3, 27.5, 52, 76.5]
    for x, (t, s) in zip(xs, top):
        box(x, 20, 20.5, 10, t, s, core_fill)
    for x, (t, s) in zip(xs, bottom):
        box(x, 5.5, 20.5, 10, t, s, core_fill)
    for i in range(3):
        path_arrow([(xs[i] + 21.1, 25), (xs[i + 1] - 0.6, 25)])
        path_arrow([(xs[i + 1] - 0.6, 10.5), (xs[i] + 21.1, 10.5)])
    path_arrow([(86.75, 19.4), (86.75, 16.1)])  # weights -> replace
    path_arrow([(83.5, 40.4), (83.5, 33.5), (13.25, 33.5), (13.25, 30.6)])  # collected batch -> predict
    # state saved -> Spark commits the batch -> next micro-batch
    path_arrow([(2.4, 10.5), (-0.4, 10.5), (-0.4, 55.5), (48.5, 55.5), (48.5, 51.6)], dashed=True)
    ax.text(3, 56.6, "state saved: Spark commits the batch, next micro-batch", fontsize=7.4, color=ink, va="center")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- report sections


def title_page(doc):
    lines = [("BD-24", 16, True, 3000), ("Drift-Triggered, Imbalance-Weighted Online Ensemble on Spark", 20, True, 120),
             ("Project Report", 16, True, 120), ("Team 24", 14, True, 2400),
             ("Hema Harshitha A (CH.SC.U4AIE24005)", 14, False, None), ("Nidhi Rayankula (CH.SC.U4AIE24085)", 14, False, None),
             ("Course: Big Data Analytics (22AIE312)", 14, False, None)]
    for text, size, bold, before in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if before:
            p.paragraph_format.space_before = Emu(before * 635)
        run = p.add_run(text)
        run.font.size = Pt(size)
        run.font.bold = bold
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def problem_id(doc):
    heading(doc, "1. Problem ID", 1)
    caption_table(doc, "Problem summary")
    grid(doc, ["Item", "Details"], [
        ["Problem ID", "BD-24"],
        ["Title", "Drift-Triggered, Imbalance-Weighted Online Ensemble on Spark"],
        ["Base paper", "Sleeman, Roseberry, Ghosh, Cano & Krawczyk (2024), \"Improved KD-tree based imbalanced big data "
                       "classification and oversampling for MapReduce platforms\", Applied Intelligence 54(23). "
                       f"DOI: {REFERENCES[0][2]} {cite('base')}"],
        ["Limitation of the base paper", "Its KD-tree oversampling and classifier are built for static batch data on "
                                         "MapReduce/Spark. They do not handle streaming data with concept drift or a "
                                         "changing imbalance ratio."],
        ["Novelty", "An online ensemble that learns from every micro-batch, replaces members when a drift detector "
                    "(ADWIN or Page-Hinkley) fires, and weights the votes by each member's per-class recall, so that "
                    "the rare class is not drowned out after a drift. It runs on Kafka and Spark Structured Streaming "
                    "and resumes after a crash with identical predictions."],
        ["Metrics", "Prequential G-mean, minority-class recall, recovery time after drift, throughput, micro-batch "
                    "latency; precision and false alerts were added"],
        ["Scope rule", "Simple random oversampling inside the ensemble; the KD-tree method appears only as a batch "
                       "baseline"],
        ["Syllabus unit", "Units 3 and 4, Stream processing"],
    ], widths=[1984, 7030])
    para(doc, "Many of the streams that matter most are both imbalanced and changing. In card payments fewer than two "
              "in a thousand transactions are fraud, and in network traffic each new attack type is a new kind of "
              "minority record. A model trained once goes out of date when the data change (concept drift), and an "
              "online model that keeps learning can still let the rare class fade from its votes after a change. "
              f"The base paper {cite('base')} handles imbalanced big data with KD-tree based oversampling and "
              "classification on Spark, but trains on a static batch. This project builds a streaming method for the "
              "same problem and tests, with plans fixed before every final run, whether each of its parts helps.")
    para(doc, "The objectives were:", align=WD_ALIGN_PARAGRAPH.LEFT)
    bullets(doc, [
        "Drift detectors: ADWIN and Page-Hinkley, one per class, on the ensemble's errors.",
        "An ensemble with class-weighted voting, the weights coming from each member's per-class recall.",
        "A member replacement policy triggered by detected drift.",
        "Evaluation on synthetic streams with known drift points and on credit-card fraud and CIC-IDS2017 replayed "
        "as streams, against no resampling, random oversampling and the batch KD-tree baseline, in a Kafka and Spark "
        "Structured Streaming pipeline.",
    ], style="List Number")


def related_work(doc):
    heading(doc, "1.1 Related work", 2)
    paragraphs = [
        "Our literature survey covers 23 papers published between 2024 and 2026, grouped by theme; each is described "
        f"by what its abstract reports. The base paper by Sleeman et al. {cite('base')} proposes a KD-tree based "
        "classifier and a variant of the SMOTE algorithm for the Spark platform, which work with binary and "
        "multi-class imbalanced data; its experiments ran on Amazon Web Services. It trains on a static data set.",

        f"**Drift detection.** Lukats et al. {cite('lukats')} review ten fully unsupervised drift detectors, evaluate "
        "seven of them on eleven real-world streams and recommend three, depending on the target metric. Mahdi et al. "
        f"{cite('mahdi')} give a roadmap of drift detection and adaptation, from its history to open challenges. "
        f"Alencar et al. {cite('alencar')} survey and test drift detectors on streams whose labels arrive late or "
        f"never, the setting of our follow-up F2. Seth et al. {cite('seth')} combine an adaptive random forest with "
        "Hoeffding bounds and a moving-average test for intrusion detection on evolving traffic. Guerrero Cano et al. "
        f"{cite('guerrero')} adapt Very Fast Decision Trees before a drift has hurt the classifier, which helped most "
        f"under incremental drift. Eliades and Papadopoulos {cite('eliades')} detect drift with an ensemble of "
        "inductive conformal martingales using new betting functions.",

        f"**Online ensembles.** DeepStreamEnsemble {cite('chambers')} gives deep networks drift detection and "
        f"adaptation, using their activations and streaming classifiers. DCOE-AL {cite('yu')} builds an ensemble of "
        "one-class learners over density clusters, with active learning for drift under label scarcity. HEF-IDS "
        f"{cite('lin')} joins active drift detection with passive adaptation: it balances each chunk by hybrid "
        "sampling, builds a sub-ensemble per chunk, combines them by weighted voting, and keeps informative samples in "
        "a buffer for training after a detected drift.",

        f"**Imbalanced streams.** ICIL {cite('usman')} targets virtual drift with class imbalance and uses a weighted "
        "voting ensemble whose weights follow the members' recent performance, the idea closest to our recall "
        f"weighting. MinoRare {cite('farooq')} weights rare minority instances by their neighbourhood density and "
        f"removes outdated classifiers from its pool. SAEM {cite('palli')} monitors feature-level change, trains a "
        "background ensemble on the changed features and gives minority instances higher weight from the current "
        f"imbalance ratio. ARWE {cite('zhang')} combines Poisson resampling guided by the imbalance rate with a drift "
        f"warning stage and weights based on Hellinger distance and accuracy. Sharief et al. {cite('sharief')} "
        "review binary and multi-class imbalance handling with concept drift for batch and streaming IoT data.",

        f"**Oversampling.** RUEO {cite('nouri')} is an ensemble for imbalanced streams that judges its members by an "
        f"imbalance-specific criterion and oversamples the training data. Mujahid et al. {cite('mujahid')} compare "
        "SMOTE, SVM-SMOTE, Borderline-SMOTE, K-means SMOTE and ADASYN on imbalanced text data. EB-SMOTE "
        f"{cite('sun')} oversamples both classes near the borderlines to produce more informative synthetic samples. "
        "We use plain random oversampling inside each micro-batch instead, as the project brief requires.",

        f"**Streaming platforms.** Shrigondekar et al. {cite('shrigondekar')} describe ten years of Spark Structured "
        "Streaming at Databricks: micro-batch pipelining, which raised throughput by almost three times, support for "
        f"more sources, a flexible state API and access control. Khattach et al. {cite('khattach')} build an "
        "end-to-end IoT analytics architecture with Kafka for ingestion and Spark for batch and stream processing, "
        "feeding a machine-learning pipeline.",

        f"**Big-data imbalance.** SD_DeTE {cite('garcia')} learns decision-tree ensembles on several distributed "
        "smart-data versions of an imbalanced big data set, including clustering-based random oversampling, and "
        f"outperformed random forest on 21 data sets. Talukder et al. {cite('talukder')} use random oversampling, "
        "stacking feature embedding and PCA for intrusion detection on large data sets, CIC-IDS2017 among them. "
        f"Kennedy et al. {cite('kennedy')} synthesise class labels with an autoencoder for highly imbalanced "
        "credit-card fraud data.",

        "None of the 23 papers combines per-class drift detectors, drift-triggered member replacement and "
        "recall-weighted voting in a Kafka and Spark Structured Streaming system, and none compares such a method "
        "with the base paper's KD-tree oversampling retrained in batches. This project does both, and tests each "
        "part on its own.",
    ]
    for text in paragraphs:
        para(doc, text)


def methodology(doc):
    heading(doc, "2. Methodology", 1)
    draw_block_diagram(DIAGRAM)
    figure(doc, DIAGRAM, "Block diagram of the proposed system")
    para(doc, "A producer replays a prepared stream into Kafka in time order. Spark Structured Streaming "
              f"{cite('armbrust')} cuts it into micro-batches of 1,000 rows and hands each one to the driver, which "
              "runs the learning pipeline in a fixed order. Every batch is predicted and scored before it is used "
              "for anything else (prequential evaluation), so no row is ever predicted by a model that has seen it. "
              "The learning code is a plain Python package with no Spark or Kafka imports; a local runner calls the "
              "same steps, which lets the Spark system be checked row for row against the local results.")

    heading(doc, "2.1 Online ensemble and oversampling", 2)
    para(doc, "The ensemble has 10 members, each an incremental logistic regression (scikit-learn's SGDClassifier "
              "with partial_fit) with a constant learning rate of 0.01. After prediction, each member trains on the "
              "batch after random oversampling: minority rows are duplicated, with replacement, until the two "
              "classes are equal (1:1). A batch with no minority row borrows from a buffer of the latest 100 "
              "minority rows. Oversampling touches training data only, never the rows being predicted or scored. "
              "Members differ only by their random seed and oversampling draw.")

    heading(doc, "2.2 Per-class drift detectors and the ratio detector", 2)
    para(doc, f"Drift is detected with ADWIN {cite('adwin')} (variant C) or Page-Hinkley {cite('page')} (variant D), "
              "from the river library. There is one detector per true class, fed record by record with the "
              "ensemble's 0/1 errors on that class, so the rare class has its own detector instead of being averaged "
              "away. Only rising error raises an alarm. The detectors say when to act; a separate step estimates "
              "where the change began, as the most likely split of the stored errors into two constant rates, and "
              "this estimate may reach back at most 50 minority records. A separate ratio detector (ADWIN on whether "
              "each record is a minority record) watches the class ratio. Its alarms are only logged and never clear "
              "rows or replace members, and the results report drift alarms and ratio alarms separately. Detector "
              "settings were tuned on seeds 0-7 and checked on seeds 20-27.")

    heading(doc, "2.3 Member replacement and old-row clearing", 2)
    para(doc, "On a drift alarm the method first clears the buffered minority rows from before the estimated change "
              "point, then replaces the worst 3 of the 10 members by recent G-mean. New members train on "
              "post-change records only, up to the size of the initial warm-up. If, 30 minority records later, "
              "G-mean is still below 90% of its level before the change, 3 more are replaced, once per alarm. Every "
              "variant that reacts to an alarm clears old rows the same way, so variant H (clearing only) isolates "
              "the effect of replacing members.")

    heading(doc, "2.4 Recall-weighted voting", 2)
    para(doc, "For each member m and class c the method keeps a recall r[m, c] with exponential fading (0.99), "
              "updated only when a record of class c arrives, so the majority cannot dilute the minority's weight. "
              "A member's vote for class c counts r[m, c], and the class with the largest total wins. A new member "
              "starts from the survivors' average recall, counted as 5 records of each class. Variant B replaces this "
              "with equal votes.")

    heading(doc, "2.5 Streaming system and fault tolerance", 2)
    para(doc, "Kafka runs as one broker with one partition per replay, which keeps the rows in order, and Spark runs "
              "in local[N] mode in Docker. foreachBatch may deliver a batch again after a failure. After every "
              "micro-batch the driver saves the model state (members, recalls, detectors, buffer and the last applied "
              "batch ID) atomically, and on restart it skips any batch at or below that ID, so a killed run resumes "
              "and gives the same predictions as an uninterrupted one. The ensemble runs on the driver, because each "
              "batch depends on the model trained on all earlier batches: Spark provides ingestion, micro-batching "
              "and fault tolerance, not parallel learning. Follow-up F3 moved scoring to the executors.")

    heading(doc, "2.6 Methods compared", 2)
    caption_table(doc, "Methods compared")
    methods = [
        ["N", "Baseline 1, no resampling: A without oversampling"],
        ["A", "Baseline 2, random oversampling: 10 members, 1:1 oversampling, recall voting, no detector"],
        ["A10", "A with a 10-row minority buffer instead of 100"],
        ["B", "C with equal votes instead of recall voting"],
        ["C (ours)", "ADWIN per class; on a drift alarm, clear old rows and replace the worst 3 of 10; recall voting; "
                     "1:1 random oversampling"],
        ["D", "C with Page-Hinkley instead of ADWIN"],
        ["E", "Replacement on a fixed schedule matched to C's average, no detector"],
        ["H", "An ADWIN alarm clears old rows only; no replacement"],
        ["S", "One SGD model with oversampling; an ADWIN alarm replaces the model"],
        ["KF50", "Baseline 3, main batch baseline: the base paper's KD-tree SMOTE with a random forest (Spark ML's "
                 "defaults: 20 trees, depth 5), retrained every 50 batches on the latest warm-up-sized window"],
        ["KF", "The same forest, trained once on the warm-up (frozen reference)"],
        ["KK", "KD-tree SMOTE with the base paper's KD-tree classifier, trained once (our combination; frozen reference)"],
    ]
    grid(doc, ["Method", "Description"], methods, widths=[1300, 7726], bold_rows=[4])
    para(doc, "Step 3 also ran F (the same reaction placed at the true change point, a reference only) and G (C with "
              "the minority repeated at a fixed rate). The KD-tree baselines are a Python reimplementation of the "
              "base paper's Algorithms 1-4, checked against the authors' Scala code; no code was copied.")


def dataset(doc):
    heading(doc, "3. Dataset", 1)
    days = table("step4_data_checks.md", "CIC-IDS2017")
    total = row(days, "**all**")
    caption_table(doc, "Datasets")
    grid(doc, ["Dataset", "Link", "Used in the project"], [
        ["Credit-card fraud (ULB), OpenML 1597", "https://www.openml.org/d/1597",
         f"284,807 transactions, 492 frauds; two streams: control and injected drift {cite('dalpozzolo', 'openml')}"],
        ["CIC-IDS2017, corrected CNS2022 version",
         "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip",
         f"{total['Rows']} flows over five days; three streams: natural, thinned, and thinned with injected drift "
         f"{cite('sharafaldin', 'engelen', 'liu')}"],
        ["Synthetic streams (generated)", "bd24/data/synthetic.py in the repository",
         "Linear two-class streams at 1% and 0.2% minority with known drift points"],
    ], widths=[2300, 3700, 3026])

    heading(doc, "3.1 Description", 2)
    para(doc, "The credit-card data hold 284,807 card payments over two days, of which 492 are fraud (0.17%) "
              f"{cite('dalpozzolo')}. Features V1-V28 are PCA components released by the data's publisher; we add "
              f"log(1 + Amount), and Time is used only for ordering. We use the OpenML copy {cite('openml')}, which "
              "holds the same data as the Kaggle copy and needs no login.")
    para(doc, f"CIC-IDS2017 {cite('sharafaldin')} holds labelled network flows from five working days. We use the "
              f"corrected version of Liu et al. {cite('liu')}, which follows the problems found by Engelen et al. "
              f"{cite('engelen')}: recreated flows, corrected labels and UTC timestamps. It has {total['Rows']} flows, "
              f"{total['Attacks']} of them attacks ({total['Attack rate']}). Attacks are not rare overall, but they "
              "arrive in blocks: password guessing on Tuesday, denial of service on Wednesday, web attacks and "
              "infiltration on Thursday, and botnet, port scan and DDoS on Friday. The first flow of each attack type "
              "is a real change point, used only for evaluation.")
    para(doc, "The synthetic streams of Step 3 have a linear class boundary, at 1% minority (60,000 rows) and 0.2% "
              "minority (300,000 rows). Each has one drift at its midpoint: abrupt or gradual, at three severities "
              "that change the minority only or as a drift of both classes; there are also an imbalance shift and a "
              "stream without drift.")

    heading(doc, "3.2 Preprocessing", 2)
    bullets(doc, [
        "**Order and warm-up.** Rows are replayed in time order in batches of 1,000. The warm-up is the first 20% "
        "of rows for credit card (57,000 rows, 157 frauds) and, for CIC-IDS2017, Monday through the batch holding "
        "the last FTP-Patator flow (458,000 rows, 3,972 attacks). Models train on the warm-up without being scored.",
        "**Scaling on the warm-up only.** Constant columns are dropped, infinite and missing values are replaced by "
        "the warm-up median, skewed values get a signed log, and features are standardised with warm-up means and "
        "standard deviations. Nothing fitted uses later rows.",
        "**Removed columns (CIC-IDS2017).** id, Flow ID, Src IP, Src Port, Dst IP, Dst Port, Timestamp, Label and "
        "Attempted Category, because addresses, ports and times can identify an attack without learning it. Three "
        "flag columns constant in the warm-up were also dropped, leaving 79 features. Flows labelled \"Attempted\" "
        "count as benign, as the dataset's authors advise.",
        "**Thinning.** In the thinned CIC-IDS2017 stream every benign row is kept, and each attack type is sampled "
        "with the replay's seed to about 1% of the rows in its own time span (types under 100 flows are kept whole).",
        "**Injected drift.** From a logged row to the end of the stream, the 4 features with the largest gap between "
        "the class means in the warm-up are rotated by one place: on credit card just after the middle fraud of the "
        "scored part, and on the thinned CIC-IDS2017 stream at its middle scored attack. Each injected stream has an "
        "uninjected control with the same rows.",
        "**Duplicates.** Duplicate rows (385,121 in CIC-IDS2017 and 9,144 in credit card) are counted and kept, "
        "because identical flows or payments are separate events in a stream. Scores on first-appearance rows only "
        "are also reported.",
        "**Replays.** Each of 15 replays skips a random 0-10% of the rows at the start, keeps a random 90% of the "
        "rest in order, and draws its own thinning, drift position and model seeds, identically for every method.",
    ])


def setup_section(doc):
    heading(doc, "4. Experimental Setup", 1)
    env = json.loads((RESULTS / "step5_environment.json").read_text(encoding="utf-8"))
    about = json.loads((RESULTS / "step4_full_about.json").read_text(encoding="utf-8"))
    measured = (RESULTS / "step5_measurements.md").read_text(encoding="utf-8")
    kafka = re.search(r"Kafka (\d+\.\d+\.\d+)", measured).group(1)
    spark = re.search(r"Spark (\d+\.\d+\.\d+)", measured).group(1)
    container_python = re.search(r"Python (\d+\.\d+\.\d+)", measured).group(1)
    gib = 2**30
    packages = ", ".join(f"{k} {v}" for k, v in about["packages"].items())
    caption_table(doc, "Software and hardware")
    grid(doc, ["Item", "Value"], [
        ["CPU", f"{env['host']['cpu']}, {env['host']['logical_cpus']} logical CPUs"],
        ["Memory", f"{env['host']['ram_bytes'] / gib:.1f} GiB RAM"],
        ["Operating system", f"Windows 11 (reported by Python as {env['host']['os']})"],
        ["Local runs (Steps 3-4, F1-F2)", f"Python {about['python']}; {packages}"],
        ["Docker", f"{env['docker']['operating_system']} {env['docker']['server_version']} on WSL 2 (kernel "
                   f"{env['docker']['kernel']}); {env['docker']['ncpu']} CPUs and "
                   f"{env['docker']['mem_total_bytes'] / gib:.2f} GiB visible"],
        ["Streaming (Step 5, F3)", f"Kafka {kafka} (one broker), Spark {spark} in local[N] mode, driver memory 2 GB, "
                                   f"Python {container_python} in the image"],
        ["Code of the Step 5 measurements", step5_commits()],
    ], widths=[2600, 6426])

    f1_final = csv_rows("followup_f1_final_runs.csv")
    f1_tune = len(csv_rows("followup_f1_tuning_runs.csv"))
    f1_reused = sum("Step 4" in r["label"] for r in f1_final)
    f1_new = len(f1_final) - f1_reused
    f2 = csv_rows("followup_f2_runs.csv")
    f2_reused = sum(r["method"] == "KF50" and r["delay"] == "0" and r["seed"] != "100" for r in f2)
    f2_new = len(f2) - f2_reused
    runs = [
        ["Step 3: synthetic streams", "100-114", thousands(len(csv_rows("final_runs.csv"))),
         "11 variants × 15 seeds × 20 streams"],
        ["Step 4: real data", "100-114", thousands(len(csv_rows("step4_full_runs.csv"))),
         "15 replays × 59 variant-stream pairs"],
        ["Step 5: parity, main runs", "0, 100-102", thousands(len(csv_rows("step5_parity.csv"))),
         "C, A and H on five streams, Spark against Step 4"],
        ["Step 5: speed and latency", "100-102", thousands(len(csv_rows("step5_measurements.csv"))),
         "cores, state saving, micro-batch size, live producer"],
        ["F1: precision on credit card", "0-7, then 100-114", f"{f1_tune} + {f1_new}",
         f"tuning: A and C, 5 settings, 2 credit streams, 8 seeds; final: A and C at 1:20, 2 streams, 15 replays, "
         f"compared with {f1_reused} Step 4 runs reused unchanged (A, C, N and KF50)"],
        ["F2: delayed labels", "100-114", thousands(f2_new),
         f"label delay k = 0, 10,000 and 50,000 rows; {f2_reused} more are Step 4 runs reused unchanged "
         "(KF50 at k = 0, seeds 101-114)"],
        ["F3: distributed scoring", "0, 100",
         f"{len(csv_rows('followup_f3_parity.csv'))} + {len(csv_rows('followup_f3_throughput.csv'))}",
         "parity, then throughput at 1, 2 and 4 cores"],
    ]
    caption_table(doc, "Runs")
    grid(doc, ["Experiment", "Seeds", "Runs", "What varies"], runs, widths=[2700, 1500, 1100, 3726])
    para(doc, "Seeds 0-7 were used for tuning and 20-27 for validation; every reported result uses seeds 100-114, "
              "each run once. Before each final run, its plan (data, variants, metrics, comparisons and decision "
              "rules) was written and committed and the code was tagged, and nothing was tuned on the real data. On "
              "real data a seed selects a replay. Replays share most of their rows, so they are not independent "
              "samples: we report the median with the minimum and maximum over the 15 replays, and paired differences "
              "within each replay with the number of replays above and below zero, without p-values.")
    para(doc, "Metrics: prequential G-mean, the square root of minority recall times specificity over all scored "
              "rows, each row predicted before it is learned; minority (attack or fraud) recall; precision, false "
              "positives and false alerts per positive caught; on CIC-IDS2017 a post-drift G-mean, the mean over "
              "attack types of the G-mean on each type's first 100 scored flows; the G-mean lost to an injected drift "
              "against its control; recovery time; throughput; and micro-batch and end-to-end latency. Accuracy is "
              "not reported, as it is misleading on data this imbalanced. On the synthetic streams the primary metric "
              "is the G-mean on fresh records of the current concept over the 200 minority records' worth of rows "
              "after the drift.")


def results(doc):
    heading(doc, "5. Results and Discussion", 1)
    streams = [("credit_control", "Credit card"), ("cic_natural", "CIC natural"), ("cic_thinned", "CIC thinned")]

    # ---- 5.1 synthetic
    heading(doc, "5.1 Synthetic streams (Step 3)", 2)
    head = table("final_tables.md", "Headline comparisons: G-mean after the drift, averaged")
    second = table("final_tables.md", "Secondary comparisons: G-mean after the drift, averaged")
    descr = table("final_tables.md", "Descriptive comparisons")
    meaning = {"C-A": "full method against no detector", "H-A": "clearing old rows only, against no detector",
               "C-H": "value of replacing members", "C-S": "ensemble against one model",
               "C-A10": "against keeping only 10 old rows", "C-B": "recall voting against equal votes",
               "C-E": "drift-triggered against a fixed schedule", "C-D": "ADWIN against Page-Hinkley",
               "A-N": "oversampling against none"}
    rows = []
    for pair in meaning:
        source = head if pair in ("C-A", "H-A", "C-H", "C-S", "C-A10") else second if pair in ("C-B", "C-E", "C-D") else descr
        cells = {r[1]: r for r in source[1] if r[0] == pair}
        out = [f"{pair}: {meaning[pair]}"]
        for ratio in ("1.0%", "0.2%"):
            r = cells[ratio]
            out.append(f"{r[2]} ({r[3]}); {r[5] if r[5] != '-' else 'descriptive only'}")
        rows.append(out)
    para(doc, f"Table {Counter.table + 1} gives each comparison as the paired difference in G-mean after the drift, averaged over the 8 "
              "drift streams within each seed, with its 95% interval, the seeds higher and lower, and the label from "
              "the rule fixed in the plan (\"practically equal\" when the interval lies within ±0.005).")
    caption_table(doc, "Synthetic streams, seeds 100-114: paired differences in G-mean after the drift")
    grid(doc, ["Comparison", "1% minority", "0.2% minority"], rows, widths=[2900, 3063, 3063])
    figure(doc, RESULTS / "report_final_gmean_0.002.png", "G-mean on fresh records at 0.2% minority, mean over seeds "
           "100-114, for A, H, C and S on the ten synthetic streams; dashed line: true drift; ticks: alarms of C")
    para(doc, "Reacting to drift helps when the minority is very rare: at 0.2%, C beats A by +0.0120 in 15 of 15 "
              "seeds, most under abrupt severe drift. But the gain comes from clearing old rows, not from replacing "
              "members or from recall voting: H, which only clears, beats A by +0.0139, while C is slightly below H "
              "(−0.0019, lower in 15 of 15), and recall voting is slightly below equal votes (C−B −0.0013). At 1% "
              "minority none of these differ in practice. Oversampling matters most by far: without it (N) the "
              "G-mean after the drift is lower by 0.4864 at 1% and 0.5895 at 0.2% (A−N).")
    para(doc, "Replacement and recall voting add nothing because the members are near-copies: they differ only by "
              "seed and oversampling draw and agree on 99.6% to 99.7% of records at 0.2%, so replacing 3 of 10 hardly "
              "changes the vote and their recalls are almost equal. Old minority rows matter only at 0.2%, where "
              "about 13.5% of 1,000-row batches have no minority row and fall back on the buffer; at 1% there is "
              "almost nothing to clear. One fixed mix of varied members, tried on the tuning seeds, performed worse, "
              "possibly because its members were already weaker before the drift. After abrupt severe drift at 0.2%, "
              "recovery took a median of 65 minority records for C against 120 for A. Here \"recovered\" means that "
              "the G-mean, having fallen below 95% of A's pre-drift level on the same seed, is back above it and "
              f"stays there for {HOLD} minority records' worth of rows ({thousands(round(HOLD / 0.002))} rows at "
              f"0.2%, {thousands(round(HOLD / 0.01))} at 1%).")

    # ---- 5.2 real data
    heading(doc, "5.2 Real data (Step 4)", 2)
    variants = ["N", "A", "A10", "B", "C", "D", "E", "H", "S", "KF50", "KF", "KK"]
    scores = {s: table("step4_full.md", s, "Scores") for s, _ in streams}
    rows = []
    for v in variants:
        r = [v] + [row(scores[s], v)["prequential_gmean"] for s, _ in streams]
        r += [median_only(row(scores[s], v)["post_drift_gmean"]) for s in ("cic_natural", "cic_thinned")]
        rows.append(r)
    caption_table(doc, "Real data, replays 100-114: prequential G-mean, median [min, max], and post-drift G-mean "
                       "(median)")
    grid(doc, ["Method", "Credit card", "CIC natural", "CIC thinned", "Post-drift, natural", "Post-drift, thinned"],
         rows, widths=[850, 2000, 2000, 2000, 1088, 1088], bold_rows=[variants.index("C")])
    figure(doc, RESULTS / "report_step4_gmean.png", "Prequential G-mean per replay (dots) and median (bar) for every "
           "method on the five real-data streams", max_height_in=2.7)

    runtime = table("step4_full.md", "cic_natural", "Runtime")
    kf, c_run = row(runtime, "KF50"), row(runtime, "C")
    kf_retrain = thousands(round(float(median_only(kf["retraining s"]))))
    kf_total = thousands(round(float(median_only(kf["total s"]))))
    lo, hi = kf["total s"].split(" [")[1].rstrip("]").split(", ")
    kf_range = f"{thousands(round(float(lo)))}-{thousands(round(float(hi)))}"
    c_total = round(float(median_only(c_run["total s"])))
    fp_per_tp = {}  # full-precision medians from the per-run records (the markdown table rounds to 0.001)
    for r in csv_rows("step4_full_runs.csv"):
        if r["fp_per_tp"] == "":  # no true positives (KF on CIC)
            continue
        fp_per_tp.setdefault((r["stream"], r["variant"]), []).append(float(r["fp_per_tp"]))
    fp_per_tp = {k: statistics.median(v) for k, v in fp_per_tp.items()}
    caption_table(doc, "C against the batch KD-tree baseline KF50 (medians over 15 replays)")
    rows = []
    for s, label in streams:
        prec = table("step4_full.md", s, "Precision and false alerts")
        gain = row(table("step4_full.md", s, "Paired differences: prequential_gmean"), "C-KF50")
        for v in ("C", "KF50"):
            sc, pr = row(scores[s], v), row(prec, v)
            rows.append([label, v, median_only(sc["prequential_gmean"]), median_only(sc["positive_recall"]),
                         median_only(pr["precision"]), sig2(fp_per_tp[s, v]),
                         f"{gain['median']} ({gain['>0']} / {gain['<0']})" if v == "C" else ""])
    grid(doc, ["Stream", "Method", "G-mean", "Recall", "Precision", "False alerts per positive caught",
               "C − KF50 in G-mean (replays higher / lower)"], rows, widths=[1250, 950, 900, 900, 1000, 1500, 2526],
         bold_rows=[0, 2, 4], keep=True)
    para(doc, "**Oversampling and online updating clearly beat the batch baselines.** Oversampling against none "
              "(A−N) raises the prequential G-mean by +0.061 on credit card and +0.106 on CIC thinned, and the "
              "post-drift G-mean on CIC natural by +0.305, in 15 of 15 replays. C beats KF50 on G-mean and recall in "
              "15 of 15 replays on every stream. The gap is small on credit card (+0.0201), where one concept holds "
              "throughout, and large where new attack types arrive (post-drift G-mean +0.299 on CIC natural and "
              "+0.435 on CIC thinned). This comparison does not isolate the method: C learns from every 1,000-row "
              "batch while KF50 refits only every 50 batches, and KF50 was not tuned (Spark ML's defaults), while "
              "the ensemble's settings were tuned on seeds 0-7. It shows what online updating gains over this "
              "retraining schedule, not a property of KD-tree oversampling at its best settings. "
              f"It also costs far less: on CIC natural KF50 spends a median of {kf_retrain} s per replay retraining "
              f"({kf_total} s in total, {kf_range} s across replays), while C's whole run takes {c_total} s; these "
              "runtimes are rough, because the machine was under memory pressure throughout the run.")
    para(doc, "**The price is false alerts.** KF50 has far higher precision on credit card (0.739 against 0.086): C "
              "raises about 11 false alerts per fraud caught (10.7), KF50 about one per three frauds caught, but it "
              "misses more frauds. On CIC natural C has about four times KF50's false positives, both small next to "
              "about 450,000 attacks. On CIC thinned KF50 misses so many attacks that C's precision is higher (0.385 "
              "against 0.286). The low precision on credit card comes from oversampling to 1:1 on data with 0.17% "
              "fraud; follow-up F1 (Section 5.3) tests lower ratios. The frozen KF scores 0 on CIC-IDS2017, because "
              "the only attacks in its warm-up are FTP-Patator, and KK's CIC results are artifacts of tied split "
              "values and its one-leaf search, so neither is a serious competitor.")
    figure(doc, RESULTS / "report_step4_post_drift.png", "Post-drift G-mean on CIC-IDS2017 per replay: the mean over "
           "attack types of the G-mean on each type's first 100 scored flows", max_height_in=2.2)

    caption_table(doc, "Drift handling on real data: paired differences, median (replays higher / lower)")
    rows = []
    for pair, meaning_ in (("C-A", "reacting to drift"), ("C-H", "replacing members"), ("C-B", "recall voting"),
                           ("C-E", "drift-triggered against a fixed schedule")):
        r = [f"{pair}: {meaning_}"]
        for s, metric in (("credit_control", "prequential_gmean"), ("cic_thinned", "prequential_gmean"),
                          ("cic_natural", "prequential_gmean"), ("cic_natural", "post_drift_gmean")):
            d = row(table("step4_full.md", s, f"Paired differences: {metric}"), pair)
            r.append(f"{d['median']} ({d['>0']} / {d['<0']})")
        rows.append(r)
    grid(doc, ["Comparison", "Credit card", "CIC thinned", "CIC natural", "CIC natural, post-drift"], rows,
         widths=[2700, 1580, 1580, 1580, 1586])
    nat = row(scores["cic_natural"], "C")
    para(doc, "**Drift-triggered replacement does not help on real data.** C and A are practically equal on credit "
              "card and CIC thinned, and on CIC natural C is worse than A in 15 of 15 replays (post-drift G-mean "
              "−0.0620). The detectors were designed for rare minorities (0.2-1%), but CIC natural has 24% attacks, "
              "which start and stop in bursts. C's drift detectors raise a median of "
              f"{short_counts(nat['drift_alarms'])} drift alarms per replay, and C replaces members "
              f"{short_counts(nat['replacements'])} times, almost once per alarm; the ratio detector adds "
              f"{short_counts(nat['ratio_alarms'])} alarms, which are only logged. A likely mechanism, not tested, is "
              "that each replacement throws away members that had learned earlier attack types: C−H is −0.0545 in "
              "post-drift G-mean, and a fixed schedule with fewer replacements (E) does better than C. Recall voting "
              "again adds nothing: the median of C−B is within ±0.0001 except in post-drift G-mean on CIC natural "
              "(−0.0055).")
    drift = table("step4_full.md", "cic_thinned_drift", "Injected drift")
    para(doc, "On credit card the injected drift was mild (drift cosine 0.988): most runs showed no drop at all, and "
              "with about 145 frauds on each side nothing can be compared. On CIC thinned it was stronger (cosine "
              "0.811): methods lost 0.016-0.028 G-mean against the control, and every variant recovered in all 15 "
              f"replays (C: {row(drift, 'C')['recovery']}). Recovery took from about 50 to 1,178 positives within one "
              "variant, set by which attack type followed the drift rather than by the method. Here \"recovered\" "
              "means that the G-mean over the latest 50 positives is back at 95% of the run's own pre-drift level "
              "after falling below it. Scores on first-appearance rows are within about 0.01 of the full scores, so "
              "duplicates do not inflate them.")

    # ---- 5.3 F1
    heading(doc, "5.3 Precision trade-off (follow-up F1)", 2)
    f1 = table("followup_f1.md", "Final", "credit_control")
    keep = [("C (R20)", "C at 1:20 (follow-up)"), ("C (Step 4, 1:1)", "C at 1:1 (Step 4)"),
            ("KF50 (Step 4)", "KF50 (Step 4)"), ("N (Step 4)", "N (Step 4)")]
    rows = [[label] + [row(f1, key)[c] for c in ("G-mean", "Recall", "Precision", "False alerts per fraud caught")]
            for key, label in keep]
    caption_table(doc, "Follow-up F1 on credit card (control), replays 100-114: median [min, max]")
    grid(doc, ["Method", "G-mean", "Recall", "Precision", "False alerts per fraud caught"], rows,
         widths=[1500, 1900, 1900, 1900, 1826], bold_rows=[0])
    para(doc, "On the tuning seeds, lowering the oversampling ratio traded a little recall for much higher "
              "precision. The rule fixed in advance (G-mean within 0.02 of the best, then the highest precision) "
              "chose 1:20, which was then run once on seeds 100-114. Against its own 1:1 setting, C at 1:20 cuts the "
              "false alerts per fraud caught from 10.7 to 1.3 (precision 0.086 to 0.437) for 0.011 G-mean (paired "
              "median). It "
              "still has higher G-mean and recall than KF50 in 15 of 15 replays, but lower precision: the gap narrows "
              "from about 0.65 to about 0.30 and does not close. 1:20 was the most extreme ratio tested, the tuning "
              "and final replays share most of their rows, and F1 covers credit card only.")
    figure(doc, RESULTS / "report_f1_pr.png", "Precision against fraud recall on credit card for C at each "
           "oversampling setting, KF50 and N; filled points: seeds 100-114; hollow points: tuning seeds only")

    # ---- 5.4 F2
    heading(doc, "5.4 Delayed labels (follow-up F2)", 2)
    rows = []
    for stream, label in (("credit_control", "Credit card"), ("cic_thinned", "CIC thinned")):
        t = table("followup_f2.md", stream)
        for method in ("A", "C", "KF50"):
            rows.append([label, method] + [next(x for x in t[1] if x[0] == method and x[1] == k)[2]
                                           for k in ("0", "10,000", "50,000")])
    caption_table(doc, "Follow-up F2: G-mean when labels arrive k rows late, median [min, max]")
    grid(doc, ["Stream", "Method", "k = 0", "k = 10,000", "k = 50,000"], rows, widths=[1400, 900, 2242, 2242, 2242],
         bold_rows=[1, 4])
    para(doc, "Here each row's label reaches the method only k rows after the row was predicted, while every "
              "prediction is still scored at once. On credit card, G-mean and recall barely move for any method and "
              "precision falls as k grows (C at k = 50,000: −0.044, lower in 15 of 15). On CIC thinned the delay hurts "
              "every method badly: at k = 10,000 the G-mean falls by 0.108 (A), 0.117 (C) and 0.229 (KF50) in paired "
              "medians, and at k = 50,000 by 0.512, 0.454 and 0.363. A test on the saved predictions supports, for most of the loss, the "
              "explanation that attack types arrive in bursts and a burst's labels come only after most of it has "
              "been scored. The ranking against KF50 holds in the median at every k, but on CIC thinned at "
              "k = 50,000 C is ahead in only 12 of 15 replays.")
    para(doc, "The audit found a bug that affected only C at k > 0: delayed batches updated the recall weights of "
              "members that had not voted on them. It was fixed and those 90 runs were rerun. The median moved by "
              "+0.002 G-mean, but single replays on CIC thinned at k = 50,000 moved by −0.21 to +0.11. Individual "
              "replays there are highly sensitive to small implementation details, so only the medians and the "
              "paired counts should be relied on.")
    figure(doc, RESULTS / "report_f2_bursts.png", "Attack recall in each attack block of CIC thinned against block "
           "length, for A, C and KF50 at k = 0, 10,000 and 50,000; dotted lines mark the two delays")

    # ---- 5.5 Step 5
    heading(doc, "5.5 Streaming system (Step 5)", 2)
    parity = (RESULTS / "step5_parity.md").read_text(encoding="utf-8")
    main_runs, main_same = re.search(r"Main runs \(.*?\): (\d+); identical: (\d+)", parity).groups()
    other_same, other_runs = re.search(r"checked the same way: (\d+) of (\d+) identical", parity).groups()
    restart = table("step5_restart.md", "")
    rows = []
    for s, label in streams:
        t = table("step5_measurements.md", f"{s}: variants")
        c = row(t, next(r[0] for r in t[1] if r[0].split()[0] == "C"))
        a = next(r for r in t[1] if r[0].split()[0] == "A")
        rows.append([label + (" †" if "†" in c["Variant"] else ""), c["Throughput rows/s"], a[1],
                     f"{median_only(c['Micro-batch ms, median'])} / {median_only(c['p95'])}",
                     median_only(c["median, batches with a replacement"])])
    caption_table(doc, "Spark throughput and micro-batch time, replays 100-102, local[1], 1,000-row micro-batches")
    grid(doc, ["Stream", "C rows/s, median [min, max]", "A rows/s", "C micro-batch ms, median / p95",
               "C micro-batches with a replacement, median ms"], rows, widths=[1400, 2050, 2050, 1700, 1826],
         note="† Runs flagged for memory pressure are kept and marked, not dropped.")
    passed = sum(1 for r in restart[1] if r[-1] == "passed")
    latency = table("step5_measurements.md", "C: end-to-end latency")
    lat = {r[0]: r[3] for r in latency[1] if r[1].startswith("50%")}
    para(doc, f"**Correctness.** All {main_same} of {main_runs} main parity runs and {other_same} of {other_runs} "
              "other runs give the same predictions as Step 4 on every row, with alarms and replacements at the same "
              f"rows. The restart test passed at all {passed} hard-kill points (inside a micro-batch, right after a "
              "replacement, halfway through writing the state file, and after the save but before Spark's commit): "
              f"each resumed run differed from the uninterrupted one on 0 of {restart[1][0][4]} rows.")
    speeds = [int(r[1].split(" [")[0].replace(",", "")) for r in rows]
    times = [int(r[3].split(" / ")[0]) for r in rows]
    para(doc, f"**Speed.** At 1,000-row micro-batches the full method processes {thousands(min(speeds))}-"
              f"{thousands(max(speeds))} rows/s (medians, Table {Counter.table}), bounded "
              "mainly by Spark's fixed cost per micro-batch: a query that only reads and decodes reaches 5,000-6,500 "
              f"rows/s, and the whole pipeline takes 32-66 ms of a {min(times)}-{max(times)} ms micro-batch. More cores do not help, as "
              "expected with the learning on the driver. Saving the state after every micro-batch costs about 3-6 ms. "
              "Larger micro-batches raise throughput (8,400-15,400 rows/s at 10,000 rows), but batch size is a frozen "
              "method setting, so those runs measure throughput only. With a live producer at half the measured "
              f"maximum, every stream keeps up, with median end-to-end latency of {lat['credit_control']}, "
              f"{lat['cic_thinned']} and {lat['cic_natural']} ms (credit card, CIC thinned, CIC natural); at 80%, "
              "credit card and CIC thinned fall behind. Everything ran on one laptop, so the absolute numbers describe "
              "this setup, not a cluster.")

    # ---- 5.6 F3
    heading(doc, "5.6 Distributed scoring (follow-up F3)", 2)
    f3 = table("followup_f3.md", "Throughput")
    rows = [[STREAM_NAMES[r[0]], r[1], r[2], r[3], r[4], r[5], r[-1]] for r in f3[1]]
    caption_table(doc, "Follow-up F3: scoring on the executors against driver mode, replay 100")
    grid(doc, ["Stream", "Cores", "Driver rows/s", "Distributed rows/s", "Ratio",
               "Trigger ms, median (driver / distributed)", "Flag"], rows, widths=[1500, 700, 1200, 1400, 800, 2126, 1300])
    para(doc, "Follow-up F3 broadcast the members every micro-batch and computed their votes on the executors with "
              "mapInPandas, keeping training on the driver. Predictions stayed identical to Step 4 in every run, but "
              "distributed scoring was slower than driver mode in all 9 runs (0.39-0.77 of driver throughput). "
              "Broadcasting takes about 5 ms; the cost is the extra Spark job per micro-batch, which replaces about 4 "
              "ms of scoring with 229-367 ms of reading and voting. More cores did not help, and with one run per "
              "setting the 12-21% drop from local[1] to local[4] is within run-to-run noise. At 1,000-row "
              "micro-batches, scoring is too small a share of the work to gain from distribution.")


def limitations(doc):
    heading(doc, "6. Limitations", 1)
    bullets(doc, [
        "**Spark does not parallelise the learning.** The ensemble runs on the driver; local[2] and local[4] gave no "
        "speed-up, and distributed scoring (F3) was slower than driver mode in all 9 runs.",
        "**Spark's fixed cost per micro-batch is the bottleneck, not the model**: a query that only reads and decodes "
        "is only 1.1-1.6 times faster than the full method.",
        "**Everything ran on one laptop** (i7-1355U, Docker limited to 4 GB), and six Step 5 runs are flagged for "
        "memory pressure; they are kept and marked.",
        "**Precision on credit card is low at 1:1 oversampling** (0.086, about 11 false alerts per fraud caught). A "
        "1:20 ratio raises it to 0.437 for 0.011 G-mean, still below KF50's 0.739.",
        "**The batch KD-tree baseline is a Python reimplementation, not the authors' Spark code.** KF50 used Spark "
        "ML's default forest and was not tuned, and KK's CIC results are artifacts of its approximate search.",
        "**Drift-triggered replacement and recall-weighted voting did not help**, on synthetic or real data, because "
        "the members are near-copies. On CIC natural the detectors raised a median of 111 drift alarms per replay "
        "(105-124), leading to a median of 105 replacements (97-113), and C was worse than A.",
        "**The credit-card injected drift was too mild** (cosine 0.988) to say anything about recovery.",
        "**Labels arrive with their rows in the main results.** F2 tested two fixed delays on two streams only; real "
        "fraud labels can take weeks, and their delay varies.",
        "**Replays are not independent samples**: they share most of their rows, so the ranges describe stability on "
        "these data sets, not on other banks or networks.",
    ])


def conclusion(doc):
    heading(doc, "7. Conclusion", 1)
    para(doc, "The project built an online ensemble with per-class drift detectors, drift-triggered member "
              "replacement and recall-weighted voting, ran it in a Kafka and Spark Structured Streaming system that "
              "matches the local runner row for row and survives hard kills, and tested each part under plans fixed "
              "before the final runs. The parts that work are random oversampling and online updating: they beat the "
              "base paper's KD-tree oversampling, as retrained here, on G-mean and recall wherever new attack types "
              "arrive, and on CIC natural C's whole run takes about a twentieth of the time KF50 spends retraining; and "
              "clearing old minority rows after a drift helps "
              "when the minority is very rare. The parts that do not are member replacement and recall voting: with "
              "members that are near-copies they add nothing, and with frequent, bursty attacks the detectors fire so "
              "often that replacement does harm. The gains cost precision, which a lower oversampling ratio recovers "
              "only in part.")
    para(doc, "The next steps are detectors suited to frequent, bursty positives; members that actually differ; a "
              "tuned batch baseline updated as often as the ensemble; lower oversampling ratios on CIC-IDS2017; larger "
              "micro-batches or distributed training on a real cluster; and varying label delays.")


def github(doc):
    heading(doc, "8. GitHub Repository", 1)
    para(doc, f"Repository: {GITHUB_URL} (final version: tag v1.0.1-final)")
    para(doc, "The repository holds all code, the tests, the plans written before each run, every results table and "
              "figure, the audit and the generator of this report. The data are not in it: docs/DATA.md gives the "
              "sources, checksums and download commands.")
    para(doc, "Install with python -m pip install -r requirements.txt and python -m pip install --no-deps -e ., and "
              "run the tests with python -m pytest -q. python -m bd24.runners.local compares methods on a synthetic "
              "stream, and python -m bd24.eval.realdata report full rebuilds the Step 4 tables from the saved runs. "
              "For the streaming system, start Kafka with docker compose up -d kafka, build the Spark image with "
              "docker compose --profile jobs build spark, and run python -m bd24.eval.step5 parity. "
              "python scripts/make_report.py rebuilds this report; README.md lists every step.")
    caption_table(doc, "Project files")
    grid(doc, ["File", "Purpose"], [
        ["bd24/core/", "Ensemble, voting, oversampling, detectors, replacement, metrics and the pipeline (no Spark)"],
        ["bd24/data/", "Synthetic streams, dataset loading, preparation on the warm-up, drift injection"],
        ["bd24/baselines/", "KD-tree SMOTE, KD-tree classifier and the retrained batch baselines"],
        ["bd24/runners/", "Local runner, Kafka producer and the Spark Structured Streaming job"],
        ["bd24/eval/", "Experiments, scoring and report stages for Steps 3-5 and follow-ups F1-F3"],
        ["tests/", "Unit and integration tests"],
        ["docker-compose.yml, docker/", "Kafka and Spark containers"],
        ["docs/", "Architecture, plans, results, limitations, audit, reference check and this report"],
        ["results/", "Results tables, per-run CSV files and figures"],
        ["scripts/", "Report generator, number check and viva demo"],
    ], widths=[2700, 6326])


def appendix(doc):
    heading(doc, "Appendix: Reproducibility and audit", 1)
    para(doc, "Every package is pinned in requirements.txt (Python 3.10), and the Spark image pins the same core "
              "versions; row-for-row parity needs these exact versions. Each replay is built once and saved, so every "
              "method reads identical rows; runs are seeded and repeat exactly; and every table is computed from the "
              "saved runs by the same scoring code for every method.")
    para(doc, "Before the report, the project was audited. Two independent reviews looked for data leakage, unfair "
              "baselines, tuning on reporting seeds, unsupported claims and bugs; a script matched the numbers in the "
              "results documents against the results files; and a fresh clone was installed from the pinned versions, "
              "its tests run and every table regenerated and compared. No future or oracle information reaches any "
              "method, the evaluation is prequential, and only seeds 0-7 drove tuning. What was found and fixed:")
    bullets(doc, [
        "**R1, alarm counts.** The alarm counts from Step 4 on had included the class-ratio alarms, which are only "
        "logged. They were split off from the saved runs without rerunning: on CIC natural, C has a median of 111 "
        "drift alarms and 723 ratio alarms per replay, not \"about 840 alarms\". No prediction or score changed.",
        "**R7, a bug in follow-up F2.** Delayed batches updated the weights of members that had not voted on them. "
        "After the fix the 90 affected runs were rerun: credit card practically unchanged; CIC thinned +0.002 G-mean "
        "in the median, single replays at k = 50,000 −0.21 to +0.11. No conclusion changed.",
        "**R8, R9.** A missing or failed F2 run could be silently replaced or counted as finished; both now stop with "
        "an error.",
        "**Wording and numbers.** Claims were matched to the evidence (the C−KF50 caveats, shared replays, untested "
        "mechanisms marked as such), and six numbers were corrected, none changing a conclusion.",
    ])
    para(doc, "After the fixes, the tests pass (230 passed, 1 skipped; the skipped test needs PySpark and passes in the "
              "Spark image) in the repository and in a fresh clone, and the number check finds no mismatches.")


def references(doc):
    heading(doc, "References", 1)
    for i, (_, text, doi) in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(f"[{i}] {text} https://doi.org/{doi}")
        run.font.size = Pt(11)


def main() -> None:
    doc = Document()
    setup(doc)
    report_figures()
    title_page(doc)
    problem_id(doc)
    related_work(doc)
    methodology(doc)
    dataset(doc)
    setup_section(doc)
    results(doc)
    limitations(doc)
    conclusion(doc)
    github(doc)
    appendix(doc)
    references(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}: {Counter.table} tables, {Counter.figure} figures, "
          f"{len(REFERENCES)} references")


if __name__ == "__main__":
    main()
