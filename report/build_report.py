"""Builds the final project report as Word (.docx, Times New Roman 12 pt) and PDF (via LibreOffice).
python report/build_report.py
Every figure and table is a real output: notebook figures and output tables (notebook_screenshots.js), my leaderboard
screenshot, and charts drawn only from the leaderboard's hourly numbers (live_week_charts.py)."""
import os, subprocess
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")

AUTHOR = "Rama Akach"
NICKNAME = "Rama llama"
COURSE = "OPIM 5509: Introduction to Deep Learning, UConn"
PROFESSOR = "Dr. Dave Wanik"
DATE = "December 7, 2026"
LINKS = [("GitHub fork", "https://github.com/RamaAkach/energy-forecasting-dl"),
         ("Part 1 notebook", "https://colab.research.google.com/drive/1EOltwzHvtB1ovF19mE-5MRYtXN39LizC?usp=sharing"),
         ("Part 2 notebook", "https://colab.research.google.com/github/RamaAkach/energy-forecasting-dl/blob/main/notebooks/"
                             "FP2_Probabilistic_LSTM_Rama_Llama.ipynb")]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.75)
sec.top_margin = sec.bottom_margin = Inches(0.55)
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.paragraph_format.space_before, normal.paragraph_format.space_after = Pt(0), Pt(1)
normal.paragraph_format.line_spacing = 1.0
doc.styles["List Bullet"].font.name = "Times New Roman"


def add_runs(p, text, bold=False, size=None, italic=False):
    """**double stars** make bold runs inside a paragraph"""
    for i, part in enumerate(text.split("**")):
        if part:
            r = p.add_run(part)
            r.bold = bold or (i % 2 == 1)
            r.italic = italic
            r.font.name = "Times New Roman"
            if size:
                r.font.size = Pt(size)
    return p


def para(text="", bold=False, size=None, align=None, after=None, before=None):
    p = doc.add_paragraph()
    if text:
        add_runs(p, text, bold=bold, size=size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if before is not None:
        p.paragraph_format.space_before = Pt(before)
    return p


def heading(text):
    p = para(text, bold=True, before=4, after=1)
    p.paragraph_format.keep_with_next = True
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.left_indent = Inches(0.25)
    return p


def rule(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for k, v in {"w:val": "single", "w:sz": "6", "w:space": "1", "w:color": "444444"}.items():
        bottom.set(qn(k), v)
    bdr.append(bottom)
    pPr.append(bdr)


def hyperlink(p, text, url, size=None):
    """a real, clickable link (blue, underlined)"""
    r_id = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(a), "Times New Roman")
    color = OxmlElement("w:color"); color.set(qn("w:val"), "1F4E9A")
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single")
    rPr.extend([fonts, color, u])
    if size:
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2))); rPr.append(sz)
    r.append(rPr)
    t = OxmlElement("w:t"); t.text = text; r.append(t)
    h.append(r); p._p.append(h)


# ------------------------------------------------ page 1: the report ------------------------------------------------
para("Should Connecticut's Grid Operator Trust My Load Forecast?", bold=True, size=15,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
para(f"{AUTHOR}  |  Leaderboard nickname: {NICKNAME}", align=WD_ALIGN_PARAGRAPH.CENTER, after=0, size=11)
p = para(f"{COURSE}  |  Professor: {PROFESSOR}  |  {DATE}", align=WD_ALIGN_PARAGRAPH.CENTER, after=3, size=11)
rule(p)

heading("Summary")
para("My Keras model forecasts Connecticut's load for the next 24 hours with an 80% range (low to high).", after=0)
bullet("**Live (Nov 30 to Dec 4):** **3rd of 48** students, final CRPS skill **75.9%** (the #1 student 78.8%), ahead of the "
       "class median range (72.3%) and ISO New England (60.5%) (Figure 6).")
bullet("**2026 holdout test:** CRPS skill 0.741, versus 0.64 to 0.68 for the course notebooks (Table 2).")

heading("1. My Network and Why I Shipped It")
bullet("**Inputs:** the past week of load; for each next hour, the HRRR forecast at Bradley (temperature, dew point, "
       "humidity, wind, clouds, sunlight), the calendar and load anchors (same hour yesterday, last week, newest hour).")
bullet("**Layers and loss:** Conv1D + GRU(128) read the past week, a second GRU walks the next 24 hours, Dense layers give "
       "the 10th, 50th and 90th percentile; five networks are averaged in one model. Pinball loss, trained on HRRR "
       "forecasts as issued. Validation loss is lowest at epoch 9, then rises (overfitting, Figure 1): 12 epochs each.")
bullet("**Calibration and scores:** widen 1.45 puts 80% of 2025 hours inside (Figure 2). 2025 CRPS 58.6 MW (skill "
       "0.762); 2026 holdout 69.0 MW (skill 0.741, 78.5% inside) (Tables 1 and 2; Figures 3 and 4).")
bullet("**Why this model:** every idea was tested the same way (Table 4). Five networks (-5 MW), sunlight (-3 MW), GRU "
       "and the newest training data (-8 MW) won; airports, holiday flags and cloud-based sunlight lost or tied.")

heading("2. Live Results")
para("Final grading window (Figure 6): CRPS 40.8 MW and 79% of hours inside my range; average miss 53 MW one hour ahead and "
     "71 MW a day ahead, with a range about 220 to 250 MW wide. Yardsticks: class median CRPS 46.9 MW (92% inside, a "
     "wider ~300 MW range), ISO New England 66.8 MW and same hour yesterday 169.3 MW (no range, so CRPS = average "
     "miss). Figure 7 tracks every hour:", after=0)
bullet("**Did well:** one hour ahead, CRPS about 36 MW every day and 88% inside; 2nd by Tuesday (Figure 8).")
bullet("**Missed:** a day ahead (CRPS 46 MW, 77% inside): 60 to 70 MW low Monday and Tuesday, up to 240 MW high on "
       "Wednesday midday, better by Thursday and Friday (41 MW). Live I changed only settings, never the network (Table 5).")
bullet("**Test vs live:** 69.0 on the 2026 test (summer heat waves) vs 40.8 live; the weather forecast's cost shows by "
       "lead time: 36 MW one hour ahead vs 46 MW a day ahead.")

heading("3. What Drives It and Where It Fails")
bullet("**Top inputs (Figure 5):** temperature and dew point (~200 MW worse when shuffled), then hour of day, sunlight "
       "and the newest load: heating follows temperature, routines set the shape, solar cuts midday load.")
bullet("**Biggest under-forecasts (Table 3):** Jun 10, 2026, 2 PM, 1,000 MW low a day ahead (85\u00b0F heat beat the "
       "forecast); live, Nov 25, when HRRR ran 3 to 4\u00b0F too warm and forecast sun on a rainy day.")
bullet("**Biggest over-forecasts:** Jul 15, 2026, 7 PM, 1,000 MW high (a forecast hot evening that cooled to 78\u00b0F); "
       "live, Wed Dec 2 midday, 240 MW high when the sun came out against HRRR's cloud forecast.")

heading("4. Recommendation")
bullet("**Use my forecast** for the next few hours and for reserve planning: its low and high held the load 79% of hours.")
bullet("**Day ahead,** compare it with ISO's forecast and lean on ISO on holidays or uncertain weather. **Next:** a "
       "second weather source (NWS or more stations) and holiday inputs.")

p = para(after=0, before=3)
add_runs(p, "**Links:** ", size=10)
for i, (name, url) in enumerate(LINKS):
    if i:
        add_runs(p, "  |  ", size=10)
    hyperlink(p, name, url, size=10)

# ------------------------------------------------ appendix ------------------------------------------------
p = para("Appendix: Figures and Tables", bold=True, size=14, after=4)
p.paragraph_format.page_break_before = True
para("Every figure and table below is a real output: my Part 2 notebook's own figures and output tables, my leaderboard "
     "screenshot, and two charts drawn only from the leaderboard's hourly numbers for my model.", size=10, after=8)


def item(file, caption, width, new_page=False):
    """caption above (kept with the image), image centered"""
    cp = para(after=2)
    add_runs(cp, caption, size=10)
    cp.paragraph_format.keep_with_next = True
    cp.paragraph_format.page_break_before = new_page
    doc.add_picture(os.path.join(FIG, file), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.space_after = Pt(10)


item("nb_cell13_1.png", "**Figure 1.** Loss curve of one network (trained 2023-2024, validated on 2025): validation loss "
     "is lowest at epoch 9; after that the network overfits.", 3.6)
item("nb_cell16_2.png", "**Figure 2.** Calibrating the range on 2025: the lowest CRPS with at least 80% of hours inside "
     "is at widen 1.45.", 4.6)
item("nb_table_2025.png", "**Table 1.** 2025 validation (notebook Part 6 output).", 6.4)
item("nb_table_2026.png", "**Table 2.** The one look at 2026 (notebook Part 7 output).", 6.4)
item("nb_cell19_3.png", "**Figure 3.** 2026 holdout, actual vs expected load, 1 and 24 hours ahead (blue = inside the "
     "range, orange = outside).", 6.3)
item("nb_cell20_4.png", "**Figure 4.** The hottest week of 2026: my 80% range (blue band, issued 6 AM each day) against "
     "the actual load (black).", 6.5)
item("nb_cell21_5.png", "**Figure 5.** Permutation importance on 2026: how much worse the CRPS gets when one input is "
     "shuffled.", 4.6)
item("nb_table_misses.png", "**Table 3.** My biggest 2026 misses, worst hour of each day (notebook Part 7 output).", 6.2)
item("leaderboard_final_user.png", "**Figure 6.** The final-project grading window on the class leaderboard, Fri Dec 4, "
     "5:41 PM ET (my screenshot; other students' names blurred). Final frozen scores, through Fri 11 PM: CRPS skill "
     "75.9%, CRPS 40.8 MW, 79% inside, still 3rd.", 6.0)
item("live_week.png", "**Figure 7.** My live week, hour by hour, 1 hour and 24 hours ahead (drawn from the leaderboard's "
     "hourly numbers for my model; red dots = actual load outside my range).", 7.0)
item("live_race.png", "**Figure 8.** My CRPS skill and rank in the grading window each time I checked the leaderboard, "
     "next to the #1 student, the class median and ISO New England.", 5.6)
item("nb_your_turn.png", "**Table 4.** Every experiment I tried, including the ones that lost (notebook, Your turn).", 6.4)
para("**Table 5.** The settings I changed while live, each a dated cell in my notebook with its printed output "
     "(Parts 10 to 13).", size=10, after=4, before=0).paragraph_format.keep_with_next = True
for part in ["10", "11", "12", "13"]:
    doc.add_picture(os.path.join(FIG, f"nb_part{part}.png"), width=Inches(6.6))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(os.path.join(FIG, f"nb_part{part}_out.png"), width=Inches(6.6))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.space_after = Pt(4)

out = os.path.join(HERE, "Rama_Akach_OPIM5509_Final_Report.docx")
doc.save(out)
PDF_FILTER = ('pdf:writer_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
              '"ReduceImageResolution":{"type":"boolean","value":"false"}}')   # keep images sharp
subprocess.run(["soffice", "--headless", "--convert-to", PDF_FILTER, "--outdir", HERE, out], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("saved", out, "and the PDF")
