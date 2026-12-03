"""Builds the final project report as Word (.docx, Times New Roman 12 pt) and PDF.
python report/build_report.py   (PDF via LibreOffice: soffice must be installed)
To update on Friday: re-run node report/screenshot_leaderboard.js, change LIVE below, re-run this script."""
import os, subprocess
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")

AUTHOR = "Rama Akach"
NICKNAME = "Rama llama"
COURSE = "OPIM 5509: Introduction to Deep Learning, UConn"
PROFESSOR = "Dr. Dave Wanik"
DATE = "December 4, 2026"
PART1_LINK = "[paste your Part 1 Colab share link]"
PART2_LINK = "colab.research.google.com/github/RamaAkach/energy-forecasting-dl/blob/main/notebooks/FP2_Probabilistic_LSTM_Rama_Llama.ipynb"
REPO_LINK = "github.com/RamaAkach/energy-forecasting-dl"

# ---- Live numbers from the leaderboard: update these on Friday ----
LIVE = {
    "as_of": "Wed Dec 2, 7:41 PM ET",
    "window": "Nov 30 to Dec 2",
    "rank": "4", "students": "48",
    "skill": "79.6%", "crps": "44.6", "inside": "72%",
    "iso_skill": "71.1%", "iso_crps": "63.1",
    "median_skill": "76.5%", "median_crps": "51.3",
    "yesterday_crps": "218.8",
    "avg_miss": "85", "width": "253", "iso_miss": "56",
    "crps_1h": "35", "crps_24h": "56",
}

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.75)
sec.top_margin = sec.bottom_margin = Inches(0.6)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
pf = normal.paragraph_format
pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(2), 1.0
for name in ["List Bullet", "Caption", "Table Grid"]:
    try:
        st = doc.styles[name]
        st.font.name = "Times New Roman"
    except KeyError:
        pass


def para(text="", bold=False, size=None, align=None, after=None, before=None, italic=False, color=None):
    p = doc.add_paragraph()
    if text:
        add_runs(p, text, bold=bold, size=size, italic=italic, color=color)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if before is not None:
        p.paragraph_format.space_before = Pt(before)
    return p


def add_runs(p, text, bold=False, size=None, italic=False, color=None):
    """**double stars** make bold runs inside a paragraph"""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        r.font.name = "Times New Roman"
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor(*color)
    return p


def heading(text):
    p = para(text, bold=True, before=5, after=1)
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.left_indent = Inches(0.25)
    return p


def rule(p):
    """a thin line under a paragraph"""
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for k, v in {"w:val": "single", "w:sz": "6", "w:space": "1", "w:color": "444444"}.items():
        bottom.set(qn(k), v)
    bdr.append(bottom)
    pPr.append(bdr)


L = LIVE
# ------------------------------------------------ page 1: the report ------------------------------------------------
para("Should Connecticut's Grid Operator Trust My Load Forecast?", bold=True, size=15,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(f"{AUTHOR}  |  Leaderboard nickname: {NICKNAME}", align=WD_ALIGN_PARAGRAPH.CENTER, after=0, size=11)
p = para(f"{COURSE}  |  Professor: {PROFESSOR}  |  {DATE}", align=WD_ALIGN_PARAGRAPH.CENTER, after=4, size=11)
rule(p)

heading("Summary")
para("My model forecasts Connecticut's load for each of the next 24 hours, with a low and a high that should catch "
     "the actual load 8 hours in 10.", after=1)
bullet(f"**Live ({L['window']}):** rank {L['rank']} of {L['students']}, CRPS skill {L['skill']}, ahead of ISO New "
       f"England ({L['iso_skill']}) and the class median range ({L['median_skill']}) (Figure 6).")
bullet("**2026 holdout test:** CRPS skill 0.741, versus 0.64 to 0.68 for the course notebooks (Table 1).")

heading("1. My Network")
bullet("**Inputs:** the past week of load (168 hours), and for each of the next 24 hours the HRRR weather forecast at "
       "Bradley (temperature, dew point, humidity, wind, clouds, sunlight), the calendar, and three load anchors: same "
       "hour yesterday, same hour last week and the newest hour.")
bullet("**Layers:** a Conv1D and a GRU (128 units) read the past week, a second GRU walks through the next 24 hours, "
       "and Dense layers give the 10th, 50th and 90th percentile for each hour. Five networks are averaged inside one "
       "Keras model.")
bullet("**Loss and training:** the pinball loss (it adds up to the leaderboard's CRPS), trained on HRRR forecasts as "
       "issued, since live the model only sees forecasts. Validation loss is lowest at epoch 9, then rises while "
       "training loss keeps falling (overfitting, Figure 1), so each network trains 12 epochs.")
bullet("**Calibration:** I widened the range until 80% of 2025 hours landed inside (widen 1.45, Figure 2).")
bullet("**Scores:** 2025 CRPS 58.6 MW (skill 0.762); 2026 holdout 69.0 MW (skill 0.741, 78.5% inside). The live model "
       "trains through Oct 2026 because load drifts: training through 2025 instead of 2024 cut the Aug to Oct 2026 CRPS "
       "from 64.6 to 56.6 MW. Other ideas I tried are in Table 3.")

heading("2. Live Results")
para(f"In the grading window (Figure 6) my CRPS is {L['crps']} MW with {L['inside']} of hours inside my range, against "
     f"{L['iso_crps']} MW for ISO New England, {L['median_crps']} MW for the class median and {L['yesterday_crps']} MW "
     f"for same hour yesterday. Since Nov 21 my average miss is {L['avg_miss']} MW with a {L['width']} MW range (ISO: "
     f"{L['iso_miss']} MW, no range). Live CRPS is lower than my 2026 test (69.0) because the test year has summer heat "
     f"waves. The test already used real weather forecasts, so the forecast's cost shows by lead time: about "
     f"{L['crps_1h']} MW one hour ahead versus {L['crps_24h']} MW a day ahead (Figures 7 and 8). During the week I "
     f"changed only settings, never the network (notebook Parts 10 to 13).", after=1)

heading("3. What Drives It and Where It Fails")
bullet("**Top inputs (Figure 5):** temperature and dew point (the CRPS gets about 200 MW worse when they are shuffled), "
       "then hour of day, sunlight and the newest load. Heating follows temperature, daily routines set the shape, and "
       "rooftop solar cuts the midday load.")
bullet("**Biggest misses:** in 2026, weather extremes a day ahead, like 1,000 MW under on a hot June 10 afternoon "
       "(Table 2). Live, on Nov 25 HRRR ran 3 to 4°F too warm and forecast sun on a rainy day, so I came in 300 to "
       "400 MW low at midday; on Dec 2 it went the other way (170 to 240 MW high). Thanksgiving was missed too.")

heading("4. Recommendation")
bullet("**Use my forecast** for the next few hours and for reserve planning: the low and high hold the load about 8 "
       "hours in 10.")
bullet("**For day-ahead decisions,** check it against ISO's forecast and lean on ISO when the weather forecast is "
       "uncertain or on holidays. **Next** I would add a second weather source (NWS or more stations) and holidays.")

p = para(after=0, before=4)
add_runs(p, f"**Links:** GitHub fork: {REPO_LINK}  |  Part 1 notebook: ", size=9)
r = p.add_run(PART1_LINK); r.font.size = Pt(9); r.font.highlight_color = 7  # yellow until filled in
add_runs(p, f"  |  Part 2 notebook: {PART2_LINK}", size=9)

# ------------------------------------------------ appendix ------------------------------------------------
p = para("Appendix: Figures and Tables", bold=True, size=14, after=6)
p.paragraph_format.page_break_before = True


def table(title, header, rows, widths=None, left=(0,), new_page=False):
    """widths in inches; columns listed in left are left-aligned (text), the others right-aligned (numbers)"""
    tp = para(title, bold=True, size=11, after=2)
    tp.paragraph_format.page_break_before = new_page
    tp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        add_runs(c.paragraphs[0], h, bold=True, size=10)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=10)
            if i not in left:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for i in range(len(header)):
        if i not in left:
            t.rows[0].cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    para(after=8)


def figure(file, caption, width=6.3):
    doc.add_picture(os.path.join(FIG, file), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(after=10, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_runs(p, caption, size=10)


table("Table 1. Scores with HRRR weather forecasts as issued (Part 2 notebook, Parts 6 and 7)",
      ["Forecast", "Avg miss (MW)", "Inside range", "Width (MW)", "CRPS (MW)", "CRPS skill"],
      [["2025 validation: same hour yesterday", "246.1", "–", "0", "246.1", "0.000"],
       ["2025 validation: my ensemble, widen 1.45 (trained 2023-2024)", "91.1", "81.3%", "312", "58.6", "0.762"],
       ["2026 holdout: same hour yesterday", "266.2", "–", "0", "266.2", "0.000"],
       ["2026 holdout: my ensemble, widen 1.45 (trained 2023-2025)", "109.3", "78.5%", "333", "69.0", "0.741"],
       ["Same model, Aug 15 to Oct 15 2026 only", "90.9", "83.0%", "299", "56.6", "0.781"]],
      widths=[2.9, 0.8, 0.75, 0.75, 0.75, 0.75])
figure("nb_cell13_1.png", "**Figure 1.** Loss curve of one network (trained 2023-2024, validated on 2025). Validation "
       "loss is lowest at epoch 9; after that the network starts to overfit, so each network trains 12 epochs.", 4.6)
figure("nb_cell16_2.png", "**Figure 2.** Calibrating the range on 2025: the lowest CRPS with at least 80% of hours "
       "inside is at widen 1.45.", 6.0)
figure("nb_cell19_3.png", "**Figure 3.** 2026 holdout, actual vs expected load, 1 hour and 24 hours ahead (blue = inside "
       "the range, orange = outside).", 6.3)
figure("nb_cell20_4.png", "**Figure 4.** The hottest week of 2026: my 80% range (blue band, issued 6 AM each day) "
       "against the actual load (black).", 6.5)
figure("nb_cell21_5.png", "**Figure 5.** Permutation importance on 2026: how much worse the CRPS gets when one input "
       "is shuffled.", 5.0)
figure("leaderboard_final_myrow.png", f"**Figure 6.** My row in the leaderboard's grading window with the yardsticks "
       f"(screenshot of the class leaderboard, {L['as_of']}; other students' rows hidden).", 6.5)
figure("leaderboard_myrange_1h.png", "**Figure 7.** Live, forecasts made 1 hour ahead: my range (blue band), expected "
       "value (blue line) and the actual load (black); red dots are hours outside the range (leaderboard screenshot).", 4.8)
figure("leaderboard_myrange_24h.png", "**Figure 8.** The same hours, forecasts made 24 hours ahead. The misses on "
       "Tuesday evening and Wednesday midday come from the day-ahead weather forecast.", 4.8)
table("Table 2. My biggest 2026 misses, worst hour of each day (Part 2 notebook, Part 7)",
      ["Miss", "Hour (CT time)", "Hours ahead", "Actual (MW)", "Expected (MW)", "Low - high (MW)", "Temp (°F)"],
      [["Under", "Wed Jun 10, 2 PM", 23, "4,903", "3,903", "3,709 - 4,087", 85],
       ["Under", "Sun Jan 25, 12 PM", 24, "4,738", "3,922", "3,738 - 4,230", 4],
       ["Under", "Sat Feb 7, 1 PM", 24, "4,305", "3,524", "3,238 - 3,867", 9],
       ["Under", "Sat Jul 4, 6 PM", 22, "5,595", "4,962", "4,579 - 5,386", 91],
       ["Under", "Thu Mar 19, 2 PM", 24, "3,378", "2,748", "2,416 - 3,185", 37],
       ["Over", "Wed Jul 15, 7 PM", 23, "4,570", "5,566", "5,273 - 5,940", 78],
       ["Over", "Fri Apr 3, 2 PM", 16, "2,114", "3,014", "2,677 - 3,357", 56],
       ["Over", "Sat Jul 18, 4 PM", 3, "3,465", "4,248", "3,859 - 4,604", 72],
       ["Over", "Tue Apr 7, 10 AM", 8, "2,468", "3,242", "2,860 - 3,515", 42],
       ["Over", "Tue Mar 24, 2 PM", 18, "1,963", "2,698", "2,440 - 3,143", 45]],
      widths=[0.7, 1.55, 0.75, 0.9, 1.0, 1.25, 0.75], left=(0, 1), new_page=True)
table("Table 3. What I tried (2025 validation with HRRR as issued; CRPS in MW, lower is better; single networks unless noted)",
      ["Change", "Before", "After", "Kept?"],
      [["Five networks averaged instead of one", "about 62 to 65", "58.5", "Yes"],
       ["Sunlight (HRRR solar) as an input", "67.3 without", "64.6 with", "Yes"],
       ["GRU instead of LSTM", "67.5 (LSTM)", "64.6 (GRU)", "Yes"],
       ["Train through 2025 instead of 2024 (scored on Aug-Oct 2026)", "64.6", "56.6", "Yes (live model through Oct 2026)"],
       ["Pool the 3 newest HRRR runs (FP2 option C)", "58.6", "57.7", "Yes (live since Nov 27)"],
       ["More airports (CT average, JFK, Boston)", "60.2", "61.2", "No"],
       ["Holiday flags (past days off, Black Friday)", "62.7", "63.1", "No (a tie)"],
       ["Sunlight computed from cloud cover instead of HRRR's", "60.2", "62.4", "No"],
       ["Perfect weather instead of the forecast (not possible live)", "64.6", "56.5", "Shows what the forecast costs"]],
      widths=[3.5, 1.15, 1.0, 1.35], left=(0, 3))

out = os.path.join(HERE, "Rama_Akach_OPIM5509_Final_Report.docx")
doc.save(out)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", HERE, out], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("saved", out, "and the PDF")
