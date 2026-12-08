from pathlib import Path
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
DOCX = HERE.parent / 'CW2_图表与表格.docx'
MONO = 'Tahoma'
RULE_TOP = 12
RULE_HEAD = 6

def set_table_rules(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'none')
        el.set(qn('w:sz'), '0')
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), 'auto')
        borders.append(el)
    for edge, sz in (('top', RULE_TOP), ('bottom', RULE_TOP)):
        el = borders.find(qn(f'w:{edge}'))
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:color'), '000000')
    tblPr.append(borders)
    mar = OxmlElement('w:tblCellMar')
    for side, w in (('top', 40), ('bottom', 40), ('left', 80), ('right', 80)):
        el = OxmlElement(f'w:{side}')
        el.set(qn('w:w'), str(w))
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tblPr.append(mar)

def set_cell_bottom(cell, sz=RULE_HEAD):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement('w:tcBorders')
    el = OxmlElement('w:bottom')
    el.set(qn('w:val'), 'single')
    el.set(qn('w:sz'), str(sz))
    el.set(qn('w:color'), '000000')
    b.append(el)
    tcPr.append(b)

def style_run(run, size=9.5, bold=False):
    run.font.name = MONO
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn('w:eastAsia'), MONO)

def cell_text(cell, text, align='l', bold=False):
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if align == 'r' else WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    style_run(r, 9.5, bold)

def fix_layout(table, widths):
    tbl = table._tbl
    layout = OxmlElement('w:tblLayout')
    layout.set(qn('w:type'), 'fixed')
    tbl.tblPr.append(layout)
    grid = tbl.find(qn('w:tblGrid'))
    if grid is not None:
        for gc, w in zip(grid.findall(qn('w:gridCol')), widths):
            gc.set(qn('w:w'), str(int(round(w / 2.54 * 1440))))

def add_table(doc, label, number, title, headers, rows, align, widths, note=None):
    hint = doc.add_paragraph()
    hint.paragraph_format.space_before = Pt(10)
    r = hint.add_run(f'{label}')
    style_run(r, 8.5)
    r.font.color.rgb = None
    r.italic = True
    cap = doc.add_paragraph()
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.keep_with_next = True
    r1 = cap.add_run(f'TABLE {number}.  ')
    style_run(r1, 9.5, bold=True)
    r2 = cap.add_run(title)
    style_run(r2, 9.5)
    r2.font.small_caps = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_rules(table)
    for i, h in enumerate(headers):
        c = table.rows[0].cells[i]
        c.width = Cm(widths[i])
        cell_text(c, h, 'l', bold=True)
        set_cell_bottom(c)
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Cm(widths[i])
            cell_text(cells[i], v, align[i])
    fix_layout(table, widths)
    if note:
        np = doc.add_paragraph()
        np.paragraph_format.space_before = Pt(5)
        np.paragraph_format.space_after = Pt(2)
        rn = np.add_run(note)
        style_run(rn, 8.0)
        rn.italic = True
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
    for row in table.rows[:-1]:
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True
    return table

def add_figure(doc, label, number, path, caption, width_cm=16.0):
    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(12)
    r = note.add_run(label)
    style_run(r, 8.5)
    r.italic = True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r1 = cap.add_run(f'Fig. {number}. ')
    style_run(r1, 9.5, bold=True)
    r2 = cap.add_run(caption)
    style_run(r2, 9.5)
doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.PORTRAIT
sec.page_width, sec.page_height = (Cm(21.0), Cm(29.7))
for attr in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(sec, attr, Cm(2.54))
normal = doc.styles['Normal']
normal.font.name = MONO
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn('w:eastAsia'), MONO)
normal.paragraph_format.line_spacing = 1.08
normal.paragraph_format.space_after = Pt(8)
h = doc.add_paragraph()
r = h.add_run('CW2 · 图表与表格（可直接复制进正文）')
style_run(r, 11, bold=True)
sub = doc.add_paragraph()
r = sub.add_run('灰色斜体行是放置提示，粘贴时可删除。图表编号按正文出现顺序；表题在上、图题在下（IEEE）。表格为原生表格，可编辑。')
style_run(r, 9)
r.font.color.rgb = None
add_table(doc, '→ 放在 §2 Case Study 1 · Privacy（段 3、引用处之后）', 'I', 'Anonymity Cost by Temporal and Spatial Granularity', ['Granularity', 'Groups', 'Unique groups', 'Removed at k=5'], [['Minute × pickup zone × drop-off zone', '36,110,477', '94.48%', '99.95%'], ['Hour × pickup zone × drop-off zone', '1,973,760', '36.45%', '5.01%'], ['Hour × borough × borough', '13,293', '12.95%', '0.02%']], ['l', 'r', 'r', 'r'], [6.9, 2.4, 2.9, 3.4])
add_table(doc, '→ 放在 §2 Case Study 1 · Privacy（段 4 之后）', 'II', 'Records Removed by k=5 Suppression, by Borough', ['Borough', 'Supply share (%)', 'Removed (%)'], [['Manhattan', '88.24', '3.75'], ['Queens', '9.82', '8.20'], ['Brooklyn', '0.74', '86.19'], ['Bronx', '0.17', '90.97'], ['Staten Island', '0.01', '79.07']], ['l', 'r', 'r'], [6.4, 4.6, 4.4], note='Supply shares are 2023 totals. k=5 applied at hour × pickup zone × drop-off zone, with each monthly release anonymized separately.')
add_figure(doc, '→ 放在 §3 Case Study 2 · Explainability（段 2 之后）', 1, OUT / 'fig1_shap_attribution.png', 'Variable-level SHAP attribution for one-step-ahead demand prediction. The two lagged-supply features together account for 84.7% of total attribution; shares are computed from mean absolute SHAP values.')
add_figure(doc, '→ 放在 §4 Case Study 3 · Bias and Transparency（段 1 之后）', 2, OUT / 'fig2_monthly_share.png', 'Monthly pickup share by borough, 2023. Panel (a) is on a 0-100% scale and panel (b) on 0-1%; Staten Island (0.01%) is omitted for scale. Across all twelve months Manhattan stays above 86.8%, while Brooklyn and the Bronx together never exceed 1.1%.')
add_figure(doc, '→ 放在 §5 Framework Design（段 1 之后）', 3, OUT / 'fig3_pipeline.png', 'Three-gate release pipeline. Each gate carries its threshold and the role that signs it; a failing gate routes to the fallback on the right rather than passing silently. Thresholds shown are those after the backtest revisions.')
add_table(doc, '→ 放在 §5 Framework Design（段 4、引用处之后）', 'III', 'Gate Thresholds and Backtest Outcomes', ['Gate', 'Threshold tested', 'Backtest outcome', 'Kept'], [['G1 Privacy', 'min k ≥ 5', '3/3 fail', 'escalate granularity'], ['G2 Fairness', 'relative > 10%', '3 groups, 5/5', 'review trigger'], ['G2 Fairness', 'absolute > 0.5 pp', 'none', 'block trigger'], ['G3 Explainability', 'top-5 identical', '2 sets, always fails', 'relax to top-3']], ['l', 'l', 'l', 'l'], [3.0, 4.4, 4.2, 4.0], note='G2 relative fires for the Bronx, Staten Island and the EWR zone in all five seeds (Brooklyn in three); the absolute test covers five boroughs, none above 0.5 pp. G3: two distinct Top-5 sets across five seeds.')
doc.save(str(DOCX))
print('saved:', DOCX)
