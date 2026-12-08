"""
Convert Literature Review to an elegant A4 Landscape PDF:
- Times New Roman for all text (registered true-type font with bold and italic variants)
- Removed Link/DOI column (now 9 columns total)
- Reallocated column widths to give maximum breathing room and crystal-clear readability
- Repeated table header on every page
- Alternating row backgrounds and running pagination
"""
import csv
import os
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Register Times New Roman fonts from Windows Fonts directory
pdfmetrics.registerFont(TTFont('TimesNewRoman', 'C:/Windows/Fonts/times.ttf'))
pdfmetrics.registerFont(TTFont('TimesNewRoman-Bold', 'C:/Windows/Fonts/timesbd.ttf'))
pdfmetrics.registerFont(TTFont('TimesNewRoman-Italic', 'C:/Windows/Fonts/timesi.ttf'))
pdfmetrics.registerFont(TTFont('TimesNewRoman-BoldItalic', 'C:/Windows/Fonts/timesbi.ttf'))

# Register family for automatic standard XML tag handling (<b>, <i>)
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily(
    'TimesNewRoman',
    normal='TimesNewRoman',
    bold='TimesNewRoman-Bold',
    italic='TimesNewRoman-Italic',
    boldItalic='TimesNewRoman-BoldItalic'
)

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("TimesNewRoman-Italic", 8)
        self.setFillColor(colors.HexColor("#475569"))
        
        # Header (on pages after the first)
        if self._pageNumber > 1:
            self.drawString(20, 574, "ML Health 360: Literature Review (2020–2026) — Multimodal AI for Tuberculosis Screening")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(20, 569, 821, 569)

        # Footer (all pages)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(20, 24, 821, 24)
        
        self.setFont("TimesNewRoman", 8)
        self.drawString(20, 14, "ML Health 360 Research Dossier • Chest X-Ray & Patient Clinical Information AI")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(821, 14, page_str)
        self.restoreState()


def build_pdf():
    csv_file = "ML_Health_360_Literature_Review_2020_2026.csv"
    with open(csv_file, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)

    pdf_filename = "ML_Health_360_Literature_Review_2020_2026.pdf"
    
    # A4 Landscape: 841.89 x 595.28 points
    # Margins: 15 pt left & right -> Printable width = 841.89 - 30 = 811.89 pt
    margin = 15
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=landscape(A4),
        leftMargin=margin,
        rightMargin=margin,
        topMargin=26,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='TimesNewRoman-Bold',
        fontSize=13.5,
        leading=16.5,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='TimesNewRoman-Italic',
        fontSize=9.0,
        leading=12.0,
        textColor=colors.HexColor('#0369a1'),
        spaceAfter=7
    )

    th_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='TimesNewRoman-Bold',
        fontSize=7.2,
        leading=8.8,
        textColor=colors.white,
        alignment=0
    )

    th_center_style = ParagraphStyle(
        'TableHeaderCenter',
        parent=th_style,
        alignment=1
    )

    cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='TimesNewRoman',
        fontSize=6.5,
        leading=8.0,
        textColor=colors.HexColor('#0f172a')
    )

    year_style = ParagraphStyle(
        'YearCell',
        parent=cell_style,
        fontName='TimesNewRoman-Bold',
        fontSize=7.0,
        leading=8.5,
        textColor=colors.HexColor('#0369a1'),
        alignment=1
    )

    title_cell_style = ParagraphStyle(
        'TitleCell',
        parent=cell_style,
        fontName='TimesNewRoman-Bold',
        fontSize=6.6,
        leading=8.2,
        textColor=colors.HexColor('#0f172a')
    )

    author_cell_style = ParagraphStyle(
        'AuthorCell',
        parent=cell_style,
        fontName='TimesNewRoman-Italic',
        fontSize=6.2,
        leading=7.8,
        textColor=colors.HexColor('#334155')
    )

    elements = []

    # Title & Subtitle Banner
    elements.append(Paragraph("ML Health 360: Literature Review on Multimodal AI for Tuberculosis Screening (2020–2026)", title_style))
    elements.append(Paragraph("Evidence-Based Literature Review Across 28 Peer-Reviewed Studies • Deep Learning, Vision Transformers, Clinical Data Fusion & Explainable AI", subtitle_style))

    # Exactly 9 columns (removed Link/DOI).
    # Printable width: 811.89 pt.
    # 1. Year: 30 pt
    # 2. Paper Title: 98 pt
    # 3. Authors: 76 pt
    # 4. Dataset: 100 pt
    # 5. Research Objective: 92 pt
    # 6. Methodology: 108 pt
    # 7. Key Findings & Results: 114 pt
    # 8. Research Gaps: 96 pt
    # 9. Suggestion or Gap: 97 pt
    # Sum: 30 + 98 + 76 + 100 + 92 + 108 + 114 + 96 + 97 = 811 pt
    col_widths = [30, 98, 76, 100, 92, 108, 114, 96, 97]

    header_row = [
        Paragraph("Year", th_center_style),
        Paragraph("Paper Title", th_style),
        Paragraph("Authors", th_style),
        Paragraph("Dataset", th_style),
        Paragraph("Research Objective", th_style),
        Paragraph("Methodology", th_style),
        Paragraph("Key Findings & Results", th_style),
        Paragraph("Research Gaps", th_style),
        Paragraph("Suggestion or Gap", th_style)
    ]

    table_data = [header_row]

    for idx, r in enumerate(rows):
        year_p = Paragraph(r[0].strip(), year_style)
        title_p = Paragraph(r[1].strip(), title_cell_style)
        auth_p = Paragraph(r[2].strip(), author_cell_style)
        data_p = Paragraph(r[3].strip(), cell_style)
        obj_p = Paragraph(r[4].strip(), cell_style)
        meth_p = Paragraph(r[5].strip(), cell_style)
        find_p = Paragraph(r[6].strip(), cell_style)
        gap_p = Paragraph(r[7].strip(), cell_style)
        sugg_p = Paragraph(r[8].strip(), cell_style)

        table_data.append([
            year_p, title_p, auth_p, data_p, obj_p,
            meth_p, find_p, gap_p, sugg_p
        ])

    lit_table = Table(table_data, colWidths=col_widths, repeatRows=1)
    
    t_style = [
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f172a')),
        ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('INNERGRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cbd5e1')),
        ('BOX', (0, 0), (-1, -1), 0.8, colors.HexColor('#475569')),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ]

    # Alternating row backgrounds
    for r_idx in range(1, len(table_data)):
        if r_idx % 2 == 0:
            t_style.append(('BACKGROUND', (0, r_idx), (-1, r_idx), colors.HexColor('#f8fafc')))
        else:
            t_style.append(('BACKGROUND', (0, r_idx), (-1, r_idx), colors.white))

    lit_table.setStyle(TableStyle(t_style))
    elements.append(lit_table)

    # Build document
    doc.build(elements, canvasmaker=NumberedCanvas)
    print(f"Successfully generated {pdf_filename} in Times New Roman without DOI column.")

if __name__ == "__main__":
    build_pdf()
