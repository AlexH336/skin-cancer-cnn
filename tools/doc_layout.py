"""Small layout layer over reportlab for the project documentation:
numbered headings, numbered figure/table captions, table of contents,
list of figures and list of tables, page numbers.
"""
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, ListFlowable, ListItem, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

FONT_DIR = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Body", FONT_DIR + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", FONT_DIR + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", FONT_DIR + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", FONT_DIR + "Arial Bold Italic.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")

INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#666666")
ACCENT = colors.HexColor("#1b64be")
HEADER_FILL = colors.HexColor("#cce3fd")
ROW_FILL = colors.HexColor("#e1edfc")
RULE = colors.HexColor("#c9d6e6")

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 2.0 * cm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

STYLES = {
    "body": ParagraphStyle("body", fontName="Body", fontSize=10, leading=13, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4.5),
    "left": ParagraphStyle("left", fontName="Body", fontSize=10, leading=13, textColor=INK, spaceAfter=4.5),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10, leading=12.5, textColor=INK),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=15, leading=19, textColor=INK, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=10.5, leading=13.5, textColor=INK, spaceBefore=5, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName="Body-Italic", fontSize=8.5, leading=11, textColor=MUTED, spaceBefore=3, spaceAfter=7),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.5, leading=11, textColor=INK),
    "cell_head": ParagraphStyle("cell_head", fontName="Body-Bold", fontSize=8.5, leading=11, textColor=INK),
    "title_school": ParagraphStyle("title_school", fontName="Body-Bold", fontSize=14, leading=22, alignment=TA_CENTER, textColor=INK),
    "title_sub": ParagraphStyle("title_sub", fontName="Body", fontSize=18, leading=24, alignment=TA_CENTER, textColor=INK),
    "title_main": ParagraphStyle("title_main", fontName="Body", fontSize=28, leading=36, alignment=TA_CENTER, textColor=INK),
    "front_heading": ParagraphStyle("front_heading", fontName="Body-Bold", fontSize=14, leading=18, textColor=INK, spaceBefore=6, spaceAfter=8),
}

TOC_STYLES = [
    ParagraphStyle("toc1", fontName="Body-Bold", fontSize=10.5, leading=17, textColor=INK),
    ParagraphStyle("toc2", fontName="Body", fontSize=10, leading=15.5, leftIndent=14, textColor=INK),
    ParagraphStyle("toc3", fontName="Body", fontSize=9.5, leading=13.5, leftIndent=28, textColor=INK),
]
LIST_STYLE = [ParagraphStyle("lof", fontName="Body", fontSize=9.5, leading=13.5, textColor=INK)]


class ListOf(TableOfContents):
    """A table of contents that listens to one notification kind."""

    def __init__(self, kind, level_styles):
        super().__init__()
        self.kind = kind
        self.levelStyles = level_styles
        self.dotsMinLevel = 0
        self.tableStyle = TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ])

    def notify(self, kind, stuff):
        if kind == self.kind:
            self.addEntry(*stuff)


class Template(BaseDocTemplate):
    def __init__(self, path, title, author):
        super().__init__(path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                         bottomMargin=MARGIN, title=title, author=author)
        frame = Frame(MARGIN, MARGIN, CONTENT_WIDTH, PAGE_HEIGHT - 2 * MARGIN, id="main",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="title", frames=[frame]),
            PageTemplate(id="content", frames=[frame], onPage=self._page_number),
        ])
        self._bookmark = 0

    @staticmethod
    def _page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Body", 9.5)
        canvas.setFillColor(ACCENT)
        canvas.drawCentredString(PAGE_WIDTH / 2, 1.3 * cm, str(doc.page))
        canvas.restoreState()

    def beforeDocument(self):
        self._bookmark = 0  # same keys on every multiBuild pass, otherwise the contents never settle

    def afterFlowable(self, flowable):
        entry = getattr(flowable, "toc_entry", None)
        if entry is None:
            return
        kind, level, text = entry
        self._bookmark += 1
        key = f"bm{self._bookmark}"
        self.canv.bookmarkPage(key)
        if kind == "TOCEntry":
            self.canv.addOutlineEntry(text, key, level, False)
        self.notify(kind, (level, text, self.page, key))


class Document:
    def __init__(self, path, title, author):
        self.template = Template(path, title, author)
        self.story = []
        self.heading_numbers = [0, 0, 0]
        self.figure_count = 0
        self.table_count = 0

    # ---- text
    def add(self, *flowables):
        self.story.extend(flowables)

    def p(self, text, style="body"):
        self.story.append(Paragraph(text, STYLES[style]))

    def space(self, height_cm):
        self.story.append(Spacer(1, height_cm * cm))

    def page_break(self):
        self.story.append(PageBreak())

    def bullets(self, items):
        self.story.append(ListFlowable(
            [ListItem(Paragraph(item, STYLES["bullet"]), leftIndent=16, spaceAfter=1) for item in items],
            bulletType="bullet", start="•", bulletFontName="Body", bulletFontSize=10, leftIndent=16,
        ))
        self.story.append(Spacer(1, 4))

    def heading(self, level, text, numbered=True, need=3 * cm, toc=True):
        """need: free space the heading must have below it, otherwise it starts a new page.
        toc=False keeps the heading out of the table of contents."""
        self.story.append(CondPageBreak(need))
        if numbered:
            self.heading_numbers[level - 1] += 1
            for deeper in range(level, 3):
                self.heading_numbers[deeper] = 0
            text = ".".join(str(n) for n in self.heading_numbers[:level]) + "&nbsp;&nbsp;" + text
        paragraph = Paragraph(text, STYLES[f"h{level}"])
        if toc:
            paragraph.toc_entry = ("TOCEntry", level - 1, text.replace("&nbsp;", " "))
        paragraph.keepWithNext = True
        self.story.append(paragraph)

    # ---- figures and tables
    def _caption(self, kind, label, text):
        paragraph = Paragraph(f"{label} {text}", STYLES["caption"])
        paragraph.toc_entry = (kind, 0, f"{label} {text}")
        return paragraph

    def figure(self, path, caption, width=CONTENT_WIDTH, max_height=None):
        image_width, image_height = ImageReader(path).getSize()
        height = width * image_height / image_width
        if max_height and height > max_height:
            width, height = width * max_height / height, max_height
        self.figure_count += 1
        image = Image(path, width=width, height=height)
        image.hAlign = "CENTER"
        self.story.append(KeepTogether([image, self._caption("TOCFigure", f"Obrázok {self.figure_count}", caption)]))
        return self.figure_count

    def table(self, header, rows, caption, col_widths=None, align_right_from=1, font_size=8.5, highlight_rows=()):
        cell = ParagraphStyle("c", parent=STYLES["cell"], fontSize=font_size, leading=font_size + 2.5)
        head = ParagraphStyle("h", parent=STYLES["cell_head"], fontSize=font_size, leading=font_size + 2.5)
        data = [[Paragraph(str(h), head) for h in header]]
        data += [[Paragraph(str(value), cell) for value in row] for row in rows]
        if col_widths is None:
            col_widths = [CONTENT_WIDTH / len(header)] * len(header)
        else:
            total = sum(col_widths)
            col_widths = [CONTENT_WIDTH * w / total for w in col_widths]
        table = Table(data, colWidths=col_widths, repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]
        for row_index in highlight_rows:
            style.append(("BACKGROUND", (0, row_index + 1), (-1, row_index + 1), ROW_FILL))
        table.setStyle(TableStyle(style))
        self.table_count += 1
        self.story.append(KeepTogether([table, self._caption("TOCTable", f"Tabuľka {self.table_count}", caption)]))
        return self.table_count

    # ---- front matter
    def title_page(self, school, faculty, kicker, title, subject, author, group, year):
        self.story.append(Paragraph(school, STYLES["title_school"]))
        self.story.append(Paragraph(faculty, STYLES["title_school"]))
        self.story.append(Spacer(1, 7.2 * cm))
        if subject:
            self.story.append(Paragraph(subject, STYLES["title_sub"]))
            self.story.append(Spacer(1, 1.0 * cm))
        self.story.append(Paragraph(title, STYLES["title_main"]))
        if kicker:
            self.story.append(Spacer(1, 0.8 * cm))
            self.story.append(Paragraph(kicker, STYLES["title_sub"]))
        footer = Table(
            [[Paragraph(f"<b>{author}</b>", STYLES["bullet"]), Paragraph(f"<para alignment='right'><b>{year}</b></para>", STYLES["bullet"])],
             [Paragraph(f"<b>{group}</b>", STYLES["bullet"]), ""]],
            colWidths=[CONTENT_WIDTH * 0.7, CONTENT_WIDTH * 0.3],
        )
        footer.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        self.story.append(Spacer(1, 9.2 * cm if subject else 11.5 * cm))
        self.story.append(footer)
        self.story.append(NextPageTemplate("content"))
        self.story.append(PageBreak())

    def contents(self):
        self.p("Obsah", "front_heading")
        toc = ListOf("TOCEntry", TOC_STYLES)
        self.story.append(toc)
        self.story.append(PageBreak())
        self.p("Zoznam obrázkov", "front_heading")
        self.story.append(ListOf("TOCFigure", LIST_STYLE))
        self.story.append(Spacer(1, 0.6 * cm))
        self.p("Zoznam tabuliek", "front_heading")
        self.story.append(ListOf("TOCTable", LIST_STYLE))
        self.story.append(PageBreak())

    def build(self):
        self.template.multiBuild(self.story)
