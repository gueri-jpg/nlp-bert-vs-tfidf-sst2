"""Convertit la source Markdown éditable en PDF académique, sans apprentissage."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from xml.sax.saxutils import escape

from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak,
    Image, Table, TableStyle, KeepTogether, HRFlowable, XPreformatted,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"report/rapport_final_BERT_vs_TFIDF_SST2.md"
FINAL_PDF = SOURCE.with_suffix(".pdf")
TARGET = ROOT/".cache/report_build/rapport_final_BERT_vs_TFIDF_SST2.pdf"
WIDTH, HEIGHT = A4
MARGIN = 18*mm
CONTENT_WIDTH = WIDTH-2*MARGIN
NAVY = colors.HexColor("#193a53")
INK = colors.HexColor("#202c37")
GRAY = colors.HexColor("#4a5c6a")


def register_fonts():
    import importlib.util
    spec = importlib.util.find_spec("matplotlib")
    if spec is None:
        raise ImportError("Installer les dépendances scientifiques pour disposer des polices DejaVu de Matplotlib.")
    directory = Path(spec.origin).parent/"mpl-data/fonts/ttf"
    for name, filename in {
        "Body": "DejaVuSans.ttf", "BodyBold": "DejaVuSans-Bold.ttf",
        "BodyItalic": "DejaVuSans-Oblique.ttf", "BodyBoldItalic": "DejaVuSans-BoldOblique.ttf",
        "Mono": "DejaVuSansMono.ttf",
    }.items():
        pdfmetrics.registerFont(TTFont(name, str(directory/filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBoldItalic")


def styles():
    base = dict(fontName="Body", fontSize=10.2, leading=14.1, textColor=INK,
                alignment=TA_LEFT, spaceAfter=7, splitLongWords=True, allowWidows=0, allowOrphans=0)
    body = ParagraphStyle("Body", **base)
    return {
        "body": body,
        "h1": ParagraphStyle("Heading1", parent=body, fontName="BodyBold", fontSize=15.2,
                             leading=19.2, textColor=NAVY, spaceBefore=13, spaceAfter=8, keepWithNext=True),
        "h2": ParagraphStyle("Heading2", parent=body, fontName="BodyBold", fontSize=11.6,
                             leading=15.4, spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "h3": ParagraphStyle("Heading3", parent=body, fontName="BodyBold", fontSize=10.2,
                             leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "toc_title": ParagraphStyle("TOCTitle", parent=body, fontName="BodyBold", fontSize=17,
                                    leading=22, textColor=NAVY, spaceAfter=12),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8.8, leading=11.8,
                                  textColor=GRAY, spaceBefore=2, spaceAfter=9),
        "table_caption": ParagraphStyle("TableCaption", parent=body, fontSize=9, leading=12,
                                        textColor=GRAY, spaceBefore=6, spaceAfter=5, keepWithNext=True),
        "table": ParagraphStyle("Cell", parent=body, fontSize=8.3, leading=11.1, spaceAfter=0),
        "table_head": ParagraphStyle("CellHead", parent=body, fontName="BodyBold", fontSize=8.1,
                                     leading=10.8, textColor=colors.white, spaceAfter=0),
        "bullet": ParagraphStyle("Bullet", parent=body, leftIndent=12, firstLineIndent=0,
                                 bulletIndent=0, spaceAfter=5),
        "cover_title": ParagraphStyle("CoverTitle", parent=body, fontName="BodyBold", fontSize=28,
                                      leading=35, textColor=NAVY, spaceAfter=15),
        "cover_subtitle": ParagraphStyle("CoverSubtitle", parent=body, fontSize=15, leading=22, spaceAfter=16),
        "cover_meta": ParagraphStyle("CoverMeta", parent=body, fontSize=10.8, leading=16, spaceAfter=10),
        "cover_label": ParagraphStyle("CoverLabel", parent=body, fontName="BodyBold", fontSize=9,
                                      leading=13, textColor=NAVY, spaceAfter=10),
        "code": ParagraphStyle("Code", parent=body, fontName="Mono", fontSize=8, leading=11),
        "conclusion": ParagraphStyle("Conclusion", parent=body, fontSize=9.6, leading=15),
    }


def inline_html(tokens):
    parts = []
    for token in tokens or []:
        kind = token.type
        if kind == "text":
            parts.append(escape(token.content))
        elif kind == "softbreak":
            parts.append(" ")
        elif kind == "hardbreak":
            parts.append("<br/>")
        elif kind == "code_inline":
            parts.append('<font name="Mono" size="8.0">'+escape(token.content)+"</font>")
        elif kind in {"strong_open", "strong_close", "em_open", "em_close"}:
            parts.append({"strong_open":"<b>", "strong_close":"</b>", "em_open":"<i>", "em_close":"</i>"}[kind])
        elif kind == "link_open":
            href = token.attrGet("href") or ""
            parts.append('<link href="'+escape(href, {'"':'&quot;'})+'" color="#255f87">')
        elif kind == "link_close":
            parts.append("</link>")
        elif kind == "image":
            raise ValueError("Les images doivent être dans leur propre paragraphe")
        else:
            if token.content:
                parts.append(escape(token.content))
    return "".join(parts)


def render_body(source, path, style):
    parser = MarkdownIt("commonmark", {"html":False}).enable("table")
    tokens = parser.parse(source)
    story, card, lists = [], None, []
    pending_group = None
    pending_image = None
    conclusion = False

    def emit(item):
        (card if card is not None else story).append(item)

    def flush_card():
        nonlocal card
        if card is not None:
            story.append(KeepTogether(card))
            card = None

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            heading = tokens[i+1]
            level = int(token.tag[1])
            flush_card()
            if level == 4:
                card = [pending_group] if pending_group is not None else []
                pending_group = None
            text = heading.content
            conclusion = level == 2 and text.startswith("11.")
            paragraph = Paragraph(inline_html(heading.children), style[{2:"h1",3:"h2",4:"h3"}.get(level,"h2")])
            if level == 2:
                paragraph._bookmark = "section-"+text.split(".",1)[0]
            if level == 3 and text.startswith("7."):
                pending_group = paragraph
                i += 3
                continue
            emit(paragraph);i += 3;continue
        if token.type == "paragraph_open":
            content = tokens[i+1]
            children = content.children or []
            if len(children) == 1 and children[0].type == "image":
                image_path = (path.parent/children[0].attrGet("src")).resolve()
                if not image_path.is_file():raise FileNotFoundError(image_path)
                item = Image(str(image_path))
                ratio = min(CONTENT_WIDTH/item.imageWidth, 250/item.imageHeight)
                item.drawWidth = item.imageWidth*ratio;item.drawHeight = item.imageHeight*ratio
                item.hAlign = "CENTER";pending_image = item
            elif content.content.startswith("Figure "):
                if pending_image is None:raise ValueError("Légende de figure sans image")
                emit(KeepTogether([pending_image, Spacer(1,4), Paragraph(inline_html(children),style["caption"])]))
                pending_image = None
            else:
                if pending_image is not None:raise ValueError("Image sans légende explicite")
                paragraph_style = style["table_caption"] if content.content.startswith("Tableau ") else style["conclusion"] if conclusion else style["bullet"] if lists else style["body"]
                bullet = None
                if lists and lists[-1]["first"]:
                    bullet = "•" if lists[-1]["kind"] == "bullet" else str(lists[-1]["number"])+"."
                    lists[-1]["first"] = False
                emit(Paragraph(inline_html(children), paragraph_style, bulletText=bullet))
            i += 3;continue
        if token.type == "table_open":
            rows, current = [], []
            j = i+1
            while tokens[j].type != "table_close":
                if tokens[j].type == "tr_open":current=[]
                elif tokens[j].type == "inline":current.append(tokens[j].children)
                elif tokens[j].type == "tr_close":rows.append(current)
                j += 1
            columns = len(rows[0])
            widths = ([CONTENT_WIDTH*.29,CONTENT_WIDTH*.71] if columns == 2 else
                      [CONTENT_WIDTH/columns]*columns)
            cells = [[Paragraph(inline_html(value), style["table_head"] if k == 0 else style["table"]) for value in row]
                     for k,row in enumerate(rows)]
            result = Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
            result.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),NAVY),
                ("VALIGN",(0,0),(-1,-1),"TOP"),
                ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
                ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f8")]),
                ("LINEBELOW",(0,0),(-1,0),.5,NAVY),
                ("LINEBELOW",(0,1),(-1,-1),.25,colors.HexColor("#d8e1e8")),
            ]))
            emit(result);emit(Spacer(1,8));i=j+1;continue
        if token.type in {"bullet_list_open","ordered_list_open"}:
            lists.append({"kind":"bullet" if token.type.startswith("bullet") else "ordered","number":0,"first":False})
        elif token.type == "list_item_open":
            lists[-1]["number"] += 1;lists[-1]["first"] = True
        elif token.type in {"bullet_list_close","ordered_list_close"}:lists.pop()
        elif token.type == "fence":emit(XPreformatted(escape(token.content),style["code"]))
        elif token.type == "hr":emit(HRFlowable(width="100%",thickness=.5,color=colors.lightgrey))
        i += 1
    flush_card()
    if pending_image is not None:raise ValueError("Dernière image sans légende")
    return story


class AcademicDocument(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable,Paragraph) and flowable.style.name == "Heading1":
            text=flowable.getPlainText();key=flowable._bookmark
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=0,closed=False)
            self.notify("TOCEntry",(0,text,self.page,key))


def decoration(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Body",8);canvas.setFillColor(GRAY)
        canvas.drawString(MARGIN,HEIGHT-29,"BERT vs TF-IDF sur SST-2 — Rapport scientifique")
        canvas.setStrokeColor(colors.HexColor("#d7e1e8"))
        canvas.line(MARGIN,HEIGHT-36,WIDTH-MARGIN,HEIGHT-36)
    canvas.setFont("Body",8);canvas.setFillColor(GRAY)
    canvas.drawString(MARGIN,25,"Module 7 · Transformers et BERT")
    canvas.drawRightString(WIDTH-MARGIN,25,f"Page {doc.page}")
    canvas.restoreState()


def build(source=SOURCE, target=TARGET):
    if target.resolve() == FINAL_PDF.resolve():
        raise ValueError("Le PDF final fourni par l'auteur est protégé ; choisir une autre sortie.")
    target.parent.mkdir(parents=True, exist_ok=True)
    register_fonts();style=styles()
    text=source.read_text(encoding="utf-8")
    cover,body=text.split("<!-- SOMMAIRE -->",1)
    lines=[line.strip() for line in cover.splitlines() if line.strip()]
    title=lines[0].removeprefix("# ")
    author=next(line for line in lines if line.startswith("Auteur(s) :"))
    deadline=next(line for line in lines if line.startswith("Échéance :"))
    repository=next(line for line in lines if line.startswith("Dépôt :")).removeprefix("Dépôt : ")
    doc=AcademicDocument(str(target),pagesize=A4,leftMargin=MARGIN,rightMargin=MARGIN,
        topMargin=19*mm,bottomMargin=18*mm,title=title,author="À compléter",subject="Comparaison scientifique sur SST-2")
    frame=Frame(MARGIN,18*mm,CONTENT_WIDTH,HEIGHT-37*mm,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,id="body")
    doc.addPageTemplates(PageTemplate(id="academic",frames=[frame],onPage=decoration))
    story=[Spacer(1,12*mm),Paragraph("PROJET UNIVERSITAIRE · NLP",style["cover_label"]),
        Paragraph(escape(title),style["cover_title"]),Paragraph(escape(lines[1]),style["cover_subtitle"]),
        HRFlowable(width="35%",thickness=2,color=NAVY,hAlign="LEFT"),Spacer(1,10*mm),
        Paragraph("Module 7 : Transformers et BERT",style["cover_meta"]),
        Paragraph(escape(author),style["cover_meta"]),Paragraph(escape(deadline),style["cover_meta"]),
        Paragraph('<link href="'+repository+'" color="#255f87">'+escape(repository)+"</link>",style["cover_meta"]),
        Spacer(1,9*mm),Paragraph("Expérience principale : validation officielle de 872 exemples, BERT-base à deux époques.",style["body"]),
        Paragraph("Étude complémentaire distincte : trois folds groupés du train, quatre époques BERT par fold.",style["body"]),
        Paragraph("Résultats réels conservés. Poids fine-tunés non joints ; test personnel préparé mais non exécuté.",style["caption"]),
        PageBreak(),Paragraph("Table des matières",style["toc_title"])]
    toc=TableOfContents()
    toc.levelStyles=[ParagraphStyle("TOC0",fontName="Body",fontSize=9.8,leading=15.2,leftIndent=0,
                                    firstLineIndent=0,rightIndent=24,spaceBefore=2,textColor=INK)]
    toc.dotsMinLevel=0
    story.extend([toc,Spacer(1,12),*render_body(body,source,style)])
    doc.multiBuild(story)
    print(f"PDF créé : {target.relative_to(ROOT)} ({target.stat().st_size:,} octets)")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--output",type=Path,default=TARGET)
    args=parser.parse_args()
    build(args.source.resolve(),args.output.resolve())
