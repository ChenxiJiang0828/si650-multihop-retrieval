"""Render the report's vector methodology and evidence-coverage figures."""

import argparse
import json
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas


INK = HexColor("#182c40")
MUTED = HexColor("#43576b")
GRID = HexColor("#d8e2eb")
BLUE = HexColor("#28628d")
TEAL = HexColor("#23796c")
OCHRE = HexColor("#a25c1f")


def arrow(pdf, x1, y1, x2, y2):
    pdf.setStrokeColor(MUTED)
    pdf.setLineWidth(1)
    pdf.line(x1, y1, x2, y2)
    if y1 == y2:
        pdf.line(x2 - 4, y2 + 2.5, x2, y2)
        pdf.line(x2 - 4, y2 - 2.5, x2, y2)
    else:
        pdf.line(x2 - 2.5, y2 - 4, x2, y2)
        pdf.line(x2 + 2.5, y2 - 4, x2, y2)


def methodology(path):
    pdf = Canvas(str(path), pagesize=(492, 150))
    pdf.saveState()
    pdf.translate(0, 31)
    pdf.setFillColor(INK)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(2, 105, "QUERY-TIME RETRIEVAL")
    stages = [("Question", "and corpus"), ("Retrieve 60", "sparse + dense"),
              ("Propose 32", "five passages each"), ("Score sets", "independent or joint"),
              ("Return 5", "paragraph IDs")]
    width, stride = 88, 100
    for i, (title, detail) in enumerate(stages):
        x = 2 + i * stride
        pdf.setFillColor(HexColor("#e9f2f8") if i < 3 else HexColor("#e4f2ee"))
        pdf.setStrokeColor(GRID)
        pdf.roundRect(x, 52, width, 37, 4, fill=1, stroke=1)
        pdf.setFont("Helvetica-Bold", 10)
        pdf.setFillColor(INK)
        pdf.drawCentredString(x + width / 2, 73, title)
        pdf.setFont("Helvetica", 8.1)
        pdf.drawCentredString(x + width / 2, 60, detail)
        if i < len(stages) - 1:
            arrow(pdf, x + width + 1, 70.5, x + stride - 1, 70.5)

    pdf.setFillColor(HexColor("#f5f7f9"))
    pdf.setStrokeColor(GRID)
    pdf.roundRect(162, 5, 292, 26, 4, fill=1, stroke=1)
    pdf.setFillColor(INK)
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawString(170, 16, "OFFLINE FITTING")
    pdf.setFont("Helvetica", 8.5)
    pdf.drawString(250, 16, "Support pairs from source-disjoint fitting groups")
    arrow(pdf, 346, 32, 346, 50)
    pdf.restoreState()

    pdf.setFillColor(HexColor("#e4f2ee"))
    pdf.setStrokeColor(GRID)
    pdf.roundRect(2, 5, 488, 25, 4, fill=1, stroke=1)
    pdf.setFillColor(INK)
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawString(10, 15, "EVIDENCE REPAIR")
    pdf.setFont("Helvetica", 8.5)
    pdf.drawString(96, 15, "Ground an entity, search for a missing fact, then rerank and answer from five.")
    pdf.showPage()
    pdf.save()


def coverage(path, result):
    pdf = Canvas(str(path), pagesize=(492, 215))
    source = result["results"][result["trained_on"]]
    legend = (("Pool has supports", BLUE), ("A set has supports", TEAL), ("D returns supports", OCHRE))
    starts = (70, 209, 342)
    for (label, color), x in zip(legend, starts, strict=True):
        pdf.setFillColor(color)
        pdf.rect(x, 192, 8, 8, fill=1, stroke=0)
        pdf.setFillColor(INK)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(x + 12, 192, label)

    left, right, max_x = 76, 446, 70
    scale = (right - left) / max_x
    for pct in range(0, max_x + 1, 10):
        x = left + pct * scale
        pdf.setStrokeColor(GRID)
        pdf.setLineWidth(.5)
        pdf.line(x, 40, x, 175)
        pdf.setFillColor(MUTED)
        pdf.setFont("Helvetica", 8)
        pdf.drawCentredString(x, 26, str(pct))
    for j, hop in enumerate(("2", "3", "4")):
        row = source[hop]
        top = 163 - 45 * j
        pdf.setFillColor(INK)
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawString(5, top - 7, f"{hop}-hop")
        pdf.setFont("Helvetica", 8.2)
        pdf.setFillColor(MUTED)
        pdf.drawString(5, top - 19, f"n = {row['questions']:,}")
        for offset, (metric, (_, color)) in enumerate(zip(("pool_complete", "set_complete", "complete"), legend, strict=True)):
            value = row[metric] * 100
            y = top - 11 * offset
            size = value * scale
            pdf.setFillColor(color)
            if size:
                pdf.rect(left, y, size, 7.5, fill=1, stroke=0)
            pdf.setFillColor(INK)
            pdf.setFont("Helvetica", 8.5)
            pdf.drawString(left + size + 4, y + .6, f"{value:.2f}")
    pdf.setFont("Helvetica-Bold", 8.8)
    pdf.setFillColor(INK)
    pdf.drawCentredString((left + right) / 2, 10, "Questions with complete annotated evidence (%)")
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    methodology(args.output / "methodology.pdf")
    if args.metrics:
        data = json.loads(args.metrics.read_text(encoding="utf-8"))
        coverage(args.output / "coverage.pdf", data)
