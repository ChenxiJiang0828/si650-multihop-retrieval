"""Plot four-hop evidence coverage for the paired report comparison."""

import argparse
import json
import math
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

from revision_figures import BLUE, GRID, INK, MUTED, TEAL


def four_hop_coverage(replay, output):
    choice = json.loads((replay / "fourhop_lock.json").read_text())["method"]
    stages = ("60-paragraph pool", "32 proposed sets", "Five returned")
    panels = {}
    for cohort, title in (("matched", "Development only"), ("wide", "Train and development")):
        path = replay / cohort
        pools = json.loads((path / "trace.pool.json").read_text())["coverage"]
        rank = json.loads((path / "rank.json").read_text())["systems"]
        panels[title] = [(100 * pools[name]["4"]["pool_complete"],
                          100 * pools[name]["4"]["set_complete"],
                          100 * rank[order]["4"]["complete"])
                         for name, order in (("prior", "prior"), ("traced", choice))]
    maximum = max(10, math.ceil(max(v for pairs in panels.values() for p in pairs for v in p) / 10) * 10)
    pdf = Canvas(str(output), pagesize=(492, 160))
    pdf.setFont("Helvetica", 9)
    for x, label, color in ((142, "Two-query repair", BLUE), (257, "Relation tracing", TEAL)):
        pdf.setFillColor(color)
        pdf.rect(x, 146, 8, 8, fill=1, stroke=0)
        pdf.setFillColor(INK)
        pdf.drawString(x + 12, 146, label)
    for panel, (title, pairs) in enumerate(panels.items()):
        start = 5 + panel * 246
        left, right = start + 87, start + 213
        width = right - left
        pdf.setFillColor(INK)
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawString(start, 124, title)
        for percentage in range(0, maximum + 1, 10):
            x = left + percentage / maximum * width
            pdf.setStrokeColor(GRID)
            pdf.setLineWidth(.5)
            pdf.line(x, 34, x, 113)
            pdf.setFillColor(MUTED)
            pdf.setFont("Helvetica", 8)
            pdf.drawCentredString(x, 21, str(percentage))
        for i, stage in enumerate(stages):
            y = 102 - i * 27
            pdf.setFillColor(INK)
            pdf.setFont("Helvetica", 8.8)
            pdf.drawString(start, y - 3, stage)
            for j, color in enumerate((BLUE, TEAL)):
                rate = pairs[j][i]
                offset = rate / maximum * width
                line = y - j * 9
                pdf.setFillColor(color)
                pdf.rect(left, line, offset, 6.5, fill=1, stroke=0)
                pdf.setFont("Helvetica", 8)
                pdf.setFillColor(INK)
                pdf.drawString(left + offset + 3, line + .2, f"{rate:.2f}")
    pdf.setFont("Helvetica-Bold", 8.8)
    pdf.setFillColor(INK)
    pdf.drawCentredString(246, 7, "Four-hop questions with all annotated evidence (%)")
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    four_hop_coverage(args.replay, args.output)

