from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
DPI = 220


COLORS = {
    "ink": "#16344A",
    "black": "#111111",
    "muted": "#607487",
    "line": "#C9D5DE",
    "panel": "#F5F8FA",
    "white": "#FFFFFF",
    "teal": "#12B7C8",
    "teal_dark": "#067D90",
    "teal_soft": "#E8FAFB",
    "blue": "#2F5E8F",
    "blue_soft": "#EEF5FC",
    "green": "#43B849",
    "green_soft": "#EAF8E8",
    "red": "#F05250",
    "red_soft": "#FDECEB",
    "yellow": "#F6C445",
    "yellow_soft": "#FFF6D7",
    "purple": "#7A69B8",
    "purple_soft": "#F1EEFB",
    "salmon": "#F99B9B",
    "cream": "#FAF2DA",
    "mint": "#BDF0E2",
    "aqua": "#B9DDE6",
}


FONT_PATHS = {
    "regular": ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"],
    "bold": ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"],
    "italic": ["C:/Windows/Fonts/ariali.ttf", "C:/Windows/Fonts/calibrii.ttf"],
    "serif": ["C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/georgia.ttf"],
    "serif_bold": ["C:/Windows/Fonts/timesbd.ttf", "C:/Windows/Fonts/georgiab.ttf"],
}


def font(size: int, kind: str = "regular") -> ImageFont.ImageFont:
    for path in FONT_PATHS.get(kind, FONT_PATHS["regular"]):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if text_size(draw, candidate, fnt)[0] <= width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    width: int,
    fnt: ImageFont.ImageFont,
    fill: str,
    line_spacing: float = 1.15,
    align: str = "left",
    max_lines: int | None = None,
) -> int:
    lines = wrap_text(draw, text, fnt, width)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        if len(lines[-1]) > 3:
            lines[-1] = lines[-1].rstrip(".") + "..."
    _, h = text_size(draw, "Ag", fnt)
    step = int(h * line_spacing) + 4
    x, y = xy
    for line in lines:
        tw, _ = text_size(draw, line, fnt)
        tx = x
        if align == "center":
            tx = x + (width - tw) // 2
        elif align == "right":
            tx = x + width - tw
        draw.text((tx, y), line, font=fnt, fill=fill)
        y += step
    return y


def rounded(
    draw: ImageDraw.ImageDraw,
    box: Sequence[int],
    radius: int,
    fill: str,
    outline: str | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(tuple(box), radius=radius, fill=fill, outline=outline, width=width)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = COLORS["teal_dark"],
    width: int = 5,
    head: int = 16,
) -> None:
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    p1 = (x2, y2)
    p2 = (int(x2 - head * math.cos(angle - math.pi / 6)), int(y2 - head * math.sin(angle - math.pi / 6)))
    p3 = (int(x2 - head * math.cos(angle + math.pi / 6)), int(y2 - head * math.sin(angle + math.pi / 6)))
    draw.polygon([p1, p2, p3], fill=color)


def dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str,
    width: int = 4,
    dash: int = 18,
    gap: int = 10,
) -> None:
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    pos = 0
    while pos < length:
        end_pos = min(pos + dash, length)
        draw.line(
            (
                int(x1 + dx * pos),
                int(y1 + dy * pos),
                int(x1 + dx * end_pos),
                int(y1 + dy * end_pos),
            ),
            fill=color,
            width=width,
        )
        pos += dash + gap


def dashed_rect(draw: ImageDraw.ImageDraw, box: Sequence[int], color: str, width: int = 4) -> None:
    x1, y1, x2, y2 = box
    dashed_line(draw, (x1, y1), (x2, y1), color, width)
    dashed_line(draw, (x2, y1), (x2, y2), color, width)
    dashed_line(draw, (x2, y2), (x1, y2), color, width)
    dashed_line(draw, (x1, y2), (x1, y1), color, width)


def chip(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    fill: str = COLORS["white"],
    outline: str = COLORS["teal"],
    text_fill: str = COLORS["ink"],
    size: int = 18,
) -> tuple[int, int, int, int]:
    fnt = font(size, "bold")
    tw, th = text_size(draw, text, fnt)
    box = (x, y, x + tw + 24, y + th + 16)
    rounded(draw, box, 14, fill, outline, 2)
    draw.text((x + 12, y + 7), text, font=fnt, fill=text_fill)
    return box


def badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, good: bool, width: int = 360) -> None:
    color = COLORS["green"] if good else COLORS["red"]
    rounded(draw, (x, y, x + width, y + 56), 16, COLORS["white"], color, 3)
    draw.ellipse((x + 14, y + 10, x + 50, y + 46), fill=color)
    if good:
        draw.line((x + 23, y + 30, x + 31, y + 38, x + 43, y + 19), fill=COLORS["white"], width=5)
    else:
        draw.line((x + 24, y + 21, x + 41, y + 38), fill=COLORS["white"], width=5)
        draw.line((x + 41, y + 21, x + 24, y + 38), fill=COLORS["white"], width=5)
    draw_wrapped(draw, text, (x + 66, y + 13), width - 82, font(20, "bold"), COLORS["ink"], 1.0, max_lines=1)


def draw_robot(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0, color: str = COLORS["teal"]) -> None:
    s = scale
    draw.line((x + int(28 * s), y, x + int(28 * s), y - int(16 * s)), fill=COLORS["ink"], width=max(2, int(3 * s)))
    draw.ellipse((x + int(21 * s), y - int(26 * s), x + int(35 * s), y - int(12 * s)), fill=COLORS["yellow"], outline=COLORS["ink"], width=max(1, int(2 * s)))
    rounded(draw, (x, y, x + int(56 * s), y + int(45 * s)), int(9 * s), COLORS["white"], COLORS["ink"], max(1, int(2 * s)))
    draw.ellipse((x + int(13 * s), y + int(15 * s), x + int(21 * s), y + int(23 * s)), fill=color)
    draw.ellipse((x + int(35 * s), y + int(15 * s), x + int(43 * s), y + int(23 * s)), fill=color)
    draw.line((x + int(17 * s), y + int(33 * s), x + int(39 * s), y + int(33 * s)), fill=COLORS["ink"], width=max(1, int(2 * s)))


def draw_doc(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0, label: str = "paper.pdf") -> None:
    w, h = int(92 * scale), int(120 * scale)
    for off in (10, 5, 0):
        bx, by = x + off, y + off
        draw.rectangle((bx, by, bx + w, by + h), fill=COLORS["white"], outline=COLORS["line"], width=max(1, int(2 * scale)))
        draw.polygon([(bx + w - 24, by), (bx + w, by + 24), (bx + w - 24, by + 24)], fill=COLORS["blue_soft"], outline=COLORS["line"])
    for i in range(5):
        yy = y + int(28 * scale) + int(i * 15 * scale)
        draw.line((x + int(15 * scale), yy, x + w - int(14 * scale), yy), fill=COLORS["line"], width=max(1, int(2 * scale)))
    draw.rectangle((x + int(18 * scale), y + int(88 * scale), x + w - int(18 * scale), y + int(105 * scale)), fill=COLORS["teal_soft"], outline=COLORS["teal"], width=max(1, int(2 * scale)))
    draw.text((x - 4, y + h + 16), label, font=font(int(17 * scale), "bold"), fill=COLORS["ink"])


def node(
    draw: ImageDraw.ImageDraw,
    box: Sequence[int],
    title: str,
    subtitle: str = "",
    fill: str = COLORS["white"],
    outline: str = COLORS["line"],
    accent: str | None = None,
    title_size: int = 20,
) -> None:
    rounded(draw, box, 12, fill, outline, 3)
    x1, y1, x2, y2 = box
    if accent:
        draw.rectangle((x1, y1, x1 + 8, y2), fill=accent)
    draw_wrapped(draw, title, (x1 + 16, y1 + 14), x2 - x1 - 32, font(title_size, "bold"), COLORS["ink"], 1.0, align="center", max_lines=2)
    if subtitle:
        draw_wrapped(draw, subtitle, (x1 + 16, y1 + 54), x2 - x1 - 32, font(15), COLORS["muted"], 1.0, align="center", max_lines=2)


def save(img: Image.Image, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{name}.png"
    pdf_path = FIG_DIR / f"{name}.pdf"
    img.save(png_path, dpi=(DPI, DPI))
    img.convert("RGB").save(pdf_path, "PDF", resolution=float(DPI))


def canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), COLORS["white"])
    return img, ImageDraw.Draw(img)


def poster_sections(
    draw: ImageDraw.ImageDraw,
    box: Sequence[int],
    sections: list[tuple[str, tuple[float, float, float, float], str]],
    warning: tuple[float, float, float, float] | None = None,
) -> None:
    x1, y1, x2, y2 = box
    rounded(draw, box, 10, COLORS["white"], "#B7C8D5", 3)
    draw.rectangle((x1 + 16, y1 + 16, x2 - 16, y1 + 60), fill=COLORS["teal"])
    draw.rectangle((x1 + 32, y1 + 28, x1 + 170, y1 + 48), fill=COLORS["teal_dark"])
    draw.rectangle((x2 - 155, y1 + 27, x2 - 40, y1 + 50), fill=COLORS["blue"])
    area = (x1 + 22, y1 + 82, x2 - 22, y2 - 24)
    ax1, ay1, ax2, ay2 = area
    aw, ah = ax2 - ax1, ay2 - ay1
    for label, rel, color in sections:
        rx1, ry1, rx2, ry2 = rel
        bx1 = ax1 + int(rx1 * aw)
        by1 = ay1 + int(ry1 * ah)
        bx2 = ax1 + int(rx2 * aw)
        by2 = ay1 + int(ry2 * ah)
        draw.rectangle((bx1, by1, bx2, by2), fill=color, outline=COLORS["white"], width=5)
        draw.rectangle((bx1 + 12, by1 + 12, bx1 + 26, by1 + 28), fill=COLORS["teal_dark"])
        draw_wrapped(draw, label, (bx1 + 34, by1 + 10), bx2 - bx1 - 44, font(18, "bold"), COLORS["ink"], 1.0, max_lines=2)
    if warning:
        rx1, ry1, rx2, ry2 = warning
        wx1 = ax1 + int(rx1 * aw)
        wy1 = ay1 + int(ry1 * ah)
        wx2 = ax1 + int(rx2 * aw)
        wy2 = ay1 + int(ry2 * ah)
        dashed_rect(draw, (wx1, wy1, wx2, wy2), COLORS["red"], 4)


def comparison_pipeline() -> None:
    img, draw = canvas(2400, 920)
    draw.text((62, 44), "Reader-Aware Poster Layout", font=font(48, "bold"), fill=COLORS["teal_dark"])
    draw_wrapped(
        draw,
        "The draft contrast is preserved: weak layouts obscure reader focus, while GRASP-G makes reader intent visible in the poster structure.",
        (64, 100),
        1180,
        font(23),
        COLORS["muted"],
        1.15,
    )

    left_x, right_x = 90, 1260
    badge(draw, left_x, 182, "Reader focus is implicit", False, 470)
    badge(draw, left_x, 252, "Layout logic is disordered", False, 470)
    badge(draw, left_x, 322, "Errors are hard to self-repair", False, 470)
    badge(draw, right_x, 182, "Reader goals g1...gm are explicit", True, 520)
    badge(draw, right_x, 252, "Sections follow a recoverable path", True, 520)
    badge(draw, right_x, 322, "Critique leads to safe repair", True, 520)

    left_panel = (90, 490, 1080, 870)
    right_panel = (1260, 490, 2250, 870)
    rounded(draw, (left_panel[0] - 28, left_panel[1] - 70, left_panel[2] + 28, left_panel[3] + 20), 18, COLORS["panel"], COLORS["line"], 3)
    rounded(draw, (right_panel[0] - 28, right_panel[1] - 70, right_panel[2] + 28, right_panel[3] + 20), 18, COLORS["teal_soft"], "#B4E6EA", 3)
    draw.text((left_panel[0], left_panel[1] - 50), "Producer-centered poster", font=font(30, "bold"), fill=COLORS["blue"])
    draw.text((right_panel[0], right_panel[1] - 50), "GRASP-G reader-aware poster", font=font(30, "bold"), fill=COLORS["teal_dark"])

    weak_sections = [
        ("Methods", (0.00, 0.00, 0.31, 1.00), "#26BBC5"),
        ("Results table", (0.02, 0.55, 0.29, 0.86), "#F7F2DF"),
        ("Experiments", (0.34, 0.00, 0.63, 0.33), "#26BBC5"),
        ("Motivation", (0.34, 0.37, 0.63, 1.00), "#26BBC5"),
        ("Related Work", (0.66, 0.00, 1.00, 1.00), "#26BBC5"),
    ]
    good_sections = [
        ("g1 Problem", (0.00, 0.00, 0.30, 0.32), "#24BBC6"),
        ("g2 Method", (0.33, 0.00, 0.62, 0.48), "#24BBC6"),
        ("g3 Results", (0.65, 0.00, 1.00, 0.48), "#24BBC6"),
        ("Related Work", (0.00, 0.37, 0.30, 0.72), "#24BBC6"),
        ("Key Technique", (0.33, 0.53, 0.62, 0.82), "#24BBC6"),
        ("Limits", (0.65, 0.53, 1.00, 0.82), "#24BBC6"),
        ("Takeaway", (0.00, 0.77, 1.00, 1.00), "#BFEFE6"),
    ]
    poster_sections(draw, left_panel, weak_sections, warning=(0.01, 0.50, 0.31, 0.91))
    poster_sections(draw, right_panel, good_sections)
    arrow(draw, (1515, 620), (1990, 620), COLORS["green"], 7, 22)
    draw_wrapped(draw, "reading path", (1705, 585), 160, font(22, "bold"), COLORS["green"], align="center")
    save(img, "comparison_pipeline")


def pipeline_graspg() -> None:
    img, draw = canvas(2700, 900)
    draw.text((55, 38), "Implemented GRASP-G Pipeline", font=font(42, "bold"), fill=COLORS["teal_dark"])
    draw_wrapped(
        draw,
        "The figure follows the actual workflow graph and expands only the eval-aware layout node.",
        (58, 88),
        900,
        font(22),
        COLORS["muted"],
    )

    # Parser input/output block.
    rounded(draw, (55, 155, 350, 790), 22, COLORS["blue_soft"], "#9FB7D2", 4)
    draw_doc(draw, 115, 195, 1.0, "paper.pdf")
    draw_robot(draw, 125, 370, 0.95, COLORS["blue"])
    draw.text((190, 383), "Parser", font=font(28, "bold"), fill=COLORS["ink"])
    for i, label in enumerate(["sections", "figures", "tables", "metadata"]):
        y = 505 + 62 * i
        chip(draw, 105, y, label, COLORS["white"], "#9FB7D2", size=18)

    # Draft-like central reader-aware region.
    core = (405, 130, 2190, 790)
    rounded(draw, core, 30, "#FBFEFF", "#E6EEF3", 2)
    dashed_rect(draw, core, COLORS["red"], 4)
    draw.text((925, 148), "Reader-aware generation core", font=font(30, "bold"), fill=COLORS["ink"])

    seq_y = 215
    seq = [
        ("ReaderGoal\nPlanner", "g1...gm", 440, 170, COLORS["green_soft"], COLORS["green"]),
        ("Curator", "goal-aware storyboard", 645, 160, COLORS["teal_soft"], COLORS["teal"]),
        ("GoalCoverage\nEvaluator", "trace check", 840, 195, COLORS["white"], COLORS["teal"]),
        ("ColorAgent", "theme colors", 1070, 145, COLORS["white"], COLORS["line"]),
        ("StylistAgent", "style spec", 1250, 145, COLORS["white"], COLORS["line"]),
        ("SectionTitle\nDesigner", "title variants", 1430, 190, COLORS["white"], COLORS["line"]),
        ("Eval-aware\nlayout node", "expanded below", 1655, 245, COLORS["teal_soft"], COLORS["teal"]),
    ]
    prev_right = None
    for title, subtitle, x, w, fill, outline in seq:
        box = (x, seq_y, x + w, seq_y + 98)
        node(draw, box, title, subtitle, fill, outline, accent=outline if outline != COLORS["line"] else None, title_size=19)
        if "ReaderGoal" in title:
            chip(draw, x + 18, seq_y + 66, "g1", COLORS["white"], COLORS["green"], size=14)
            chip(draw, x + 67, seq_y + 66, "gm", COLORS["white"], COLORS["green"], size=14)
        if prev_right is not None:
            arrow(draw, (prev_right + 8, seq_y + 49), (x - 10, seq_y + 49), COLORS["teal_dark"], 5, 15)
        prev_right = x + w

    arrow(draw, (350, 465), (405, 465), COLORS["teal_dark"], 7, 20)
    arrow(draw, (1778, 313), (1778, 370), COLORS["teal_dark"], 5, 16)

    # Expanded eval-aware layout.
    layout_box = (575, 380, 2070, 740)
    rounded(draw, layout_box, 20, COLORS["teal_soft"], COLORS["teal"], 4)
    draw.text((620, 405), "Eval-aware layout node", font=font(28, "bold"), fill=COLORS["ink"])
    draw.text((620, 442), "layout simulation, reader state, metric search, critique, repair", font=font(19), fill=COLORS["muted"])
    inner = [
        ("Initial\nLayoutAgent", 625, 500, 170),
        ("ReaderSimulation\nStateAgent", 825, 500, 220),
        ("MetricGuided\nLayoutOptimizer", 1080, 500, 220),
        ("Final\nLayoutAgent", 1335, 500, 170),
        ("Metric\nevaluation", 1535, 500, 160),
        ("MultiPass\nReaderCritic", 625, 620, 190),
        ("PosterRepair\nAgent", 850, 620, 190),
        ("EvalAware\nBalancerAgent", 1075, 620, 210),
        ("Final layout\nstate", 1330, 620, 170),
    ]
    centers: list[tuple[int, int]] = []
    for title, x, y, w in inner:
        fill = COLORS["white"]
        outline = COLORS["line"]
        if "ReaderCritic" in title:
            fill, outline = COLORS["yellow_soft"], COLORS["yellow"]
        if "Repair" in title or "Balancer" in title:
            fill, outline = COLORS["green_soft"], COLORS["green"]
        node(draw, (x, y, x + w, y + 74), title, fill=fill, outline=outline, title_size=16)
        centers.append((x + w // 2, y + 37))
    for i in range(4):
        arrow(draw, (centers[i][0] + [85, 110, 110, 85][i], centers[i][1]), (centers[i + 1][0] - [110, 110, 85, 80][i], centers[i + 1][1]), COLORS["teal_dark"], 4, 12)
    arrow(draw, (1615, 574), (1615, 590), COLORS["teal_dark"], 4, 12)
    draw.line((1615, 590, 720, 590), fill=COLORS["teal_dark"], width=4)
    arrow(draw, (720, 590), (720, 620), COLORS["teal_dark"], 4, 12)
    for start, end in [((815, 657), (842, 657)), ((1040, 657), (1067, 657)), ((1285, 657), (1322, 657))]:
        arrow(draw, start, end, COLORS["teal_dark"], 4, 12)
    node(draw, (1535, 620, 1800, 694), "accept / reject\nrescue / rollback", fill=COLORS["white"], outline=COLORS["green"], title_size=16)
    arrow(draw, (1500, 657), (1528, 657), COLORS["teal_dark"], 4, 12)

    # Finalization block outside the central core.
    final_x = 2240
    rounded(draw, (final_x, 155, 2645, 790), 22, COLORS["panel"], "#BFCBD8", 4)
    draw.text((2305, 185), "Finalization", font=font(30, "bold"), fill=COLORS["ink"])
    node(draw, (2290, 250, 2595, 330), "FontAgent", "keyword highlighting", fill=COLORS["white"], outline="#BFCBD8", title_size=22)
    node(draw, (2290, 370, 2595, 450), "Renderer", "editable PPTX and PNG", fill=COLORS["white"], outline="#BFCBD8", title_size=22)
    poster_sections(
        draw,
        (2295, 505, 2590, 620),
        [
            ("", (0.00, 0.00, 0.32, 0.40), COLORS["teal"]),
            ("", (0.35, 0.00, 0.66, 0.65), COLORS["teal"]),
            ("", (0.69, 0.00, 1.00, 0.40), COLORS["teal"]),
            ("", (0.00, 0.48, 0.32, 1.00), COLORS["teal"]),
            ("", (0.69, 0.48, 1.00, 1.00), COLORS["teal"]),
        ],
    )
    node(draw, (2290, 670, 2595, 750), "Optional post-render\nVLM critic", "image-based check", fill=COLORS["white"], outline=COLORS["teal"], title_size=19)
    dashed_rect(draw, (2290, 670, 2595, 750), COLORS["teal"], 3)
    arrow(draw, (2190, 465), (2240, 465), COLORS["teal_dark"], 7, 20)
    arrow(draw, (2442, 330), (2442, 370), COLORS["teal_dark"], 5, 15)
    arrow(draw, (2442, 450), (2442, 505), COLORS["teal_dark"], 5, 15)
    arrow(draw, (2442, 620), (2442, 670), COLORS["teal_dark"], 5, 15)
    save(img, "pipeline_graspg")


def reader_goal_curator() -> None:
    img, draw = canvas(2350, 760)
    draw.text((60, 42), "Reader Goal Planning and Goal-Aware Curation", font=font(40, "bold"), fill=COLORS["teal_dark"])
    draw_wrapped(draw, "Reader goals bridge source evidence and poster sections through explicit coverage rationales.", (62, 92), 920, font(22), COLORS["muted"])

    rounded(draw, (65, 165, 520, 680), 18, COLORS["green_soft"], "#9CD86A", 4)
    draw.text((110, 195), "Paper evidence", font=font(29, "bold"), fill=COLORS["ink"])
    evidence = [("Problem", "claim"), ("Method", "mechanism"), ("Results", "evidence"), ("Figures/Tables", "visuals"), ("Limitations", "scope")]
    for i, (title, sub) in enumerate(evidence):
        y = 260 + i * 72
        node(draw, (110, y, 475, y + 52), title, sub, fill=COLORS["white"], outline="#B7D99D", accent=COLORS["green"], title_size=20)

    rounded(draw, (700, 145, 1455, 725), 20, COLORS["teal_soft"], COLORS["teal"], 4)
    draw.text((880, 178), "Ordered reader goals", font=font(30, "bold"), fill=COLORS["ink"])
    tiers = [
        ("must", ["g1", "g2"], COLORS["red_soft"], COLORS["red"], 255, 320),
        ("should", ["g3", "g4", "g5"], COLORS["yellow_soft"], "#D69A00", 360, 455),
        ("nice", ["g6", "g7", "gm"], COLORS["blue_soft"], COLORS["blue"], 495, 590),
    ]
    for label, goals, fill, outline, y1, y2 in tiers:
        rounded(draw, (760, y1, 1390, y2), 16, fill, outline, 3)
        draw.text((790, y1 + 24), label, font=font(23, "bold"), fill=outline)
        gx = 920
        for g in goals:
            chip(draw, gx, y1 + 24, g, COLORS["white"], outline, size=19)
            gx += 88
    for x, label in [(760, "priority"), (950, "answer_type"), (1180, "source_evidence"), (760, "required_visuals"), (1010, "coverage_requirements")]:
        y = 610 if x != 760 or label == "priority" else 657
        if label in {"required_visuals", "coverage_requirements"}:
            y = 657
        chip(draw, x, y, label, COLORS["white"], COLORS["teal"], size=16)

    rounded(draw, (1635, 165, 2280, 680), 18, COLORS["panel"], "#B7DDE1", 4)
    draw.text((1700, 195), "Goal-aware storyboard", font=font(29, "bold"), fill=COLORS["ink"])
    poster_sections(
        draw,
        (1695, 255, 2220, 520),
        [
            ("g1 Problem", (0.00, 0.00, 0.32, 0.40), COLORS["teal"]),
            ("g2 Method", (0.35, 0.00, 0.68, 0.58), COLORS["teal"]),
            ("g3 Results", (0.71, 0.00, 1.00, 0.58), COLORS["teal"]),
            ("Related", (0.00, 0.47, 0.32, 1.00), COLORS["teal"]),
            ("Limits", (0.35, 0.66, 1.00, 1.00), "#BFEFE6"),
        ],
    )
    fields = ["answers_reader_goals", "goal_coverage_role", "reader_goal_rationale", "why_this_section_matters"]
    for i, field in enumerate(fields):
        x = 1680 + (i % 2) * 285
        y = 555 + (i // 2) * 50
        node(draw, (x, y, x + 260, y + 40), field, fill=COLORS["white"], outline=COLORS["teal"], title_size=15)
    draw_wrapped(draw, "Substantive support, not topical matching.", (1720, 650), 480, font(18, "italic"), COLORS["muted"], align="center")

    arrow(draw, (520, 420), (695, 420), COLORS["green"], 8, 22)
    arrow(draw, (1455, 420), (1630, 420), COLORS["teal_dark"], 8, 22)
    draw.text((585, 380), "plan", font=font(23, "bold"), fill=COLORS["green"])
    draw.text((1510, 380), "curate", font=font(23, "bold"), fill=COLORS["teal_dark"])
    save(img, "reader_goal_curator")


def critic_repair_flow() -> None:
    img, draw = canvas(2400, 760)
    draw.text((58, 40), "Multi-Persona Critic and Layout-Safe Repair", font=font(40, "bold"), fill=COLORS["teal_dark"])
    draw_wrapped(draw, "Semantic critique proposes what should change; the balancer decides what can be safely realized.", (60, 90), 880, font(22), COLORS["muted"])

    rounded(draw, (60, 170, 340, 670), 18, COLORS["blue_soft"], "#A8BCE0", 4)
    draw.text((105, 198), "Inputs", font=font(29, "bold"), fill=COLORS["ink"])
    poster_sections(draw, (105, 255, 295, 420), [("", (0, 0, 0.45, 0.45), COLORS["teal"]), ("", (0.5, 0, 1, 0.7), COLORS["teal"]), ("", (0, 0.55, 0.45, 1), COLORS["teal"])])
    for i, label in enumerate(["poster image", "artifacts", "QA items"]):
        chip(draw, 90, 465 + i * 60, label, COLORS["white"], "#A8BCE0", size=18)

    rounded(draw, (440, 145, 1010, 700), 20, COLORS["teal_soft"], COLORS["teal"], 4)
    draw.text((555, 178), "Multi-Persona Reader Critic", font=font(29, "bold"), fill=COLORS["ink"])
    personas = [
        ("Domain expert", "0.3", 495, 245),
        ("Cross-field researcher", "0.3", 735, 245),
        ("Student", "0.2", 495, 385),
        ("Conference reviewer", "0.2", 735, 385),
    ]
    for name, weight, x, y in personas:
        node(draw, (x, y, x + 205, y + 105), name, f"weight {weight}", fill=COLORS["white"], outline=COLORS["line"], title_size=17)
    for label, x, w in [("entry recognition", 495, 170), ("narrative reconstruction", 685, 235), ("evidence verification", 495, 190)]:
        y = 535 if x != 495 or label == "entry recognition" else 586
        if label == "evidence verification":
            y = 586
        node(draw, (x, y, x + w, y + 40), label, fill=COLORS["white"], outline=COLORS["teal"], title_size=15)
    draw_wrapped(draw, "strengths, failures, answerability, repair intents", (690, 595), 250, font(18, "bold"), COLORS["blue"], align="center")

    node(draw, (1110, 215, 1390, 625), "Critic report", fill=COLORS["yellow_soft"], outline=COLORS["yellow"], title_size=26)
    for i, item in enumerate(["unrecoverable claim", "missing evidence", "weak grounding", "over-dense section"]):
        y = 305 + i * 58
        draw.ellipse((1150, y + 5, 1170, y + 25), fill=COLORS["yellow"])
        draw.text((1190, y), item, font=font(20, "bold"), fill=COLORS["ink"])

    rounded(draw, (1500, 165, 1805, 670), 18, COLORS["red_soft"], "#F4A3A0", 4)
    draw.text((1538, 195), "PosterRepairAgent", font=font(27, "bold"), fill=COLORS["ink"])
    for i, prop in enumerate(["compress section", "emphasize key claim", "relocate visual", "reduce dominance"]):
        node(draw, (1540, 270 + i * 78, 1765, 322 + i * 78), prop, fill=COLORS["white"], outline="#F4A3A0", title_size=17)
    draw.text((1548, 603), "bounded proposals", font=font(20, "bold"), fill=COLORS["red"])

    rounded(draw, (1930, 145, 2310, 700), 20, COLORS["green_soft"], COLORS["green"], 4)
    draw.text((1972, 178), "EvalAwareBalancerAgent", font=font(27, "bold"), fill=COLORS["ink"])
    draw_wrapped(draw, "copy storyboard, simulate layout, apply hard gates", (1985, 220), 270, font(19), COLORS["muted"], align="center")
    for i, gate in enumerate(["overflow", "overlap", "content retention", "reader coverage"]):
        chip(draw, 1995, 305 + i * 55, gate, COLORS["white"], COLORS["green"], size=17)
    for i, result in enumerate(["accept", "reject", "rescue", "rollback"]):
        good = result in {"accept", "rescue"}
        x = 1985 + (i % 2) * 145
        y = 545 + (i // 2) * 60
        chip(draw, x, y, result, COLORS["white"], COLORS["green"] if good else COLORS["red"], size=18)

    for s, e in [((340, 420), (435, 420)), ((1010, 420), (1105, 420)), ((1390, 420), (1495, 420)), ((1805, 420), (1925, 420))]:
        arrow(draw, s, e, COLORS["teal_dark"], 8, 22)
    save(img, "critic_repair_flow")


def key_metric_bars() -> None:
    img, draw = canvas(2400, 1280)
    draw.text((90, 50), "Key Reader-Facing Image-Only Metrics", font=font(46, "serif_bold"), fill=COLORS["black"])
    draw.text((92, 105), "Grouped horizontal bars; outlined automatic bars mark the best automatic system.", font=font(24), fill=COLORS["muted"])

    metrics = [
        ("QA answerability", [0.9590, 0.9129, 0.8929, 1.0000]),
        ("Checklist fulfillment", [0.9840, 0.9274, 0.9072, 0.9486]),
        ("Scan understanding", [0.9500, 0.9022, 0.7903, 0.9500]),
        ("Readability", [0.9640, 0.9500, 0.8463, 0.9614]),
        ("Layout balance", [0.9580, 0.9463, 0.8517, 0.9543]),
        ("Aesthetic coherence", [0.9540, 0.9326, 0.8180, 0.9514]),
    ]
    methods = ["GRASP-G", "PosterGen", "Paper2Poster", "Human GT"]
    colors = [COLORS["salmon"], COLORS["cream"], COLORS["mint"], COLORS["aqua"]]
    xmin, xmax = 0.75, 1.005
    chart = (360, 190, 2250, 1130)
    x1, y1, x2, y2 = chart
    draw.rectangle(chart, outline=COLORS["black"], width=5)

    for tick in [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        x = x1 + int((tick - xmin) / (xmax - xmin) * (x2 - x1))
        draw.line((x, y1, x, y2), fill="#DADADA", width=3)
        label = f"{tick:.2f}"
        tw, _ = text_size(draw, label, font(26, "serif"))
        draw.text((x - tw // 2, y2 + 20), label, font=font(26, "serif"), fill=COLORS["black"])

    legend_x = 1420
    rounded(draw, (legend_x, 42, 2245, 135), 18, COLORS["white"], "#DDDDDD", 3)
    lx = legend_x + 28
    for method, color in zip(methods, colors):
        draw.rectangle((lx, 72, lx + 34, 106), fill=color, outline=COLORS["black"], width=3)
        draw.text((lx + 48, 68), method, font=font(23, "serif"), fill=COLORS["black"])
        lx += 195

    row_h = 145
    bar_h = 22
    offsets = [-42, -14, 14, 42]
    for i, (metric, vals) in enumerate(metrics):
        cy = y1 + 88 + i * row_h
        draw.text((90, cy - 20), metric, font=font(28, "serif_bold"), fill=COLORS["black"])
        best_auto = max(range(3), key=lambda idx: vals[idx])
        for j, val in enumerate(vals):
            y = cy + offsets[j]
            bx2 = x1 + int((val - xmin) / (xmax - xmin) * (x2 - x1))
            outline_w = 6 if j == best_auto else 3
            draw.rectangle((x1, y, bx2, y + bar_h), fill=colors[j], outline=COLORS["black"], width=outline_w)
            value = f"{val:.3f}"
            draw.text((min(bx2 + 12, x2 - 72), y - 4), value, font=font(18, "serif"), fill=COLORS["black"])
            if j == best_auto:
                draw.text((bx2 + 82, y - 6), "*", font=font(24, "serif_bold"), fill=COLORS["black"])

    draw.text((360, 1190), "Score", font=font(28, "serif_bold"), fill=COLORS["black"])
    save(img, "key_metric_bars")


def main() -> None:
    comparison_pipeline()
    pipeline_graspg()
    reader_goal_curator()
    critic_repair_flow()
    key_metric_bars()


if __name__ == "__main__":
    main()
