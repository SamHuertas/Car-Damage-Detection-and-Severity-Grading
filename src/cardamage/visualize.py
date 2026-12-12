"""Show a result: an annotated image for `predict`, and the hover view for the web app.

Both number the damages the same way and use the same color per number.
"""

import base64
import html

import cv2
import numpy as np

from cardamage.grading import pretty

FONT = cv2.FONT_HERSHEY_SIMPLEX
GRADE_COLORS = {  # BGR
    "none": (80, 160, 80),
    "minor": (60, 200, 230),
    "moderate": (0, 140, 255),
    "severe": (40, 40, 220),
}
PALETTE = [  # BGR, repeats after 8 damages
    (0, 0, 255),
    (255, 128, 0),
    (0, 200, 0),
    (200, 0, 200),
    (0, 200, 200),
    (255, 0, 0),
    (0, 128, 255),
    (128, 0, 255),
]


def color(i: int) -> tuple[int, int, int]:
    return PALETTE[i % len(PALETTE)]


# ---- annotated image (predict command) ----------------------------------------------------


def place_badges(
    points: list[tuple[int, int]], radius: int, image_shape: tuple[int, int]
) -> list[tuple[int, int]]:
    """Move badge centres apart so circles of `radius` do not overlap (pure).

    points are wanted centres in priority order; each is nudged to the nearest free spot inside
    the image. If nothing is free, the spot farthest from the others is used.
    """
    height, width = image_shape
    min_dist = 2 * radius + 2
    placed: list[tuple[int, int]] = []
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    for px, py in points:
        candidates = [(px, py)] + [
            (px + dx * k * (radius + 2), py + dy * k * (radius + 2))
            for k in range(1, 6)
            for dx, dy in directions
        ]
        best, best_gap = None, -1.0
        for cx, cy in candidates:
            cx = min(max(cx, radius), max(width - radius, radius))
            cy = min(max(cy, radius), max(height - radius, radius))
            gap = min((np.hypot(cx - ox, cy - oy) for ox, oy in placed), default=1e9)
            if gap >= min_dist:
                best = (cx, cy)
                break
            if gap > best_gap:
                best, best_gap = (cx, cy), gap
        placed.append(best)
    return placed


def _badge(canvas: np.ndarray, centre, radius: int, bgr, number: int, scale: float) -> None:
    """Colored circle with the damage number in the middle."""
    cv2.circle(canvas, centre, radius, bgr, -1, cv2.LINE_AA)
    cv2.circle(canvas, centre, radius, (255, 255, 255), 1, cv2.LINE_AA)
    text, fs = str(number), scale * 0.55
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
    org = (centre[0] - tw // 2, centre[1] + th // 2)
    cv2.putText(canvas, text, org, FONT, fs, (255, 255, 255), 1, cv2.LINE_AA)


def _inside_point(mask: np.ndarray) -> tuple[int, int]:
    """The point of the mask farthest from its edge."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    return int(x), int(y)


def draw_result(image: np.ndarray, masks: np.ndarray, result: dict) -> np.ndarray:
    """The BGR photo with colored masks and numbered badges, plus a legend panel on the right.

    Big masks are drawn first so small ones stay visible on top.
    """
    damages, grade = result["damages"], result["grade"]
    height, width = image.shape[:2]
    scale = max(0.45, min(1.0, height / 700))
    radius = round(11 * scale + 3)
    order = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))

    overlay = image.copy()
    for i in order:
        overlay[masks[i].astype(bool)] = color(i)
    photo = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
    anchors: dict[int, tuple[int, int]] = {}
    for i in order:
        m = masks[i].astype(np.uint8)
        if m.any():
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(photo, contours, -1, color(i), 2)
            anchors[i] = _inside_point(m)
    ids = sorted(anchors, key=lambda i: -damages[i]["conf"])
    for i, centre in zip(ids, place_badges([anchors[i] for i in ids], radius, (height, width))):
        _badge(photo, centre, radius, color(i), i + 1, scale)

    # legend panel: grade header, then one row per damage (most confident first if space runs out)
    pad, fs = int(10 * scale) + 4, scale * 0.7
    row_h = max(2 * radius + 8, int(34 * scale))
    header = f"Grade: {grade}"
    (hw, hh), _ = cv2.getTextSize(header, FONT, fs * 1.15, 2)
    header_h = hh + 2 * pad
    room = max((height - header_h - pad) // row_h, 0)
    shown = sorted(ids[: max(room - 1, 0)] if len(ids) > room else ids)
    rows = [
        (i, f"{pretty(damages[i]['type'])} on {pretty(damages[i]['part'])}  {damages[i]['conf']:.2f}")
        for i in shown
    ]
    text_w = max([cv2.getTextSize(t, FONT, fs, 1)[0][0] for _, t in rows] + [hw])
    panel_w = int(text_w + 3 * pad + 2 * radius)
    panel = np.full((height, panel_w, 3), (38, 38, 38), np.uint8)
    cv2.rectangle(panel, (0, 0), (panel_w, header_h), GRADE_COLORS[grade], -1)
    cv2.putText(panel, header, (pad, header_h - pad), FONT, fs * 1.15, (255, 255, 255), 2, cv2.LINE_AA)
    y = header_h + row_h // 2
    for i, text in rows:
        _badge(panel, (pad + radius, y), radius, color(i), i + 1, scale)
        (_, th), _ = cv2.getTextSize(text, FONT, fs, 1)
        cv2.putText(
            panel, text, (2 * pad + 2 * radius, y + th // 2), FONT, fs, (255, 255, 255), 1, cv2.LINE_AA
        )
        y += row_h
    if len(ids) > len(shown):
        more = f"+ {len(ids) - len(shown)} more (see JSON)"
        cv2.putText(panel, more, (pad, y), FONT, fs, (180, 180, 180), 1, cv2.LINE_AA)
    return np.hstack([photo, panel])


# ---- hover view (web app) -----------------------------------------------------------------
# The photo is shown untouched. A transparent SVG layer holds one outline per damage; hovering a
# legend row (or the damage in the photo) highlights it and greys the rest. Pure CSS, no scripts.

CSS = """
.cd-wrap{display:flex;flex-direction:column;gap:12px}
.cd-photo{position:relative;width:fit-content;max-width:100%;margin:0 auto;line-height:0}
.cd-photo img{display:block;max-width:100%;max-height:480px;width:auto;height:auto}
.cd-photo svg{position:absolute;inset:0;width:100%;height:100%}
.cd-poly{fill:var(--c);fill-opacity:.28;stroke:var(--c);stroke-opacity:.9;stroke-width:2;
 vector-effect:non-scaling-stroke;pointer-events:all;transition:fill-opacity .1s,stroke-opacity .1s}
.cd:has(.cd-row:hover) .cd-poly,.cd:has(.cd-poly:hover) .cd-poly{
 fill:#888;stroke:#888;fill-opacity:.12;stroke-opacity:.35;stroke-width:1}
.cd-legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:4px 12px;
 max-height:360px;overflow:auto;font-size:14px}
.cd-grade{grid-column:1/-1;padding:8px 12px;border-radius:6px;color:#fff;font-weight:600}
.cd-row{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;cursor:default;
 transition:opacity .1s}
.cd-sw{flex:none;width:22px;height:22px;border-radius:50%;background:var(--c);color:#fff;
 font-size:12px;font-weight:600;display:flex;align-items:center;justify-content:center}
.cd-row i{margin-left:auto;font-style:normal;opacity:.7}
.cd-why{grid-column:1/-1;font-size:13px;margin:2px 0 6px}.cd-why ul{margin:2px 0 0 18px;padding:0}
.cd-hint{grid-column:1/-1;opacity:.6;font-size:12px}
"""


def _css_rgb(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"rgb({r},{g},{b})"


def _svg_path(polygons: list[list[list[int]]]) -> str:
    return " ".join("M" + " L".join(f"{x} {y}" for x, y in poly) + " Z" for poly in polygons)


def build_viewer_html(image_bgr: np.ndarray, result: dict) -> str:
    """HTML (photo + hover layer + grade, reasons and legend) for a result with polygons."""
    height, width = image_bgr.shape[:2]
    _ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    img_src = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    damages = result["damages"]
    # big outlines first in the DOM so small ones sit on top and can be hovered
    order = sorted(range(len(damages)), key=lambda i: -damages[i]["area_fraction"])
    paths = "".join(
        f'<path class="cd-poly p{i}" style="--c:{_css_rgb(color(i))}" '
        f'd="{_svg_path(damages[i].get("polygons", []))}"/>'
        for i in order
    )
    hover = "".join(
        f".cd:has(.r{i}:hover) .p{i},.cd:has(.p{i}:hover) .p{i}"
        "{fill:var(--c);stroke:var(--c);fill-opacity:.5;stroke-opacity:1;stroke-width:3}"
        f".cd:has(.r{i}:hover) .r{i},.cd:has(.p{i}:hover) .r{i}{{background:rgba(128,128,128,.28)}}"
        f".cd:has(.r{i}:hover) .cd-row:not(.r{i}),.cd:has(.p{i}:hover) .cd-row:not(.r{i})"
        "{opacity:.5}"
        f".cd:has(.r{i}:hover) .cd-row:not(.r{i}) .cd-sw,"
        f".cd:has(.p{i}:hover) .cd-row:not(.r{i}) .cd-sw{{background:#9a9a9a}}"
        for i in range(len(damages))
    )
    rows = "".join(
        f'<div class="cd-row r{i}" style="--c:{_css_rgb(color(i))}">'
        f'<span class="cd-sw">{i + 1}</span>'
        f"<span>{html.escape(pretty(d['type']))} on {html.escape(pretty(d['part']))}</span>"
        f"<i>{d['conf']:.2f}</i></div>"
        for i, d in enumerate(damages)
    )
    why = "".join(f"<li>{html.escape(r)}</li>" for r in result["reasons"])
    why_html = f'<div class="cd-why"><b>Why:</b><ul>{why}</ul></div>' if why else ""
    hint = '<div class="cd-hint">Hover a row, or a spot on the photo, to focus on one damage.</div>'
    grade_bar = (
        f'<div class="cd-grade" style="background:{_css_rgb(GRADE_COLORS[result["grade"]])}">'
        f"Grade: {html.escape(result['grade'])}</div>"
    )
    return (
        f'<div class="cd"><style>{CSS}{hover}</style><div class="cd-wrap">'
        f'<div class="cd-photo"><img src="{img_src}" alt="uploaded car photo">'
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">{paths}</svg></div>'
        f'<div class="cd-legend">{grade_bar}{why_html}{rows}{hint if damages else ""}</div>'
        "</div></div>"
    )
