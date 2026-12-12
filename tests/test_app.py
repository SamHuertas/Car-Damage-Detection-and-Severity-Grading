import numpy as np
from test_grading import RULES

from cardamage.app import run_photo, shrink
from cardamage.visualize import build_viewer_html

NO_MODELS = {"damage": lambda im: [], "parts": lambda im: []}


def test_invalid_input_gives_message():
    view, text, rows = run_photo(None, NO_MODELS, RULES, 100)
    assert view == "" and "valid" in text and rows == []


def test_no_damage_message():
    _, text, rows = run_photo(np.zeros((20, 20, 3), np.uint8), NO_MODELS, RULES, 100)
    assert text == "No damage found" and rows == []


def test_result_text_and_rows():
    m = np.zeros((20, 20), bool)
    m[2:8, 2:8] = True
    models = {"damage": lambda im: [("dent", 0.9, m)], "parts": lambda im: []}
    _, text, rows = run_photo(np.zeros((20, 20, 3), np.uint8), models, RULES, 100)
    assert text.startswith("Overall grade: minor\nWhy:") and rows == [[1, "dent", "unknown part", 0.9]]


def test_shrink():
    assert max(shrink(np.zeros((400, 200, 3), np.uint8), 100).shape[:2]) == 100


def test_viewer_html_has_rows_outlines_reasons_and_hover_rules():
    damage = {"type": "dent", "part": "hood", "conf": 0.8, "area_fraction": 0.1}
    result = {
        "grade": "moderate",
        "reasons": ["dent on hood: covers 35% of the part"],
        "damages": [
            {**damage, "polygons": [[[1, 1], [8, 1], [8, 8]]]},
            {**damage, "type": "scratch", "part": None, "polygons": [[[2, 2], [4, 2], [4, 4]]]},
        ],
    }
    html = build_viewer_html(np.zeros((10, 10, 3), np.uint8), result)
    assert html.count('class="cd-row') == 2 and html.count("cd-poly p") == 2
    assert ".cd:has(.r1:hover) .p1" in html and "scratch on unknown part" in html
    assert "covers 35% of the part" in html and "data:image/jpeg;base64," in html
