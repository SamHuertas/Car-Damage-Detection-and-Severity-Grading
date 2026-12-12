import numpy as np
from test_grading import RULES

from cardamage.pipeline import analyze, car_coverage, match_damage_to_parts
from cardamage.visualize import draw_result, place_badges


def mask(r0, r1, c0, c1, size=10):
    m = np.zeros((size, size), bool)
    m[r0:r1, c0:c1] = True
    return m


def test_match_picks_largest_overlap_and_share():
    parts = np.stack([mask(0, 10, 0, 5), mask(0, 10, 5, 10)])  # 50 px each
    damage = np.stack([mask(2, 4, 3, 9)])  # 4 px in the left part, 8 in the right
    ((label, share),) = match_damage_to_parts(damage, parts, ["door", "hood"])
    assert label == "hood" and abs(share - 8 / 50) < 1e-6


def test_match_no_overlap_and_empty():
    parts = np.stack([mask(0, 2, 0, 2)])
    assert match_damage_to_parts(np.stack([mask(8, 10, 8, 10)]), parts, ["door"]) == [(None, 0.0)]
    empty = np.zeros((0, 10, 10), bool)
    assert match_damage_to_parts(empty, empty, []) == []
    assert match_damage_to_parts(np.stack([mask(0, 2, 0, 2)]), empty, []) == [(None, 0.0)]


def test_car_coverage():
    car = np.stack([mask(0, 10, 0, 5), mask(0, 10, 5, 10)])  # the whole image is car
    assert car_coverage(np.stack([mask(0, 5, 0, 10)]), car) == 0.5
    assert car_coverage(np.zeros((0, 10, 10), bool), car) == 0.0
    assert car_coverage(np.stack([mask(0, 5, 0, 10)]), np.zeros((0, 10, 10), bool)) is None
    assert car_coverage(np.stack([mask(5, 10, 5, 10)]), np.stack([mask(0, 2, 0, 2)])) == 0.0


def test_analyze_grades_and_explains():
    image = np.zeros((20, 20, 3), np.uint8)
    models = {
        "damage": lambda im: [("broken_part", 0.9, mask(2, 6, 2, 6, 20))],
        "parts": lambda im: [("hood", 0.8, mask(0, 10, 0, 10, 20))],
    }
    result, masks = analyze(image, models, RULES, name="x.jpg", with_polygons=True)
    assert set(result) == {"image", "grade", "reasons", "car_coverage", "damages"}
    assert result["grade"] == "moderate" and result["car_coverage"] == 0.16
    d = result["damages"][0]
    assert (d["type"], d["part"], d["part_share"], d["area_fraction"]) == ("broken_part", "hood", 0.16, 0.04)
    assert any("broken part on hood" in r for r in result["reasons"])
    assert len(d["polygons"][0]) >= 3 and masks.shape == (1, 20, 20)


def test_analyze_no_detections():
    models = {"damage": lambda im: [], "parts": lambda im: []}
    result, _ = analyze(np.zeros((20, 20, 3), np.uint8), models, RULES)
    assert result["grade"] == "none" and result["damages"] == [] and result["car_coverage"] is None


def test_draw_result_adds_legend_panel():
    image = np.zeros((40, 40, 3), np.uint8)
    masks = np.stack([mask(5, 20, 5, 20, 40)])
    result = {"grade": "minor", "damages": [{"type": "dent", "part": "hood", "conf": 0.8}]}
    out = draw_result(image, masks, result)
    assert out.shape[0] == 40 and out.shape[1] > 40


def test_badges_do_not_overlap_and_stay_inside():
    centres = place_badges([(100, 100)] * 4, 10, (300, 300))
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.hypot(centres[i][0] - centres[j][0], centres[i][1] - centres[j][1]) >= 20
    assert place_badges([(0, 0)], 10, (100, 100)) == [(10, 10)]
