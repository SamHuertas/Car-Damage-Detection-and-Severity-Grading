from cardamage.config import load_config
from cardamage.grading import describe_rules, grade_by_rules

RULES = {
    "min_conf": 0.4,
    "panel_conf": 0.3,
    "cosmetic_types": ["scratch", "paint_chip", "flaking", "corrosion"],
    "crack_types": ["cracked", "broken_part"],
    "glass_parts": ["windshield", "front_window", "back_window", "back_windshield"],
    "large_share": 0.3,
    "major_share": 0.6,
    "major_types": ["dent"],
    "dent_cluster": 3,
    "severe_panels": 3,
    "moderate_panels": 3,
    "moderate_coverage": 0.10,
    "severe_coverage": 0.25,
}


def det(kind, part, share=0.05, conf=0.8):
    return {"type": kind, "part": part, "part_share": share, "conf": conf}


def grade(damages, coverage=None, **changes):
    return grade_by_rules(damages, {**RULES, **changes}, coverage)


def test_config_has_every_rule():
    assert set(load_config("grading")) == set(RULES)


def test_none_and_low_confidence_ignored():
    assert grade([]) == ("none", [])
    assert grade([det("broken_part", "hood", conf=0.3)])[0] == "none"


def test_minor_for_small_cosmetic():
    g, why = grade([det("scratch", "hood"), det("paint_chip", "front_door")])
    assert g == "minor" and why


def test_moderate_cases():
    assert grade([det("broken_part", "front_bumper")])[0] == "moderate"
    assert grade([det("missing_part", "grille")])[0] == "moderate"
    assert grade([det("dent", "hood", share=0.4)])[0] == "moderate"
    assert grade([det("dent", "hood")] * 3)[0] == "moderate"
    assert grade([det("scratch", "hood"), det("scratch", "roof"), det("scratch", "fender")])[0] == "moderate"


def test_severe_cases():
    assert grade([det("cracked", "windshield")])[0] == "severe"
    assert grade([det("dent", "hood", share=0.7)])[0] == "severe"
    g, why = grade([det("dent", "hood"), det("broken_part", "fender"), det("dent", "front_door")])
    assert g == "severe" and any("3 panels" in r for r in why)


def test_big_broken_part_is_not_major_deformation():
    assert grade([det("broken_part", "hood", share=0.9)])[0] == "moderate"


def test_unknown_part_still_counts_its_type():
    assert grade([det("broken_part", None, share=0.0)])[0] == "moderate"


def test_damages_on_one_panel_add_up():
    g, why = grade([det("dent", "fender", share=0.22), det("dent", "fender", share=0.18)])
    assert g == "moderate" and any("together cover 40%" in r for r in why)


def test_car_coverage():
    one = [det("scratch", "hood")]
    assert grade(one, coverage=0.05)[0] == "minor"
    assert grade(one, coverage=0.12)[0] == "moderate"
    g, why = grade(one, coverage=0.30)
    assert g == "severe" and any("30% of the visible car" in r for r in why)


def test_faint_detection_only_counts_as_a_panel():
    faint = [det("dent", "hood"), det("broken_part", "fender"), det("dent", "grille", conf=0.35)]
    assert grade(faint)[0] == "severe"
    assert grade(faint, panel_conf=0.4)[0] == "moderate"
    two = [det("broken_part", "hood"), det("broken_part", "grille", conf=0.35)]
    assert grade(two, severe_panels=9)[0] == "moderate"


def test_describe_rules_uses_config_numbers():
    text = describe_rules({**RULES, "severe_coverage": 0.4})
    assert "40% or more of the visible car" in text and "windshield" in text


def test_sum_reason_not_repeated_when_one_damage_is_large():
    _, why = grade([det("dent", "hood", share=0.35), det("scratch", "hood", share=0.0)])
    assert not any("together" in r for r in why)
