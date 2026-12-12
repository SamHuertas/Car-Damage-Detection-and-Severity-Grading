"""Rule-based severity grade (none / minor / moderate / severe). Pure Python, see GRADING.md."""

GRADES = ["none", "minor", "moderate", "severe"]


def pretty(name: str | None) -> str:
    """front_bumper -> 'front bumper'; None -> 'unknown part'."""
    return "unknown part" if name is None else name.replace("_", " ")


def grade_by_rules(damages: list[dict], rules: dict, coverage: float | None = None) -> tuple[str, list[str]]:
    """Grade one photo from its damages. Returns (grade, reasons).

    Each damage dict needs type, part (or None), conf and part_share (share of its part that is
    damaged). coverage is the share of the visible car covered by damage (None if unknown).
    Reasons name the rules that decided the grade, at most four. The highest grade wins.
    """
    used = [d for d in damages if d["conf"] >= rules["min_conf"]]
    if not used:
        return "none", []
    cosmetic = set(rules["cosmetic_types"])
    cracks = set(rules["crack_types"])
    glass = set(rules["glass_parts"])
    major_types = set(rules["major_types"])
    severe: list[str] = []
    moderate: list[str] = []

    # panels are counted from a lower confidence than the other rules use
    all_panels, significant_panels = set(), set()
    for d in damages:
        if d["conf"] >= rules["panel_conf"] and d["part"] is not None:
            all_panels.add(d["part"])
            if d["type"] not in cosmetic or d["part_share"] >= rules["large_share"]:
                significant_panels.add(d["part"])

    # rules for single damages
    for d in used:
        kind, part, share = d["type"], d["part"], d["part_share"]
        name = f"{pretty(kind)} on {pretty(part)}"
        if part in glass and (kind in cracks or kind == "missing_part"):
            severe.append(f"{name}: glass damage")
        if kind in major_types and share >= rules["major_share"]:
            severe.append(f"{name}: covers {share:.0%} of the part (major deformation)")
        if kind in cracks:
            moderate.append(f"{name}: cracked or broken")
        elif kind == "missing_part":
            moderate.append(f"{name}: missing part")
        elif share >= rules["large_share"]:
            moderate.append(f"{name}: covers {share:.0%} of the part")

    # several smaller damages on one panel add up (overlapping ones count twice: approximate)
    # (only when no single damage on that panel reached the bar already)
    per_part: dict[str, list[float]] = {}
    for d in used:
        if d["part"] is not None:
            per_part.setdefault(d["part"], []).append(d["part_share"])
    for part, shares in per_part.items():
        if len(shares) > 1 and max(shares) < rules["large_share"] <= sum(shares):
            moderate.append(f"{pretty(part)}: damages together cover {min(sum(shares), 1):.0%} of the part")

    # rules for the whole photo
    dents = sum(d["type"] == "dent" for d in used)
    if dents >= rules["dent_cluster"]:
        moderate.append(f"{dents} dents (cluster)")
    if len(significant_panels) >= rules["severe_panels"]:
        severe.append(f"significant damage on {len(significant_panels)} panels")
    elif len(all_panels) >= rules["moderate_panels"]:
        moderate.append(f"damage spread over {len(all_panels)} panels")
    if coverage is not None:
        if coverage >= rules["severe_coverage"]:
            severe.append(f"damage covers {coverage:.0%} of the visible car")
        elif coverage >= rules["moderate_coverage"]:
            moderate.append(f"damage covers {coverage:.0%} of the visible car")

    if severe:
        return "severe", _unique(severe)
    if moderate:
        return "moderate", _unique(moderate)
    return "minor", ["only small damage: no rule for moderate or severe applies"]


def _unique(items: list[str], limit: int = 4) -> list[str]:
    """Keep order, drop repeats, cap the length."""
    return list(dict.fromkeys(items))[:limit]


def describe_rules(rules: dict) -> str:
    """Short markdown summary of the rules with the configured numbers (shown in the app)."""

    def pct(x: float) -> str:
        return f"{x:.0%}"

    glass = ", ".join(pretty(g) for g in rules["glass_parts"])
    return f"""Grades come from rules on what the models can see. The highest level that applies wins.

**Severe**
- cracked, broken or missing glass ({glass})
- significant damage on {rules["severe_panels"]} or more panels
- a dent covering {pct(rules["major_share"])} or more of its panel
- damage covering {pct(rules["severe_coverage"])} or more of the visible car

**Moderate**
- a cracked or broken part, or a missing part
- damage covering {pct(rules["large_share"])} or more of its panel (several damages on one panel add up)
- {rules["dent_cluster"]} or more dents
- damage on {rules["moderate_panels"]} or more panels
- damage covering {pct(rules["moderate_coverage"])} or more of the visible car

**Minor**: damage found, but no rule above applies.
**None**: nothing detected.

Detections below {pct(rules["min_conf"])} confidence are ignored; panels are counted from
{pct(rules["panel_conf"])}. Only visible damage is judged: size in cm, creased metal and structural or
mechanical damage cannot be assessed from a photo. Part names have no left or right, so two damaged
fenders count as one panel."""
