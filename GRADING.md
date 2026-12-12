# Grading rules

How a photo gets its overall grade: **none, minor, moderate or severe**. Every number below is a setting in the
`grading` section of `config.yaml`, and the app shows the same summary under "How grades are decided".

The grade only describes **visible damage**. It is a screening aid, not a repair-cost estimate, an insurance
decision or a safety check.

## What the rules look at

The damage model finds damages (type + outline) and the parts model finds car parts. Each damage is matched to the
part it overlaps most. In these rules a **panel** is one such part (hood, front bumper, fender, windshield, ...).

| Input | Meaning |
|---|---|
| Damage type | dent, scratch, paint chip, flaking, corrosion, cracked, broken part, missing part |
| Part | the matched part, or "unknown part" when the damage touches no detected part |
| Share of part | damaged pixels of that part / all pixels of the part |
| Panels affected | number of different parts that have damage |
| Car coverage | all damage on the car together / the area of all detected parts (the "visible car") |
| Confidence | how sure the model is, 0 to 1 |

## The grades

**The highest level that applies wins.**

| Grade | It applies when any of these is true |
|---|---|
| **Severe** | Cracked, broken or missing glass (windshield, front window, back window, back windshield) |
| | Significant damage on **3 or more** panels |
| | A **dent** covering **60% or more** of its panel (major deformation) |
| | Damage covering **25% or more** of the visible car |
| **Moderate** | A cracked or broken part, or a missing part (any panel) |
| | Damage covering **30% or more** of its panel, alone or added up over several detections on that panel |
| | **3 or more** dents (a cluster) |
| | Damage of any kind on **3 or more** panels |
| | Damage covering **10% or more** of the visible car |
| **Minor** | Damage was found, but none of the rules above apply: small scratches, paint chips, flaking, corrosion or small dents |
| **None** | No damage detected at 0.4 confidence or higher |

"Significant damage" on a panel means any damage type except scratch, paint chip, flaking and corrosion, or one of
those four covering 30% or more of the panel.

## Confidence

Every rule ignores detections below `min_conf` (0.4). Panels are counted from `panel_conf` (0.3), so a faint third
damaged panel still counts; such a faint detection cannot trigger any other rule on its own.

## The reasons

The result lists the rules that decided the grade (at most four), for example:

- `broken part on quarter panel: cracked or broken`
- `dent on back door: covers 35% of the part`
- `fender: damages together cover 40% of the part`
- `damage covers 42% of the visible car`
- `significant damage on 3 panels`

A minor photo says "only small damage: no rule for moderate or severe applies".

## Settings (`config.yaml`, section `grading`)

| Setting | Default | What it does |
|---|---|---|
| `min_conf` | 0.4 | detections below this are ignored |
| `panel_conf` | 0.3 | lower bar used only for counting panels |
| `cosmetic_types` | scratch, paint_chip, flaking, corrosion | not "significant" unless large |
| `crack_types` | cracked, broken_part | make a photo at least moderate |
| `glass_parts` | windshield, front_window, back_window, back_windshield | cracked, broken or missing here is severe |
| `large_share` | 0.30 | share of a panel that makes damage at least moderate |
| `major_share` | 0.60 | share of a panel that makes a `major_types` damage severe |
| `major_types` | dent | types for the major-share rule |
| `dent_cluster` | 3 | number of dents that makes a photo moderate |
| `severe_panels` | 3 | panels with significant damage for severe |
| `moderate_panels` | 3 | panels with any damage for moderate |
| `moderate_coverage` | 0.10 | car coverage for moderate |
| `severe_coverage` | 0.25 | car coverage for severe |

`major_types` is only `dent` on purpose: in this dataset "broken part" and "missing part" labels often cover a whole
panel, so their share of the part says little about how bad the damage is. When this rule also applied to them (before
the other changes below), 72
of the 122 test photos came out severe.

## How the rules were made

They follow a written severity table (none / minor / moderate / severe by kind and size of damage), translated
into what the two models can measure. They were then checked on the 122 test photos and on single photos where the
grade looked wrong, and adjusted:

| Change | Why |
|---|---|
| Major-share rule only for dents | broken/missing labels cover whole panels, so almost everything became severe |
| Car coverage rule (10% / 25%) | a car with its front destroyed came out moderate, because the damage was split into many detections on only two panels |
| Panels counted from confidence 0.3 | the same car's broken headlight (0.36) was ignored, so only two panels counted |
| Damages on one panel add up | two dents covering 22% and 18% of a fender came out minor |

Grades on the 122 test photos: 13 none, 17 minor, 33 moderate, 59 severe. The test photos come from a damage
dataset, so they are mostly clearly damaged cars.

## Limits

- **Only visible damage.** The severity table also lists size limits in cm, creased metal and structural or
  mechanical impact (bent frame, wheels, leaks, doors that will not work). A photo cannot show those, so they are not
  assessed. A "minor" photo can still hide structural damage.
- **The thresholds are a reading of the table, not measured.** It gives no numbers for share of a panel, car
  coverage or confidence, and the grades have not been checked against photos rated by a person.
- **The damage model is weak** (mask mAP50 0.128 on the test split, see TRAINING.md). Missed damage lowers a grade,
  and a false detection can raise one, especially through the panel count.
- **Part names have no left or right.** Two damaged fenders count as one panel.
- **Overlapping detections count twice** when damages on one panel are added up, so that total can read high.
- **No part found:** a damage with no matching part still counts for its type, but has no share and adds no panel.

## Where it lives in the code

| File | Role |
|---|---|
| `src/cardamage/grading.py` | `grade_by_rules()` and the summary shown in the app |
| `src/cardamage/pipeline.py` | `analyze()`: runs both models, matches damage to parts, computes car coverage |
| `tests/test_grading.py` | a test for every rule |
