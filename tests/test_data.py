from cardamage.__main__ import build_parser
from cardamage.data import group_by_hash, polygon_to_yolo_line, split_groups
from cardamage.train import train_settings

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_groups():
    return [[f"g{i}_a", f"g{i}_b"] if i % 5 == 0 else [f"g{i}_a"] for i in range(100)]


def test_polygon_normalized_and_clipped():
    line = polygon_to_yolo_line(3, [[0, 0], [100, 0], [150, 50], [-10, 50]], 100, 100)
    assert line == "3 0.000000 0.000000 1.000000 0.000000 1.000000 0.500000 0.000000 0.500000"


def test_polygon_with_too_few_points_skipped():
    assert polygon_to_yolo_line(0, [[1, 1], [2, 2]], 10, 10) is None


def test_group_by_hash():
    groups = group_by_hash({"a": 0b0000, "b": 0b0001, "c": 0b1111_1111}, 2)
    assert ["a", "b"] in groups and ["c"] in groups


def test_no_group_crosses_splits():
    groups = make_groups()
    out = split_groups(groups, RATIOS, seed=1)
    where = {f: s for s, files in out.items() for f in files}
    assert all(len({where[f] for f in g}) == 1 for g in groups)
    assert sum(len(v) for v in out.values()) == sum(len(g) for g in groups)


def test_split_deterministic_and_close_to_ratios():
    a, b = split_groups(make_groups(), RATIOS, 7), split_groups(make_groups(), RATIOS, 7)
    assert a == b
    assert abs(len(a["train"]) / sum(len(v) for v in a.values()) - 0.7) < 0.05


def test_train_settings_merge_and_name():
    s = train_settings("damage", {"epochs": 3, "batch": None})
    assert s["epochs"] == 3 and s["batch"] == 8 and s["imgsz"] == 640
    assert s["model"] == "yolov8s-seg.pt" and s["name"] == "yolov8s"
    assert train_settings("damage", {"model": "yolov8n-seg.pt"})["name"] == "yolov8n"
    assert "damage" not in s and "parts" not in s


def test_cli_parses_commands():
    assert build_parser().parse_args(["prepare"]).command == "prepare"
    args = build_parser().parse_args(["train", "--task", "parts", "--epochs", "2"])
    assert args.task == "parts" and args.epochs == 2
