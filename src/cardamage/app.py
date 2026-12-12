"""Gradio web app: upload one photo, see the grade, the reasons and each damage.

No model or grading logic lives here; it only calls pipeline.analyze().
"""

import logging
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from cardamage.config import load_config, resolve
from cardamage.grading import describe_rules, pretty
from cardamage.pipeline import analyze, load_models
from cardamage.visualize import build_viewer_html

log = logging.getLogger(__name__)

NOTE = "Screening demo only. Not a repair-cost estimate or insurance decision."
VISIBLE_ONLY = "Based on visible damage only; structural or mechanical damage cannot be judged from a photo."
HEADERS = ["#", "Damage", "Part", "Confidence"]


def shrink(image: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most max_side."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def run_photo(image_rgb, models, rules: dict, max_side: int) -> tuple[str, str, list[list]]:
    """Analyze one RGB image. Returns (result view HTML, result text, table rows)."""
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3:
        return "", "Please upload a valid JPG or PNG image.", []
    try:
        bgr = shrink(cv2.cvtColor(image_rgb[..., :3], cv2.COLOR_RGB2BGR), max_side)
        result, _ = analyze(bgr, models, rules, with_polygons=True)
    except Exception:
        log.exception("analysis failed")
        return "", "Could not analyze this file. Please upload a valid JPG or PNG image.", []
    rows = [[i + 1, pretty(d["type"]), pretty(d["part"]), d["conf"]] for i, d in enumerate(result["damages"])]
    view = build_viewer_html(bgr, result)
    if not rows:
        return view, "No damage found", []
    why = "; ".join(result["reasons"])
    return view, f"Overall grade: {result['grade']}\nWhy: {why}\n{VISIBLE_ONLY}", rows


def build_ui(models, rules: dict, max_side: int, examples: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Car damage grading") as demo:
        gr.Markdown("# Car damage detection and severity grading\nUpload one JPG or PNG photo of a car.")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Car photo", sources=["upload"], height=480)
            out_view = gr.HTML(label="Result", padding=False)
        button = gr.Button("Analyze", variant="primary")
        text = gr.Textbox(label="Result", interactive=False)
        table = gr.Dataframe(headers=HEADERS, interactive=False, label="Damages")
        with gr.Accordion("How grades are decided", open=False):
            gr.Markdown(describe_rules(rules))
        gr.Markdown(f"*{NOTE}*")
        button.click(lambda im: run_photo(im, models, rules, max_side), inp, [out_view, text, table])
        if examples:
            gr.Examples(examples=examples, inputs=inp, label="Examples (test split)")
    return demo


def serve(share: bool = False) -> None:
    """Start the app with the settings from config.yaml."""
    cfg = load_config()
    app = cfg["app"]
    test_list = resolve(cfg["data"]["processed_dir"]) / "damage" / "splits" / "test.txt"
    examples = []
    if test_list.exists():
        lines = test_list.read_text(encoding="utf-8").splitlines()[:4]
        examples = [p for p in lines if Path(p).exists()]
    demo = build_ui(load_models(), cfg["grading"], app["max_side"], examples)
    demo.launch(
        server_name=app["host"],
        server_port=app["port"],
        share=share,
        show_error=True,
        max_file_size=f"{app['max_upload_mb']}mb",
        allowed_paths=[str(Path(p).parent) for p in examples[:1]],
    )
