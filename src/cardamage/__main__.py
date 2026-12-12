"""Command line: python -m cardamage <command> (see README.md and TRAINING.md)."""

import argparse
import logging
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cardamage", description="Car damage grading")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download the dataset into data/raw/")
    sub.add_parser("inspect", help="write outputs/inspect_report.md")
    sub.add_parser("prepare", help="convert, dedupe and split into data/processed/")

    p = sub.add_parser("train", help="train the damage or the parts model")
    p.add_argument("--task", choices=["damage", "parts"], required=True)
    p.add_argument("--model", help="e.g. yolov8n-seg.pt (default from config.yaml)")
    p.add_argument("--name", help="run folder name under runs/<task>/")
    p.add_argument("--epochs", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--no-overlap-mask", action="store_true", help="do not merge overlapping masks")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")

    p = sub.add_parser("evaluate", help="score weights on the test split")
    p.add_argument("--task", choices=["damage", "parts"], required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--tag", help="suffix for the metrics file names")
    p.add_argument("--imgsz", type=int, help="defaults to the training image size")

    p = sub.add_parser("predict", help="grade an image or a folder of images")
    p.add_argument("--source", required=True)
    p.add_argument("--limit", type=int)

    p = sub.add_parser("serve", help="start the web app")
    p.add_argument("--share", action="store_true", help="public Gradio link (e.g. on Colab)")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "download":
        from cardamage.data import download

        download()
    elif args.command == "inspect":
        from cardamage.data import inspect_dataset

        print(f"report written to {inspect_dataset()}")
    elif args.command == "prepare":
        from cardamage.data import prepare

        prepare()
    elif args.command == "train":
        from cardamage.train import train

        keys = ["model", "name", "epochs", "imgsz", "batch", "patience"]
        overrides = {k: getattr(args, k) for k in keys}
        if args.no_overlap_mask:
            overrides["overlap_mask"] = False
        train(args.task, overrides, resume=args.resume)
    elif args.command == "evaluate":
        from cardamage.train import evaluate

        evaluate(args.task, args.weights, args.tag, args.imgsz)
    elif args.command == "predict":
        from cardamage.pipeline import predict

        predict(args.source, args.limit)
    elif args.command == "serve":
        from cardamage.app import serve

        serve(share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
