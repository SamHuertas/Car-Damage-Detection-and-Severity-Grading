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
    return 0


if __name__ == "__main__":
    sys.exit(main())
