#!/usr/bin/env python3
"""Single entry point for the project. Subcommands are added step by step."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run.py", description=__doc__)
    # Register new steps here: sub = subparsers.add_parser("name"); sub.set_defaults(func=...)
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    return func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
