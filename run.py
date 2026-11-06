#!/usr/bin/env python3
"""Single entry point for the project. Subcommands are added step by step."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Heavy libraries (torch, transformers, trl, sklearn) are imported inside each step, so --help and
# argument errors stay fast.


def _load_config(args: argparse.Namespace) -> dict:
    from spreekwoord.config import apply_smoke, load_train_config

    config = load_train_config(args.config)
    return apply_smoke(config) if getattr(args, "smoke", False) else config


def _check_final(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.split == "test" and not args.final:
        parser.error("the test split is for the final report only; pass --final to use it")


def _check_real_run(args: argparse.Namespace, config: dict) -> None:
    if not args.smoke:
        from spreekwoord.guards import draft_lexicon_warning, require_real_run

        require_real_run(config)
        warning = draft_lexicon_warning()
        if warning:
            print(warning, file=sys.stderr)


def cmd_build_lexicon(args: argparse.Namespace) -> int:
    from spreekwoord.lexicon_build import build_lexicon

    print(build_lexicon(args.lexicon_config))
    return 0


def cmd_generate_texts(args: argparse.Namespace) -> int:
    from spreekwoord.textgen import apply_textgen_smoke, generate_texts, load_textgen_config, textgen_problems

    config = load_textgen_config(args.config)
    if args.smoke:
        config = apply_textgen_smoke(config)
    else:
        problems = textgen_problems(config)
        if problems:
            raise SystemExit("Refusing a real run. Use --smoke to test, or fix:\n- " + "\n- ".join(problems))
    print(
        generate_texts(
            config, smoke=args.smoke, overwrite=args.overwrite, filter_proverbs=not args.no_proverb_filter
        )
    )
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    from spreekwoord.retrieval import retrieve_split

    print(retrieve_split(_load_config(args), args.split))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from spreekwoord.training import train

    config = _load_config(args)
    _check_real_run(args, config)
    limit = (config.get("smoke") or {}).get("train_limit") if args.smoke else args.limit
    print(train(config, train_limit=limit, allow_config_change=args.allow_config_change))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from spreekwoord.generation import generate
    from spreekwoord.training import run_dir_for

    config = _load_config(args)
    _check_real_run(args, config)
    if args.adapter == "none":
        adapter = None
    elif args.adapter is None:
        adapter = run_dir_for(config) / "adapter"
    else:
        adapter = Path(args.adapter)
    if adapter is not None and not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter at {adapter}; train first, or pass --adapter none for the base model")
    print(generate(config, args.split, adapter=adapter, final=args.final, limit=args.limit))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from spreekwoord.evaluation import evaluate

    config = _load_config(args)
    _check_real_run(args, config)
    print(evaluate(Path(args.generations), config))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from spreekwoord.evaluation import compare

    print(compare(Path(args.baseline), Path(args.model), _load_config(args)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run.py", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    def add(name: str, func, help_text: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("--config", default=None, help="train config (default: configs/train.yaml)")
        sub.set_defaults(func=func, parser=sub)
        return sub

    lexicon = add("build-lexicon", cmd_build_lexicon, "Build the draft lexicon, as set in configs/lexicon.yaml.")
    lexicon.add_argument("--lexicon-config", default=None, help="another settings file")

    texts = add("generate-texts", cmd_generate_texts, "Generate the input texts for all splits with a small LLM.")
    texts.add_argument("--smoke", action="store_true", help="a few texts under outputs; split files stay untouched")
    texts.add_argument("--overwrite", action="store_true", help="replace existing split files")
    texts.add_argument(
        "--no-proverb-filter", action="store_true", help="keep texts with lexicon proverbs (when no lexicon exists yet)"
    )

    retrieve = add("retrieve", cmd_retrieve, "Write retrieved candidate proverbs for a split.")
    retrieve.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    retrieve.add_argument("--final", action="store_true", help="allow the test split")

    train = add("train", cmd_train, "GRPO training on the train split; resumes from the last checkpoint.")
    train.add_argument("--smoke", action="store_true", help="apply the config's smoke overrides")
    train.add_argument("--limit", type=int, default=None, help="use only the first N train rows")
    train.add_argument(
        "--allow-config-change",
        action="store_true",
        help="resume a run whose config has changed (recorded in run_meta.yaml)",
    )

    generate = add("generate", cmd_generate, "Generate rewrites for a split.")
    generate.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    generate.add_argument("--final", action="store_true", help="allow the test split (final report only)")
    generate.add_argument(
        "--adapter", default=None, help="adapter folder (default: the run's adapter), or 'none' for the base model"
    )
    generate.add_argument("--smoke", action="store_true", help="use the smoke run and settings")
    generate.add_argument("--limit", type=int, default=None, help="use only the first N rows")

    evaluate = add("evaluate", cmd_evaluate, "Score a generations file with the reward components.")
    evaluate.add_argument("--generations", required=True, help="path to a generations .jsonl file")
    evaluate.add_argument("--smoke", action="store_true", help="use the smoke settings")

    compare = add("compare", cmd_compare, "Compare two scored models on the same texts with a paired bootstrap.")
    compare.add_argument("--baseline", required=True, help="the baseline's .scores.jsonl file")
    compare.add_argument("--model", required=True, help="the trained model's .scores.jsonl file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    if hasattr(args, "split") and hasattr(args, "final"):
        _check_final(args.parser, args)
    return func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
