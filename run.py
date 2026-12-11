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
    seed = getattr(args, "seed", None)
    if seed is not None and seed != config["seed"]:
        # Another training seed is another run, in its own folder next to the configured one.
        config["seed"] = seed
        config["run_name"] = f"{config['run_name']}-seed{seed}"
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


def _outputs_dir() -> Path:
    from spreekwoord.paths import load_paths

    return load_paths()["outputs_dir"]


def cmd_rating_sheet(args: argparse.Namespace) -> int:
    from spreekwoord.validation import make_sheets

    out = Path(args.out) if args.out else _outputs_dir() / "validation" / args.name
    print(
        make_sheets(
            args.generations,
            out,
            raters=args.raters,
            per_source=args.per_source,
            seed=args.seed_sample,
            good_reward=args.good_reward,
        )
    )
    return 0


def cmd_validate_metric(args: argparse.Namespace) -> int:
    from spreekwoord.validation import analyse

    ratings = dict(item.split("=", 1) for item in args.ratings)
    print(analyse(Path(args.sheets), ratings))
    return 0


def cmd_seeds_summary(args: argparse.Namespace) -> int:
    from spreekwoord.validation import seeds_summary

    out = Path(args.out) if args.out else _outputs_dir() / "validation" / "seeds_summary.json"
    print(seeds_summary(args.comparisons, out))
    return 0


def cmd_reward_check(args: argparse.Namespace) -> int:
    from spreekwoord.diagnostics import reward_check

    config = _load_config(args)
    if "test" in Path(args.generations).name and not args.final:
        raise SystemExit("reward-check is for tuning, so on dev only; this looks like a test file")
    path, report = reward_check(args.generations, args.ratings, config, out=args.out)
    print(path)
    spearman = report["spearman_total"]
    print(f"Spearman total vs totaal: {spearman:.3f} (n={report['n']}), pairwise agreement {report['pairwise_agreement_total']:.3f}")
    if args.min_spearman is not None and not (spearman is not None and spearman >= args.min_spearman):
        print(f"BELOW the gate of {args.min_spearman}: do not train with this reward.", file=sys.stderr)
        return 1
    return 0


def cmd_judge_fit(args: argparse.Namespace) -> int:
    from spreekwoord.judge import run_judge_fit

    if args.split == "test" and not args.final:
        raise SystemExit("judging the test pool is for the final report only; pass --final")
    print(run_judge_fit(_load_config(args), split=args.split, generations=args.generations))
    return 0


def cmd_judge_place(args: argparse.Namespace) -> int:
    from spreekwoord.judge import run_judge_place

    if args.split == "test" and not args.final:
        raise SystemExit("judging the test places is for the final report only; pass --final")
    print(run_judge_place(_load_config(args), split=args.split, generations=args.generations))
    return 0


def cmd_table_baseline(args: argparse.Namespace) -> int:
    config = _load_config(args)
    if (config.get("reward") or {}).get("mode") == "choice":
        from spreekwoord.choice import choice_baseline

        print(choice_baseline(config, args.split, policy=args.policy, final=args.final))
        return 0
    if args.policy != "best":
        raise SystemExit("--policy first is for reward mode choice")
    from spreekwoord.insertion import table_baseline

    print(table_baseline(config, args.split, final=args.final))
    return 0


def cmd_moral_sheet(args: argparse.Namespace) -> int:
    from spreekwoord.moral import moral_sheet

    print(moral_sheet(_load_config(args), args.split, n=args.n, out=args.out))
    return 0


def cmd_moral_check(args: argparse.Namespace) -> int:
    from spreekwoord.moral import moral_check_sheet

    path, report = moral_check_sheet(Path(args.sheet), out=args.out)
    print(path)
    print(f"{report['n']} rijen beantwoord; jij zag een moraal in {report['share_moral_by_you']:.0%}")
    for rule, r in list(report["rules"].items())[: args.top]:
        fmt = lambda v: "-" if v is None else f"{v:.0%}"
        print(f"  {fmt(r['accuracy']):>4} juist | precisie {fmt(r['precision']):>4} | recall {fmt(r['recall']):>4}"
              f" | voorspelt moraal {fmt(r['share_predicted']):>4} | {rule}")
    return 0


def cmd_sft(args: argparse.Namespace) -> int:
    from spreekwoord.sft import run_sft

    config = _load_config(args)
    _check_real_run(args, config)
    limit = (config.get("smoke") or {}).get("train_limit") if args.smoke else args.limit
    print(run_sft(config, train_limit=limit))
    return 0


def cmd_goal_check(args: argparse.Namespace) -> int:
    from spreekwoord.diagnostics import goal_check

    if args.split == "test" and not args.final:
        raise SystemExit("the test targets are for the final report only; pass --final")
    path, report = goal_check(_load_config(args), args.split, out=args.out)
    judge = report["judge"]
    print(path)
    print(f"{report['texts']} {args.split}-teksten, {report['distinct_goals']} verschillende doelen"
          f" ({report['goals_not_in_lexicon']} niet in het lexicon van deze run)")
    print(f"doel in de pool van {report['pool_size']}:              {report['goal_in_pool']:.0%}")
    print(f"doel in de top {report['top_k']} zonder rechter:           {report['goal_in_first_stage_top_k']:.0%}")
    print(f"doel in de {report['top_k']} kandidaten (met rechter):     {report['goal_in_candidates']:.0%}")
    if judge["mean_goal_fit"] is not None:
        print(f"rechter: gemiddelde fit van het doel {judge['mean_goal_fit']:.2f};"
              f" doel boven de andere pool-spreekwoorden {judge['goal_beats_other_pool_proverbs']:.0%}"
              f" (50% = toeval); doel als beste beoordeeld {judge['goal_ranked_first_by_judge']:.0%}")
    if judge["pairs_missing_from_table"]:
        print(f"LET OP: {judge['pairs_missing_from_table']} pool-paren staan niet in de fit-tabel; draai judge-fit --split {args.split}")
    if args.min_candidates is not None and report["goal_in_candidates"] < args.min_candidates:
        print(f"BELOW the gate: target in candidates {report['goal_in_candidates']:.0%} < {args.min_candidates:.0%}", file=sys.stderr)
        return 1
    return 0


def cmd_audit_lexicon(args: argparse.Namespace) -> int:
    from spreekwoord.diagnostics import audit_lexicon

    print(audit_lexicon(_load_config(args), scores=args.scores, out=args.out))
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

    print(compare(Path(args.baseline), Path(args.model), _load_config(args), out=args.out))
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
    compare.add_argument("--out", default=None, help="output file (default: <model>.comparison.json)")

    for sub_parser in (train, generate):
        sub_parser.add_argument(
            "--seed", type=int, default=None, help="training seed; another seed is its own run, <run_name>-seed<N>"
        )

    sheet = add("rating-sheet", cmd_rating_sheet, "Make blind rating sheets for the metric validation.")
    sheet.add_argument("--generations", nargs="+", required=True, help="evaluated generations files, one per model")
    sheet.add_argument("--raters", nargs="+", default=["persoonA", "persoonB"])
    sheet.add_argument("--per-source", type=int, default=30, help="items per generations file")
    sheet.add_argument("--name", default="test", help="folder under <outputs_dir>/validation/")
    sheet.add_argument("--out", default=None, help="another folder for the sheets")
    sheet.add_argument("--seed-sample", type=int, default=13, help="seed for picking and ordering items")
    sheet.add_argument("--good-reward", type=float, default=0.5, help="reward counted as 'good', fixed before rating")

    validate = add("validate-metric", cmd_validate_metric, "Compare the reward with the filled rating sheets.")
    validate.add_argument("--sheets", required=True, help="the folder made by rating-sheet")
    validate.add_argument("--ratings", nargs="+", required=True, help="rater=path to a filled sheet, for each rater")

    check = add(
        "reward-check", cmd_reward_check, "Score dev generations with the current reward and compare with ratings."
    )
    check.add_argument("--generations", required=True, help="generations .jsonl (dev)")
    check.add_argument("--ratings", required=True, help="CSV with text_id and score columns")
    check.add_argument("--min-spearman", type=float, default=None, help="exit 1 below this Spearman (total)")
    check.add_argument("--out", default=None)
    check.add_argument("--final", action="store_true", help=argparse.SUPPRESS)

    judge = add("judge-fit", cmd_judge_fit, "Judge proverb fit with the fit_judge model and add it to the fit table.")
    judge_input = judge.add_mutually_exclusive_group(required=True)
    judge_input.add_argument("--split", choices=["train", "dev", "test"], help="the retrieval pool of every text")
    judge_input.add_argument("--generations", help="the proverbs found in a generations file")
    judge.add_argument("--final", action="store_true", help="allow the test split (final report only)")

    place = add("judge-place", cmd_judge_place, "Judge every place of every candidate proverb (reward mode insert).")
    place_input = place.add_mutually_exclusive_group(required=True)
    place_input.add_argument("--split", choices=["train", "dev", "test"], help="the candidates of every text")
    place_input.add_argument("--generations", help="the candidates and proverbs of a generations file")
    place.add_argument("--final", action="store_true", help="allow the test split (final report only)")

    baseline = add("table-baseline", cmd_table_baseline, "Insert the best (proverb, place) from the tables; no model.")
    baseline.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    baseline.add_argument("--final", action="store_true", help="allow the test split (final report only)")
    baseline.add_argument("--policy", choices=["best", "first", "random", "random-end", "best-end"], default="best",
                          help="reward mode choice: best from the tables, candidate 1, random, random achteraan, best-fit achteraan")

    msheet = add("moral-sheet", cmd_moral_sheet, "Blind sheet to calibrate the moral rule (reward mode choice), dev only.")
    msheet.add_argument("--split", choices=["train", "dev"], default="dev")
    msheet.add_argument("--n", type=int, default=30, help="number of texts")
    msheet.add_argument("--out", default=None, help="another folder for the sheet")

    mcheck = add("moral-check", cmd_moral_check, "Compare the moral rules with your answers in moraal.csv.")
    mcheck.add_argument("--sheet", required=True, help="the folder made by moral-sheet")
    mcheck.add_argument("--out", default=None)
    mcheck.add_argument("--top", type=int, default=12, help="rules to print, best first")

    sft = add("sft", cmd_sft, "SFT warm-up with LoRA on the best choices from the tables (reward mode choice).")
    sft.add_argument("--smoke", action="store_true", help="apply the config's smoke overrides")
    sft.add_argument("--limit", type=int, default=None, help="use only the first N train rows")
    sft.add_argument("--seed", type=int, default=None, help="training seed; another seed is its own run, <run_name>-seed<N>")

    goal = add("goal-check", cmd_goal_check, "How often retrieval and the judge find each text's target proverb.")
    goal.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    goal.add_argument("--out", default=None)
    goal.add_argument("--min-candidates", type=float, default=None, help="exit 1 below this share of targets in the candidates")
    goal.add_argument("--final", action="store_true", help="allow the test split (final report only)")

    audit = add("audit-lexicon", cmd_audit_lexicon, "List lexicon entries to review; changes nothing.")
    audit.add_argument("--scores", nargs="*", default=[], help=".scores.jsonl files, to count how often each is used")
    audit.add_argument("--out", default=None)

    seeds = add("seeds-summary", cmd_seeds_summary, "Summarise model-minus-baseline differences over training seeds.")
    seeds.add_argument("--comparisons", nargs="+", required=True, help="one .comparison.json per training seed")
    seeds.add_argument("--out", default=None)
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
