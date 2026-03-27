from __future__ import annotations

import argparse
import json
import sys


def cmd_single(args: argparse.Namespace) -> None:
    from cli.single_run import run_single

    raw_input = args.input or sys.stdin.read().strip()
    if not raw_input:
        sys.exit("Error: no input provided. Pass text as argument or via stdin.")

    output = run_single(
        raw_input=raw_input,
        agent_json=args.agent,
        verbose=args.verbose,
    )
    print(output)


def cmd_analyze(args: argparse.Namespace) -> None:
    from cli.analyze import run_analyze

    output = run_analyze(image_paths=args.images)
    print(output)


def cmd_batch(args: argparse.Namespace) -> None:
    from cli.batch_run import run_batch

    results = run_batch(
        input_file=args.file,
        output_file=args.output,
        agent_json=args.agent,
        verbose=args.verbose,
    )

    if not args.output:
        print(json.dumps(results, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Modular AI Agent  —  Interpreter → Validator → Planner → Executor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--agent",
        default="agent.json",
        metavar="PATH",
        help="Path to agent config JSON (default: agent.json)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print intermediate stage outputs",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ── single_run ──────────────────────────────────────────────────────────
    p_single = sub.add_parser("single_run", help="Run the agent on a single input")
    p_single.add_argument(
        "input",
        nargs="?",
        help="Query text. Reads from stdin when omitted.",
    )
    p_single.set_defaults(func=cmd_single)

    # ── batch_run ───────────────────────────────────────────────────────────
    p_batch = sub.add_parser("batch_run", help="Process multiple inputs from a file")
    p_batch.add_argument("file", help="Input file — one query per line (# lines are comments)")
    p_batch.add_argument(
        "--output", "-o",
        metavar="PATH",
        help="Write JSON results to this file (prints to stdout otherwise)",
    )
    p_batch.set_defaults(func=cmd_batch)

    # ── analyze ─────────────────────────────────────────────────────────────
    p_analyze = sub.add_parser(
        "analyze",
        help="Analyze a jewelry item from 3 images (GPT-4o vision)",
    )
    p_analyze.add_argument(
        "images",
        nargs=3,
        metavar="IMAGE",
        help="Exactly 3 image file paths (different angles of the same item)",
    )
    p_analyze.set_defaults(func=cmd_analyze)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
