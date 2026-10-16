"""Command line entry point for local bestseller discovery experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare, evaluate, and rank bestseller discovery experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    default_config = str(PROJECT_ROOT / "configs" / "default.json")

    prepare = commands.add_parser("prepare", help="Audit the source archive, group families, split, and sample products.")
    prepare.add_argument("--config", default=default_config, help="Experiment JSON config.")

    embed = commands.add_parser("embed", help="Create resumable model embedding caches for the prepared sample.")
    embed.add_argument("--config", default=default_config, help="Experiment JSON config.")

    evaluate = commands.add_parser("evaluate", help="Select on validation, lock, then evaluate the held-out test split.")
    evaluate.add_argument("--config", default=default_config, help="Experiment JSON config.")
    evaluate.add_argument("--business", action="store_true", help="Run descriptive purchase analysis after the selection lock is written.")

    rank = commands.add_parser("rank", help="Rank a supplier CSV using the locked validation winner.")
    rank.add_argument("--config", default=default_config, help="Experiment JSON config.")
    rank.add_argument("--input", required=True, help="Supplier CSV with product_id and title; category_id/categoryName/price are optional.")
    rank.add_argument("--output", required=True, help="Destination CSV for ranked supplier products.")
    rank.add_argument("--top-k", type=int, default=None, help="Number of highest-ranked supplier products to flag (default from config, usually 500).")
    rank.add_argument("--neighbors", type=int, default=3, help="Nearest bestseller examples to attach to each product.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from bestseller_discovery.config import load_config

    config = load_config(args.config)
    if args.command == "prepare":
        from bestseller_discovery.data import prepare_dataset

        audit = prepare_dataset(config)
        summary = {
            "eligible_rows": audit["eligible_rows"],
            "positive_rows": audit["positive_rows"],
            "positive_prevalence": audit["positive_prevalence"],
            "family_count": audit["family_count"],
            "sampled_rows": audit["sampled_rows"],
            "sampled_positive_rows": audit["sampled_positive_rows"],
            "sampled_positive_prevalence": audit["sampled_positive_prevalence"],
            "audit": str(Path(config["output"]["root"]) / "prepare_audit.json"),
        }
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    if args.command == "embed":
        from bestseller_discovery.embeddings import embed_all

        embed_all(config)
        return 0
    if args.command == "evaluate":
        from bestseller_discovery.evaluation import evaluate

        evaluate(config, run_business=args.business)
        return 0
    if args.command == "rank":
        from bestseller_discovery.ranking import rank_supplier_csv

        rank_supplier_csv(config, args.input, args.output, args.top_k, args.neighbors)
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
