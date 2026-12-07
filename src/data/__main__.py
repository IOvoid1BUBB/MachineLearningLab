"""CLI for the data-engineering module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.analysis import run_eda
from src.data.cleaner import prepare_clean_dataset
from src.data.loader import EXPECTED_RAW_SHA256, verify_raw_checksum


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data",
        description="Prepare cleaned Car Prices Poland data and EDA artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify-raw", help="Verify the raw CSV SHA-256 digest.")
    verify.add_argument("--raw", type=Path, default=None, help="Optional raw CSV path.")

    prepare = subparsers.add_parser(
        "prepare",
        help="Clean the raw dataset and export data/processed/cars_clean.csv.",
    )
    prepare.add_argument("--raw", type=Path, default=None, help="Optional raw CSV path.")
    prepare.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional cleaned CSV output path.",
    )
    prepare.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip raw SHA-256 verification (not recommended).",
    )

    eda = subparsers.add_parser("eda", help="Generate reports/eda figures and summary.")
    eda.add_argument("--clean", type=Path, default=None, help="Optional cleaned CSV path.")
    eda.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Optional EDA output directory.",
    )

    all_cmd = subparsers.add_parser(
        "all",
        help="Verify raw data, export cleaned CSV and generate EDA artifacts.",
    )
    all_cmd.add_argument("--raw", type=Path, default=None)
    all_cmd.add_argument("--output", type=Path, default=None)
    all_cmd.add_argument("--report-dir", type=Path, default=None)
    all_cmd.add_argument("--skip-checksum", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-raw":
        digest = verify_raw_checksum(args.raw)
        print(json.dumps({"sha256": digest, "expected": EXPECTED_RAW_SHA256}, indent=2))
        return 0

    if args.command == "prepare":
        _, report, path = prepare_clean_dataset(
            raw_path=args.raw,
            output_path=args.output,
            verify_checksum=not args.skip_checksum,
        )
        payload = report.to_dict()
        payload["output_path"] = str(path)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "eda":
        payload = run_eda(clean_path=args.clean, report_dir=args.report_dir)
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command == "all":
        _, report, path = prepare_clean_dataset(
            raw_path=args.raw,
            output_path=args.output,
            verify_checksum=not args.skip_checksum,
        )
        eda_payload = run_eda(clean_path=path, report_dir=args.report_dir)
        print(
            json.dumps(
                {"cleaning": report.to_dict(), "eda": eda_payload},
                indent=2,
                default=str,
            )
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
