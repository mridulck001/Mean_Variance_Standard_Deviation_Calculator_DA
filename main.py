"""Command-line interface for the mean/variance calculator."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from mean_var_std import benchmark, calculate, calculate_extended, export_results


def _parse_number_token(token: str) -> list[float]:
    """Parse a single token that may contain comma-separated numbers."""

    values: list[float] = []
    for item in token.split(","):
        cleaned_item = item.strip()
        if cleaned_item:
            values.append(float(cleaned_item))
    return values


def parse_numbers(raw_values: Sequence[str]) -> list[float]:
    """Parse CLI arguments into a flat list of numbers."""

    numbers: list[float] = []
    for token in raw_values:
        numbers.extend(_parse_number_token(token))
    return numbers


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""

    parser = argparse.ArgumentParser(
        description="Calculate mean, variance, standard deviation, and other statistics.",
    )
    parser.add_argument(
        "numbers",
        nargs="*",
        help="Numeric values to analyze. Accepts space-separated values or a single comma-separated string.",
    )
    parser.add_argument(
        "--size",
        type=int,
        help="Optional matrix size for NxN calculations. If omitted, the tool uses the default 3x3 mode or infers the size for square inputs.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Write the computed results to a JSON file.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a benchmark after the calculation.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10000,
        help="Benchmark iteration count. Default: 10000.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        help="Logging level. Default: WARNING.",
    )
    return parser


def _select_calculation(numbers: list[float], matrix_size: int | None) -> dict[str, list[float] | float]:
    """Choose the appropriate calculation mode based on the provided arguments."""

    if matrix_size is not None:
        return calculate_extended(numbers, matrix_size=matrix_size)

    if len(numbers) == 9:
        return calculate(numbers)

    return calculate_extended(numbers)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return an exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.WARNING),
        format="%(levelname)s:%(name)s:%(message)s",
    )

    try:
        numbers = parse_numbers(args.numbers)
        if not numbers:
            print("Error: At least one numeric value is required.", file=sys.stderr)
            return 1

        results = _select_calculation(numbers, args.size)
        payload: dict[str, object] = {"results": results}

        if args.benchmark:
            payload["benchmark"] = benchmark(
                numbers,
                iterations=args.iterations,
                matrix_size=args.size,
            )

        if args.json_output is not None:
            export_results(payload, args.json_output)

        print(json.dumps(payload, indent=2))
        return 0
    except (TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
