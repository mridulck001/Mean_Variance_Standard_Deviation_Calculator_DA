"""Mean, variance, and standard deviation calculator utilities.

This module provides a production-ready implementation of the classic
mean-variance-standard-deviation calculator challenge, with additional support
for NxN matrices, JSON export, logging, and simple benchmarking.
"""

from __future__ import annotations

import json
import logging
import math
import time
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger(__name__)


def _validate_numeric_list(numbers: list[Any]) -> list[float]:
    """Validate the default 3x3 input and normalize values to floats."""

    # The classic calculator requires exactly nine values.
    if not isinstance(numbers, list):
        raise TypeError("Input must be a list.")

    if len(numbers) != 9:
        raise ValueError("List must contain nine numbers.")

    validated_numbers: list[float] = []
    for value in numbers:
        # Booleans are instances of int, so reject them explicitly.
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("List must contain only numeric values.")
        validated_numbers.append(float(value))

    return validated_numbers


def _validate_numeric_square_list(numbers: list[Any], matrix_size: int) -> list[float]:
    """Validate an NxN input list and normalize values to floats."""

    if not isinstance(numbers, list):
        raise TypeError("Input must be a list.")

    if not isinstance(matrix_size, int):
        raise TypeError("Matrix size must be an integer.")

    if matrix_size < 2:
        raise ValueError("Matrix size must be at least 2.")

    expected_length = matrix_size * matrix_size
    if len(numbers) != expected_length:
        raise ValueError(
            f"List must contain {expected_length} numbers for a "
            f"{matrix_size}x{matrix_size} matrix."
        )

    validated_numbers: list[float] = []
    for value in numbers:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("List must contain only numeric values.")
        validated_numbers.append(float(value))

    return validated_numbers


def _calculate_statistics(matrix: np.ndarray) -> dict[str, list[float] | float]:
    """Calculate all required statistics for a NumPy matrix."""

    # Each metric is calculated along the two axes and across the flattened data.
    calculations = {
        "mean": [
            np.mean(matrix, axis=0),
            np.mean(matrix, axis=1),
            np.mean(matrix),
        ],
        "variance": [
            np.var(matrix, axis=0),
            np.var(matrix, axis=1),
            np.var(matrix),
        ],
        "standard deviation": [
            np.std(matrix, axis=0),
            np.std(matrix, axis=1),
            np.std(matrix),
        ],
        "max": [
            np.max(matrix, axis=0),
            np.max(matrix, axis=1),
            np.max(matrix),
        ],
        "min": [
            np.min(matrix, axis=0),
            np.min(matrix, axis=1),
            np.min(matrix),
        ],
        "sum": [
            np.sum(matrix, axis=0),
            np.sum(matrix, axis=1),
            np.sum(matrix),
        ],
    }

    # Convert NumPy arrays into plain Python values for stable serialization.
    return {
        metric: [value.tolist() if isinstance(value, np.ndarray) else float(value) for value in values]
        for metric, values in calculations.items()
    }


def calculate(numbers: list[Any]) -> dict[str, list[float] | float]:
    """Calculate statistics for exactly nine numeric values.

    Parameters
    ----------
    numbers:
        A list containing exactly nine numeric values.

    Returns
    -------
    dict[str, list[float] | float]
        A dictionary containing the mean, variance, standard deviation,
        maximum, minimum, and sum for columns, rows, and the flattened matrix.
    """

    logger.debug("Calculating statistics for the default 3x3 matrix.")
    validated_numbers = _validate_numeric_list(numbers)
    matrix = np.array(validated_numbers, dtype=float).reshape(3, 3)
    return _calculate_statistics(matrix)


def calculate_matrix(numbers: list[Any], matrix_size: int) -> dict[str, list[float] | float]:
    """Calculate statistics for an NxN matrix.

    This optional helper supports square matrices while preserving the public
    classic calculator interface in :func:`calculate`.
    """

    logger.debug("Calculating statistics for a %sx%s matrix.", matrix_size, matrix_size)
    validated_numbers = _validate_numeric_square_list(numbers, matrix_size)
    matrix = np.array(validated_numbers, dtype=float).reshape(matrix_size, matrix_size)
    return _calculate_statistics(matrix)


def calculate_extended(numbers: list[Any], matrix_size: int | None = None) -> dict[str, list[float] | float]:
    """Calculate statistics using either the default 3x3 mode or an NxN matrix.

    When matrix_size is omitted, the function infers the square size from the
    length of the input list.
    """

    if matrix_size is None:
        if not isinstance(numbers, list):
            raise TypeError("Input must be a list.")

        inferred_size = math.isqrt(len(numbers))
        if inferred_size * inferred_size != len(numbers):
            raise ValueError("List must contain a perfect square number of values.")
        matrix_size = inferred_size

    return calculate_matrix(numbers, matrix_size)


def export_results(results: dict[str, list[float] | float], file_path: str | Path) -> Path:
    """Export calculated results to a JSON file."""

    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.debug("Exporting results to %s.", output_path)
    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(results, file_handle, indent=2)
        file_handle.write("\n")

    return output_path


def benchmark(
    numbers: list[Any],
    iterations: int = 10000,
    matrix_size: int | None = None,
) -> dict[str, float | int]:
    """Benchmark repeated calculator execution and return timing information."""

    if not isinstance(iterations, int):
        raise TypeError("Iterations must be an integer.")

    if iterations <= 0:
        raise ValueError("Iterations must be positive.")

    logger.debug(
        "Starting benchmark for %s iteration(s) with matrix_size=%s.",
        iterations,
        matrix_size,
    )
    start_time = time.perf_counter()
    for _ in range(iterations):
        calculate_extended(numbers, matrix_size=matrix_size)
    elapsed_seconds = time.perf_counter() - start_time

    return {
        "iterations": iterations,
        "elapsed_seconds": elapsed_seconds,
        "average_seconds": elapsed_seconds / iterations,
    }


__all__ = [
    "benchmark",
    "calculate",
    "calculate_extended",
    "calculate_matrix",
    "export_results",
]
