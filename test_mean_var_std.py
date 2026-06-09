"""Unit tests for the mean_var_std module and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from mean_var_std import benchmark, calculate, calculate_extended, export_results


class TestMeanVarStd(unittest.TestCase):
    """Test cases for the calculator module."""

    def setUp(self) -> None:
        self.numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.expected = {
            "mean": [[4.0, 5.0, 6.0], [2.0, 5.0, 8.0], 5.0],
            "variance": [[6.0, 6.0, 6.0], [0.6666666666666666] * 3, 6.666666666666667],
            "standard deviation": [
                [np.sqrt(6.0)] * 3,
                [np.sqrt(2.0 / 3.0)] * 3,
                np.sqrt(20.0 / 3.0),
            ],
            "max": [[7.0, 8.0, 9.0], [3.0, 6.0, 9.0], 9.0],
            "min": [[1.0, 2.0, 3.0], [1.0, 4.0, 7.0], 1.0],
            "sum": [[12.0, 15.0, 18.0], [6.0, 15.0, 24.0], 45.0],
        }

    def test_calculate_returns_expected_values(self) -> None:
        """The classic 3x3 calculation should return the known result set."""

        result = calculate(self.numbers)

        for key, expected_value in self.expected.items():
            self.assertIn(key, result)
            actual_value = result[key]
            self.assertEqual(len(actual_value), 3)
            np.testing.assert_allclose(actual_value[0], expected_value[0])
            np.testing.assert_allclose(actual_value[1], expected_value[1])
            self.assertAlmostEqual(actual_value[2], expected_value[2])

    def test_calculate_accepts_negative_and_float_values(self) -> None:
        """Numeric values should work across the valid range."""

        values = [-1.5, 0.0, 2.5, 4.0, -3.2, 6.7, 8.1, 9.9, -10.4]
        result = calculate(values)
        self.assertIn("mean", result)
        self.assertEqual(len(result["mean"]), 3)

    def test_calculate_rejects_non_list_input(self) -> None:
        """Only lists are accepted by the public API."""

        with self.assertRaises(TypeError):
            calculate((1, 2, 3, 4, 5, 6, 7, 8, 9))

    def test_calculate_rejects_wrong_length(self) -> None:
        """Inputs that do not contain nine values should fail."""

        with self.assertRaisesRegex(ValueError, "List must contain nine numbers."):
            calculate([1, 2, 3])

    def test_calculate_rejects_non_numeric_values(self) -> None:
        """Inputs containing strings must raise a TypeError."""

        with self.assertRaises(TypeError):
            calculate([1, 2, 3, 4, 5, 6, 7, 8, "nine"])

    def test_calculate_rejects_boolean_values(self) -> None:
        """Booleans should not be treated as valid numeric inputs."""

        with self.assertRaises(TypeError):
            calculate([1, 2, 3, 4, 5, 6, 7, 8, True])

    def test_calculate_extended_supports_2x2_matrices(self) -> None:
        """The extended API should work with square matrices beyond 3x3."""

        result = calculate_extended([1, 2, 3, 4], matrix_size=2)
        self.assertEqual(result["mean"][0], [2.0, 3.0])
        self.assertEqual(result["mean"][1], [1.5, 3.5])
        self.assertAlmostEqual(result["mean"][2], 2.5)

    def test_calculate_extended_infers_square_size(self) -> None:
        """The extended API should infer the matrix size when possible."""

        result = calculate_extended([1, 2, 3, 4])
        self.assertEqual(result["sum"][2], 10.0)

    def test_calculate_extended_rejects_non_square_length(self) -> None:
        """Non-square inputs should fail in the optional extended mode."""

        with self.assertRaisesRegex(ValueError, "perfect square"):
            calculate_extended([1, 2, 3, 4, 5])

    def test_export_results_writes_json_file(self) -> None:
        """The export helper should write a valid JSON payload."""

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "results.json"
            payload = {"results": calculate(self.numbers)}
            returned_path = export_results(payload, output_path)

            self.assertEqual(returned_path, output_path)
            self.assertTrue(output_path.exists())

            with output_path.open("r", encoding="utf-8") as file_handle:
                loaded = json.load(file_handle)

            self.assertEqual(loaded["results"]["sum"][2], 45.0)

    def test_benchmark_returns_timing_information(self) -> None:
        """Benchmarking should return timing metadata."""

        result = benchmark(self.numbers, iterations=5)
        self.assertEqual(result["iterations"], 5)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.0)
        self.assertGreaterEqual(result["average_seconds"], 0.0)


class TestCli(unittest.TestCase):
    """Test cases for the command-line interface."""

    def test_main_returns_zero_for_valid_input(self) -> None:
        """The CLI should succeed with a valid 3x3 input."""

        exit_code = main.main(["1", "2", "3", "4", "5", "6", "7", "8", "9"])
        self.assertEqual(exit_code, 0)

    def test_main_supports_json_export(self) -> None:
        """The CLI should be able to write a JSON export file."""

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "export.json"
            exit_code = main.main([
                "1", "2", "3", "4", "5", "6", "7", "8", "9",
                "--json-output", str(output_path),
            ])
            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())

    def test_main_reports_missing_values(self) -> None:
        """The CLI should reject empty input."""

        self.assertEqual(main.main([]), 1)

    def test_main_supports_benchmark_mode(self) -> None:
        """The CLI should run benchmark mode without failing."""

        exit_code = main.main([
            "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "--benchmark",
            "--iterations", "3",
        ])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
