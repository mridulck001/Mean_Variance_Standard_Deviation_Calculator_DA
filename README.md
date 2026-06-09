# Mean-Variance-Standard Deviation Calculator

A production-oriented NumPy project that calculates the mean, variance, standard deviation, maximum, minimum, and sum of a matrix across columns, rows, and the flattened data set.

## Project Architecture

- `mean_var_std.py` contains the core calculator logic, validation, extended NxN support, JSON export, and benchmarking helpers.
- `main.py` provides the command-line interface.
- `test_mean_var_std.py` contains the unittest suite.
- `requirements.txt` lists runtime dependencies.

## Folder Structure

```text
Mean Standard Deviation Calculator/
├── mean_var_std.py
├── main.py
├── test_mean_var_std.py
├── README.md
└── requirements.txt
```

## Features

- Strict validation for the classic 3x3 calculator.
- Optional support for NxN square matrices.
- NumPy-powered statistical operations.
- CLI with JSON export and benchmarking.
- Logging integration for traceability.
- Comprehensive unittest coverage.

## Installation

1. Create and activate a virtual environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run the CLI with nine values for the classic 3x3 mode:

```bash
python main.py 1 2 3 4 5 6 7 8 9
```

You can also pass comma-separated values:

```bash
python main.py "1,2,3,4,5,6,7,8,9"
```

Optional NxN support is available through `--size`:

```bash
python main.py 1 2 3 4 --size 2
```

Export results to JSON:

```bash
python main.py 1 2 3 4 5 6 7 8 9 --json-output results.json
```

Run a benchmark:

```bash
python main.py 1 2 3 4 5 6 7 8 9 --benchmark --iterations 1000
```

## Expected Output

Example output for the input `1 2 3 4 5 6 7 8 9`:

```json
{
  "results": {
    "mean": [[4.0, 5.0, 6.0], [2.0, 5.0, 8.0], 5.0],
    "variance": [[6.0, 6.0, 6.0], [0.6666666666666666, 0.6666666666666666, 0.6666666666666666], 6.666666666666667],
    "standard deviation": [[2.449489742783178, 2.449489742783178, 2.449489742783178], [0.816496580927726, 0.816496580927726, 0.816496580927726], 2.581988897471611],
    "max": [[7.0, 8.0, 9.0], [3.0, 6.0, 9.0], 9.0],
    "min": [[1.0, 2.0, 3.0], [1.0, 4.0, 7.0], 1.0],
    "sum": [[12.0, 15.0, 18.0], [6.0, 15.0, 24.0], 45.0]
  }
}
```

## Running Tests

Use the standard library unittest runner:

```bash
python -m unittest discover
```

Or run the focused suite:

```bash
python -m unittest test_mean_var_std.py
```

## Validation Rules

- The default calculator accepts only lists with exactly nine numeric values.
- Non-list inputs raise `TypeError`.
- Non-numeric values raise `TypeError`.
- Incorrect lengths raise `ValueError("List must contain nine numbers.")`.

## Logging

Set the log level with `--log-level`:

```bash
python main.py 1 2 3 4 5 6 7 8 9 --log-level INFO
```

## Notes

The project keeps the public `calculate(numbers: list) -> dict` interface for the classic challenge while exposing extended helpers for optional square-matrix workflows.
