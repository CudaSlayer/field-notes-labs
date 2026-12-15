import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest


REFERENCE = Path(__file__).with_name("reference.py")
EXPECTED_OUTPUT = Path(__file__).with_name("expected_output.txt")
INTEGERS = list(range(-2, 3))
HALVES = [value / 2 for value in range(-4, 5)]


@pytest.fixture(scope="module")
def reference():
    output = io.StringIO()
    with redirect_stdout(output):
        namespace = runpy.run_path(str(REFERENCE), run_name="part03_reference")
    return namespace, output.getvalue().strip().splitlines()


def test_reference_output_matches_expected_file(reference):
    _, printed_output = reference
    assert printed_output == EXPECTED_OUTPUT.read_text().strip().splitlines()


def test_trace_regression(reference):
    namespace, _ = reference
    assert namespace["trace"]((-1, 2), namespace["square"])[1] == -3


def test_x_plus_5y_has_49_distinct_half_step_readings(reference):
    namespace, _ = reference
    measure = namespace["measure"]
    assert len(HALVES) ** 2 == 81
    readings = {measure((x, y), (1, 5)) for x in HALVES for y in HALVES}
    assert len(readings) == 49


def test_sign_reversal_changes_signed_differences(reference):
    namespace, _ = reference
    measure = namespace["measure"]

    def changed(board):
        return sum(
            measure((x, y), (1, -1)) != measure((y, x), (1, -1))
            for x in board
            for y in board
        )

    assert (len(INTEGERS) ** 2, changed(INTEGERS)) == (25, 20)
    assert (len(HALVES) ** 2, changed(HALVES)) == (81, 72)


def test_rows_with_input_give_the_note_result():
    rows = np.array([[1, 2, 0], [0, 1, 3]])
    inputs = np.array([2, 1])
    assert (inputs @ rows).tolist() == [2, 5, 3]
