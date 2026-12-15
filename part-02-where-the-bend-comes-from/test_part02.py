import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest


REFERENCE = Path(__file__).with_name("reference.py")
EXPECTED_OUTPUT = Path(__file__).with_name("expected_output.txt")


@pytest.fixture(scope="module")
def printed_output():
    output = io.StringIO()
    with redirect_stdout(output):
        runpy.run_path(str(REFERENCE), run_name="part02_reference")
    return output.getvalue().strip().splitlines()


def test_square_at_two_and_a_half():
    assert 2.5**2 == pytest.approx(6.25)


def test_four_ramp_model_has_thirteen_parameters():
    # The reference code's four-ramp run starts with c, v (4), w (4) and b (4).
    c = 0.0
    v = np.ones(4)
    w = np.array([1.0, -1.0, 1.0, -1.0])
    b = np.array([-0.25, -0.25, -1.75, -1.75])
    assert 1 + v.size + w.size + b.size == 13


def test_2x_minus_ramp_x_minus_2():
    ramp = lambda value: max(0.0, value)
    f = lambda value: 2.0 * value - ramp(value - 2.0)
    assert [f(x) for x in range(5)] == [0.0, 2.0, 4.0, 5.0, 6.0]
    assert f(2.5) == pytest.approx(4.5)


def test_reference_output_matches_expected_file(printed_output):
    assert printed_output == EXPECTED_OUTPUT.read_text().strip().splitlines()


def test_final_losses_match_the_note_precision(printed_output):
    finals = {}
    for line in printed_output:
        parts = line.split()
        if len(parts) == 4 and parts[1] == "600" and parts[0] in {"relu", "tanh"}:
            finals[parts[0]] = parts[2]

    # The Part II table at step 600 reports 1.366 × 10⁻⁸ and 0.00002931.
    assert finals == {"relu": "1.366e-08", "tanh": "2.931e-05"}
