import importlib.util
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest


REFERENCE = Path(__file__).with_name("reference.py")
EXPECTED_OUTPUT = Path(__file__).with_name("expected_output.txt")
X = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
LR = 0.05


def mean_loss_gradient(w, targets):
    return np.mean(2.0 * (w * X - targets) * X)


def sum_loss_gradient(w, targets):
    return np.sum(2.0 * (w * X - targets) * X)


def test_gradient_at_w_equals_one():
    assert mean_loss_gradient(1.0, 2.0 * X) == pytest.approx(-4.0)


def test_sum_loss_gradient_at_w_equals_zero():
    assert sum_loss_gradient(0.0, 2.0 * X) == pytest.approx(-40.0)


def test_flipped_targets_give_positive_gradient_and_first_update():
    gradient = mean_loss_gradient(0.0, -2.0 * X)
    assert gradient == pytest.approx(8.0)
    assert 0.0 - LR * gradient == pytest.approx(-0.4)


def test_sixty_updates_match_the_note_output():
    w = 0.0
    targets = 2.0 * X
    printed = []

    for step in range(60):
        prediction = w * X
        loss = np.mean((prediction - targets) ** 2)
        if step < 3:
            printed.append(f"{w:.4f} {loss:.4f}")
        w -= LR * mean_loss_gradient(w, targets)

    final_loss = np.mean((w * X - targets) ** 2)
    printed.append(f"{w:.4f} {final_loss:.4f}")
    assert printed == EXPECTED_OUTPUT.read_text().strip().splitlines()


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch is optional; install requirements-torch.txt to run this test",
)
def test_pytorch_reference_matches_the_note_output():
    output = io.StringIO()
    with redirect_stdout(output):
        runpy.run_path(str(REFERENCE), run_name="part01_reference")
    assert output.getvalue().strip().splitlines() == EXPECTED_OUTPUT.read_text().strip().splitlines()
