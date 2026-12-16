import io
import runpy
from contextlib import redirect_stdout
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest


REFERENCE = Path(__file__).with_name("reference.py")
EXPECTED_OUTPUT = Path(__file__).with_name("expected_output.txt")

CARDS = [[2, 1], [-1, 2], [0, 3]]
W = [[1, 1], [1, -1]]
BIAS = [0, 1]
RECTANGLE = [[1, 2, 0], [0, 1, 3]]
RAW = [[3, 1], [1, -3], [3, -3]]
SHIFTED = [[3, 2], [1, -2], [3, -2]]
OUT = [[3, 2], [1, 0], [3, 0]]
THREE = [[2, 5, 3], [-1, 0, 6], [0, 3, 9]]
BOARD = [list(pair) for pair in product(range(-2, 3), repeat=2)]


@pytest.fixture(scope="module")
def reference():
    output = io.StringIO()
    with redirect_stdout(output):
        namespace = runpy.run_path(str(REFERENCE), run_name="part04_reference")
    return namespace, output.getvalue().strip().splitlines()


def turned(weights):
    return [list(column) for column in zip(*weights, strict=True)]


def mse_for_weight(dial):
    targets = [2, -2, -2]
    predictions = [[x, dial * x - y] for x, y in CARDS]
    errors = [
        (prediction[1] - target) ** 2
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    return sum(errors, Fraction(0)) / 3


def test_reference_output_matches_expected_file(reference):
    _, printed_output = reference
    assert printed_output == EXPECTED_OUTPUT.read_text().strip().splitlines()


def test_opening_tables_and_round_numbers(reference):
    namespace, _ = reference
    assert namespace["layer"](CARDS, W, BIAS) == (RAW, SHIFTED, OUT)
    assert RAW[1][1] == -3
    assert [namespace["layer"]([CARDS[1]], W, [0, b])[2][0][1] for b in range(1, 5)] == [0, 0, 0, 1]
    assert namespace["layer"]([[0, 0], [-1, -1]], W, BIAS)[2] == [[0, 1], [0, 1]]


def test_rectangular_table_and_fourth_card(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    assert readings(CARDS, RECTANGLE) == THREE
    assert readings(CARDS + [[1, 0]], RECTANGLE) == THREE + [[1, 2, 0]]
    assert readings([[1, 0], [0, 1]], RECTANGLE) == RECTANGLE


def test_malformed_shapes_are_rejected(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    layer = namespace["layer"]
    with pytest.raises(ValueError, match="Each card needs one number per weight row"):
        readings(CARDS, turned(RECTANGLE))
    with pytest.raises(ValueError, match="Use non-empty tables"):
        readings([], W)
    with pytest.raises(ValueError, match="Use non-empty tables"):
        readings(CARDS, [])
    with pytest.raises(ValueError, match="Use non-empty tables"):
        readings(CARDS, [[], []])
    with pytest.raises(ValueError, match="Each card needs one number per weight row"):
        readings([[1], [2, 3]], W)
    with pytest.raises(ValueError, match="Each weight row needs the same number of readers"):
        readings(CARDS, [[1, 2], [3]])
    with pytest.raises(ValueError, match="Supply one shift per reader"):
        layer(CARDS, W, [0])


def test_column_and_row_programs_agree_exactly_when_weights_are_symmetric(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    assert W == turned(W)
    assert readings(BOARD, W) == readings(BOARD, turned(W))
    for row, reader in product(range(2), repeat=2):
        edited = [values[:] for values in W]
        edited[row][reader] += 1
        by_column = readings(BOARD, edited)
        by_row = readings(BOARD, turned(edited))
        for pair, column_values, row_values in zip(
            BOARD, by_column, by_row, strict=True
        ):
            assert (column_values != row_values) == (
                row != reader and pair != [0, 0]
            )


def test_top_right_edit_separates_three_cards_and_the_origin(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    edited = [[1, 2], [1, -1]]
    assert readings(CARDS, edited) == [[3, 3], [1, -4], [3, -3]]
    assert readings(CARDS, turned(edited)) == [[4, 1], [3, -3], [6, -3]]
    assert readings([[0, 0]], edited) == readings([[0, 0]], turned(edited))


def test_input_edit_stays_on_one_row_and_weight_edit_moves_a_column(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    assert readings([[2, 1], [0, 2], [0, 3]], W) == [[3, 1], [2, -2], [3, -3]]
    edited = [[1, 2], [1, -1]]
    assert readings(CARDS, edited) == [[3, 3], [1, -4], [3, -3]]


def test_two_hidden_faults_have_equal_opening_outputs_and_different_origins(reference):
    namespace, _ = reference
    layer = namespace["layer"]
    weight_fault = layer(CARDS, [[1, 2], [1, -1]], BIAS)
    bias_fault = layer(CARDS, W, [0, 3])
    assert weight_fault[2] == bias_fault[2] == [[3, 4], [1, 0], [3, 0]]
    assert layer([[0, 0]], [[1, 2], [1, -1]], BIAS)[2] == [[0, 1]]
    assert layer([[0, 0]], W, [0, 3])[2] == [[0, 3]]


def test_earlier_machines_are_the_same_operation(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    layer = namespace["layer"]
    five = [[x] for x in range(-2, 3)]
    for weight, loss in [(0, 8), (Fraction(2, 5), Fraction(128, 25))]:
        guesses = readings(five, [[weight]])
        errors = [
            (guess[0] - 2 * target[0]) ** 2
            for guess, target in zip(guesses, five, strict=True)
        ]
        assert sum(errors) / 5 == loss
    points = five + [[Fraction(3, 2)], [10]]
    hidden = layer(points, [[1, -1, 1, -1]], [0, 0, -1, -1])[2]
    assert hidden[5] == [Fraction(3, 2), 0, Fraction(1, 2), 0]
    assert readings(hidden, [[1], [1], [2], [2]]) == [
        [4],
        [1],
        [0],
        [1],
        [4],
        [Fraction(5, 2)],
        [28],
    ]


def test_signed_differences_change_while_products_do_not(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    for width, step, count in [(2, 1, 20), (4, Fraction(1, 2), 72)]:
        values = [i * step for i in range(-width, width + 1)]
        grid = [list(pair) for pair in product(values, repeat=2)]
        forward = readings(grid, W)
        reversed_sign = readings(grid, [[1, -1], [1, 1]])
        assert sum(
            left[1] != right[1]
            for left, right in zip(forward, reversed_sign, strict=True)
        ) == count
        for pair, (u, v) in zip(grid, forward, strict=True):
            assert (u * u - v * v) / 4 == pair[0] * pair[1]


def test_thousandth_reader_and_counts(reference):
    namespace, _ = reference
    layer = namespace["layer"]
    weights = [[1] * 1000, [1, -1] + list(range(2, 1000))]
    bias = [0, 1] + [0] * 998
    raw, shifted, outputs = layer(CARDS, weights, bias)
    assert [row[-1] for row in outputs] == [1001, 1997, 2997]
    for pair, row in zip(CARDS, raw, strict=True):
        x, y = pair
        assert row == [x + y, x - y] + [x + n * y for n in range(2, 1000)]
    assert [row[:2] for row in shifted] == SHIFTED
    assert [row[:2] for row in outputs] == OUT
    assert 64 * 32 + 32 == 2080
    assert (100 * 32 * 64, 100 * 32 * 63, 100 * 32) == (204800, 201600, 3200)
    assert 4 * (6400 + 2080 + 3200) == 46720
    assert 2560 * 6912 == 17694720
    assert 4096 * 6912 == 28311552
    assert 4096 * 2560 * 6912 == 72477573120


def test_shared_dial_losses(reference):
    assert mse_for_weight(1) == 1
    assert mse_for_weight(Fraction(11, 10)) == Fraction(19, 20)
    assert mse_for_weight(Fraction(9, 10)) == Fraction(13, 12)
    assert mse_for_weight(Fraction(6, 5)) == Fraction(14, 15)


def test_transfer_questions(reference):
    namespace, _ = reference
    readings = namespace["readings"]
    layer = namespace["layer"]
    cards = [[1, -2, 3], [0, 4, -1]]
    weights = [[2, 0], [1, -1], [0, 2]]
    assert layer(cards, weights, [-1, 1]) == (
        [[0, 8], [4, -6]],
        [[-1, 9], [3, -5]],
        [[0, 9], [3, 0]],
    )
    assert layer(cards, [[2, 0], [1, -1], [0, 3]], [-1, 1])[2] == [
        [0, 12],
        [3, 0],
    ]
    assert readings([[2, 1, 0], [0, 1, 3]], [[4, 1], [2, 2], [1, 4]]) == [
        [10, 4],
        [5, 14],
    ]


def test_numpy_shapes_and_windows(reference):
    namespace, _ = reference
    layer = namespace["layer"]
    readings = namespace["readings"]
    generator = np.random.default_rng(4)
    for examples, coordinates, readers in product(range(1, 5), repeat=3):
        x = generator.integers(-3, 4, size=(examples, coordinates))
        weights = generator.integers(-3, 4, size=(coordinates, readers))
        bias = generator.integers(-2, 3, size=(readers,))
        raw, shifted, ramped = layer(
            x.tolist(), weights.tolist(), bias.tolist()
        )
        assert np.array_equal(raw, x @ weights)
        assert np.array_equal(shifted, x @ weights + bias)
        assert np.array_equal(ramped, np.maximum(x @ weights + bias, 0))
        for stage in range(3):
            one_at_a_time = [
                layer([card], weights.tolist(), bias.tolist())[stage][0]
                for card in x.tolist()
            ]
            assert one_at_a_time == (raw, shifted, ramped)[stage]
        assert np.array_equal(x[::-1] @ weights, (x @ weights)[::-1])
        assert np.array_equal(x[:, ::-1] @ weights[::-1], raw)
        assert np.array_equal(np.eye(coordinates, dtype=int) @ weights, weights)
    labels = np.array([[10, 11, 12], [20, 21, 22]])
    assert labels.reshape(3, 2).tolist() == [[10, 11], [12, 20], [21, 22]]
    assert labels.T.tolist() == [[10, 20], [11, 21], [12, 22]]
    windows = np.array(
        CARDS + [[1, 0], [0, 1], [-2, -1]]
    ).reshape(2, 3, 2)
    rectangle = np.array(RECTANGLE)
    assert np.array_equal(windows @ rectangle, (windows.reshape(6, 2) @ rectangle).reshape(2, 3, 3))
    assert readings(CARDS, RECTANGLE) == THREE


def test_pytorch_linear_layout(reference):
    torch = pytest.importorskip(
        "torch", reason="torch is optional; install requirements-torch.txt to run this test"
    )
    from torch import nn

    cards = torch.tensor([[2.0, 1.0], [-1.0, 2.0], [0.0, 3.0]])
    lesson_weights = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
    expected = torch.tensor([[2.0, 5.0, 3.0], [-1.0, 0.0, 6.0], [0.0, 3.0, 9.0]])
    linear = nn.Linear(2, 3, bias=False, dtype=cards.dtype)
    assert tuple(linear.weight.shape) == (3, 2)
    with torch.no_grad():
        linear.weight.copy_(lesson_weights.T)
    assert torch.equal(linear(cards), expected)
    assert torch.equal(linear(cards), cards @ lesson_weights)
    assert torch.equal(linear(cards), cards @ linear.weight.T)
    square = nn.Linear(2, 2, bias=False, dtype=cards.dtype)
    opening = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    edited = torch.tensor([[1.0, 2.0], [1.0, -1.0]])
    with torch.no_grad():
        square.weight.copy_(opening)
        assert torch.equal(square(cards), cards @ opening)
        square.weight.copy_(edited)
        assert square(cards)[1].tolist() == [3.0, -3.0]
        assert (cards @ edited)[1].tolist() == [1.0, -4.0]
        square.weight.copy_(edited.T)
        assert torch.equal(square(cards), cards @ edited)
