def measure(pair, weights):
    """Give each input its own weight, then add the two products."""
    x, y = pair
    a, b = weights
    return a * x + b * y


def square(t):
    """Return the exact square for these small test numbers."""
    return t * t


def ramp(t):
    """Keep the positive part of one number."""
    return max(0, t)


def old_box(t):
    """Reuse Part II's hand-built four ramps with their fixed weights."""
    return ramp(t) + ramp(-t) + 2 * ramp(t - 1) + 2 * ramp(-t - 1)


def trace(pair, box, halve=False):
    """Keep every intermediate so the first mismatch can be found."""
    u = measure(pair, (1, 1))
    v = measure(pair, (1, -1))
    if halve:
        u, v = u / 2, v / 2
    first, second = box(u), box(v)
    result = first - second if halve else (first - second) / 4
    return u, v, first, second, result


def check_board(values, box, halve=False):
    """Compare each answer with direct multiplication and keep the failures."""
    failures = []
    for x in values:
        for y in values:
            steps = trace((x, y), box, halve)
            if steps[-1] != x * y:
                failures.append(((x, y), steps, x * y))
    return failures


# Start with one reading whose sign is easy to lose.
assert measure((-1, 2), (1, -1)) == -3
assert trace((-1, 2), square)[1] == -3
assert trace((2, 1), square) == (3, 1, 9, 1, 2)
assert trace((2, 1), old_box) == (3, 1, 7, 1, 1.5)
assert trace((2, 1), old_box, True) == (1.5, 0.5, 2.5, 0.5, 2)
assert trace((1.5, 1.5), old_box, True)[-1] == 2.5

# The finer board includes the original 25 points.
integers = range(-2, 3)
halves = [i / 2 for i in range(-4, 5)]
for board, expected in [(integers, (0, 12, 0)), (halves, (0, 40, 16))]:
    counts = (
        len(check_board(board, square)),
        len(check_board(board, old_box)),
        len(check_board(board, old_box, True)),
    )
    assert counts == expected
    print(len(board) ** 2, counts)
