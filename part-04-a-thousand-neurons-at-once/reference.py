def readings(cards, weights):
    """Return one row of raw readings per card, rejecting mismatched shapes."""
    if not cards or not weights or not weights[0]:
        raise ValueError("Use non-empty tables with at least one reader.")

    # Each coordinate needs a matching row in the weight table.
    inputs = len(weights)
    readers = len(weights[0])
    if any(len(card) != inputs for card in cards):
        raise ValueError("Each card needs one number per weight row.")
    if any(len(row) != readers for row in weights):
        raise ValueError("Each weight row needs the same number of readers.")

    answers = []
    for card in cards:
        # Start a separate row for this student.
        row = []
        for j in range(readers):
            # Every cell needs a fresh total. Only the input index moves here.
            total = 0
            for k in range(inputs):
                total += card[k] * weights[k][j]
            row.append(total)
        answers.append(row)
    return answers


def layer(cards, weights, bias):
    """Return raw, shifted and ramped tables using one shared bias per reader."""
    raw = readings(cards, weights)
    if len(bias) != len(raw[0]):
        raise ValueError("Supply one shift per reader.")

    # Index the same shift list from every row. Keep the stages separate.
    shifted = [[v + bias[j] for j, v in enumerate(row)] for row in raw]
    ramped = [[max(0, v) for v in row] for row in shifted]
    return raw, shifted, ramped


cards = [[2, 1], [-1, 2], [0, 3]]
weights = [[1, 1], [1, -1]]
bias = [0, 1]

raw, shifted, output = layer(cards, weights, bias)
assert raw[1][1] == -3
assert raw == [[3, 1], [1, -3], [3, -3]]
assert shifted == [[3, 2], [1, -2], [3, -2]]
assert output == [[3, 2], [1, 0], [3, 0]]
print(raw)
print(shifted)
print(output)
