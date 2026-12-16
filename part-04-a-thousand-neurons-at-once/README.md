# Part IV — A Thousand Neurons at Once

[Read the note](https://www.sritanuchakraborty.xyz/notes/a-thousand-neurons-at-once).

This folder holds the Part IV reference code and tests:

- `reference.py` — the `readings` and `layer` reference exactly as printed in the note, including its asserts and printed examples.
- `expected_output.txt` — the captured stdout from `reference.py`.
- `test_part04.py` — the reference output, canonical values, shape and malformed-shape rejection, the rectangular `W3` table, and the top-right-edit row/column checks.

## Run the tests

From the repository root:

```bash
python -m pytest part-04-a-thousand-neurons-at-once
```

The full suite is `python -m pytest`. The optional PyTorch `nn.Linear` layout check is skipped unless [`requirements-torch.txt`](../requirements-torch.txt) is installed.
