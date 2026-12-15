# Field Notes Labs

Reference code and tests for the interactive Field Notes series:

- [Part I — The Smallest Neural Network](https://www.sritanuchakraborty.xyz/notes/the-smallest-neural-network)
- [Part II — Where the Bend Comes From](https://www.sritanuchakraborty.xyz/notes/where-the-bend-comes-from)
- [Part III — What Should a Neuron Measure?](https://www.sritanuchakraborty.xyz/notes/what-should-a-neuron-measure)
- [Part IV — A Thousand Neurons at Once](https://www.sritanuchakraborty.xyz/notes/a-thousand-neurons-at-once)

Each part folder contains:

- `reference.py` — the code exactly as shown in that note's Python section. Part II has both loops from “Reproduce the runs”, in the order they appear in the note.
- `expected_output.txt` — what that file prints.
- `test_part0N.py` — tests for the numbers quoted in the note.

## Run the tests

The test workflow in `.github/workflows/tests.yml` runs Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

The tests use NumPy only. Part I's reference file is PyTorch, so its PyTorch test is skipped when torch is not installed. To run that test as well:

```bash
python -m pip install -r requirements-torch.txt
python -m pytest
```

The expected outputs are the printed outputs of the reference files. Some tests reproduce the same arithmetic with NumPy so the checks run in CI; one test runs the PyTorch reference itself and is skipped without torch.

See [NOTICE.md](NOTICE.md) for the terms of use.
