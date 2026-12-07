# GSW Fully Homomorphic Encryption with Bootstrapping

A Python and NumPy implementation of the GSW homomorphic encryption scheme, in a leveled version and a
bootstrapped version, used between two parties. Alice generates the keys and encrypts her inputs. Bob encrypts his
inputs under Alice's public key and evaluates a circuit on the ciphertexts. Alice then decrypts the result.

The parameters are toy parameters chosen so that the code runs in seconds. **They are not secure.**

## Getting started

The project uses [uv](https://docs.astral.sh/uv/) and requires Python ≥ 3.12.

```
uv sync                      # create the virtual environment and install the dependencies
uv run python main.py -h     # show all options
```

Run every command from the project root. The packages (`circuit`, `scheme`, `parties`) are imported relative
to it.

## Usage

```
uv run python main.py CIRCUIT [--alice BIT ...] [--bob BIT ...] [--scheme {leveled,bootstrapped,both}] [--experimental] [--plot [FILE]] [--decryption-plot]
```

| Argument | Meaning |
|---|---|
| `CIRCUIT` | A circuit file, given either as a path or as a file name in `test/circuits/`. |
| `--alice` | Alice's input bits. They are the first inputs of the circuit. |
| `--bob` | Bob's input bits. They come after Alice's inputs. |
| `--scheme` | `leveled` (the default), `bootstrapped` (a refresh after every `Add` and `Mul` gate), or `both` (runs both on the same parameters). |
| `--experimental` | Measures the noise of every ciphertext of the chosen scheme(s). The evaluator is given the secret key for this. Also measures the time of the encrypted evaluation (including bootstrapping), leaving out the time spent measuring the noise. |
| `--plot` | Only with `--experimental`. Plots the noise per gate of the schemes that were run, in one plot when both are run. Without `FILE` the plot opens in a window; with `FILE` it is saved there. A bare file name is saved in `plots/`, which git ignores. If matplotlib cannot open a window, the plot is saved as `plots/noise_<circuit>_<scheme>.png`, e.g. `plots/noise_power10_left_both.png`. |
| `--decryption-plot` | Only with `--plot` and `--scheme bootstrapped` or `both`. Adds a second plot below with the average noise on each wire inside the decryption circuit, over all bootstraps. |

The circuit is also evaluated on the plaintext bits, and each encrypted result is printed next to that evaluation.

Examples:

```
# Blood type compatibility, leveled GSW
uv run python main.py bloodtype.circuit --alice 1 0 1 --bob 0 1 0

# x^10 with bootstrapping
uv run python main.py power10_left.circuit --alice 1 --scheme bootstrapped

# Noise of leveled against bootstrapped evaluation of x^10, saved as a plot
uv run python main.py power10_right.circuit --bob 1 --scheme both --experimental --plot noise.png
```

## Reproducing the Report Experiments

The experiments in the report were made with the commands below. Each run prints the result next to the plaintext
evaluation and the evaluation time, and plots the noise per gate (see `--plot` under [Usage](#usage)).

Noise growth under leveled GSW for the product of 8 bits, with three different association orders:

```
uv run python main.py right_associative_multiplication.circuit --alice 1 1 1 1 --bob 1 1 1 1 --scheme leveled --experimental --plot
uv run python main.py left_associative_multiplication.circuit --alice 1 1 1 1 --bob 1 1 1 1 --scheme leveled --experimental --plot
uv run python main.py balanced_multiplication.circuit --alice 1 1 1 1 --bob 1 1 1 1 --scheme leveled --experimental --plot
```

Leveled against bootstrapped GSW for x¹⁰⁰, multiplying from the right and from the left:

```
uv run python -m test.generate_power_circuit 100
uv run python main.py power100_right.circuit --alice 1 --scheme both --experimental --plot
uv run python main.py power100_left.circuit --alice 1 --scheme both --experimental --plot
```

`power100_left.circuit` and `power100_right.circuit` are already included in `test/circuits/`, so the first command
only matters if they have been deleted (it never overwrites existing files). The bootstrapped runs bootstrap after
each of the 99 gates and take several minutes each.

## Tests

```
uv run pytest
```

`test/bloodtype_test.py` evaluates the blood type circuit under leveled and under bootstrapped GSW for all 64
combinations of inputs and compares each result with the truth table. The bootstrapped tests are slow; run only the
leveled ones with `uv run pytest -k leveled`.

## Project structure

```
main.py                         command line interface: runs Alice and Bob on a circuit and optionally plots the noise
parties/
    Alice.py                    generates the keys, encrypts her inputs, decrypts the result
    Bob.py                      encrypts his inputs under Alice's public key and evaluates the circuit
scheme/
    scheme.py                   LeveledGSW and BootstrappedGSW, and the noise tracking variants
                                ExperimentalLeveledGSW and ExperimentalBootstrappedGSW
    gadget.py                   gadget matrix, BitDecomp, BitDecomp⁻¹, Powersof2 and Flatten
    key.py                      SecretKey and PublicKey (the public key also holds the evaluation key)
    setup.py                    parameter sets (see below)
circuit/
    circuit.py                  parser for the circuit files
    gate.py                     the gates; each gate can be evaluated on plaintexts and on ciphertexts
test/
    bloodtype_test.py           pytest tests
    generate_power_circuit.py   generates circuits that compute x^n
    circuits/                   circuit files
```

The bootstrapping is implemented in `BootstrappedGSW` in `scheme/scheme.py`. `_bootstrap` builds the decryption
circuit for a ciphertext with `_decryptc` and evaluates it. The parts of the decryption circuit correspond to
these methods:

| Step | Method |
|---|---|
| The values rᵢ from the ciphertext, in fixed-point bits | `_compute_r`, `_r_bit_decomp` |
| Input gates for the evaluation key and the constants | `_create_input_gates` |
| The products rᵢ·tᵢ | `_mult_bit_vectors`, `mult_bits_constant` |
| The 3-to-2 adder tree | `create_addition_circuit`, `three_two_addition` |
| The ripple-carry adder | `_ripple_carry_add` |
| Rounding mod 2 | `_round_bits` |

## Parameters

The parameter sets are in `scheme/setup.py`, with q = 2^ℓ, N = (n+1)ℓ and m = 1 + 2n(ℓ+2). Leveled and
bootstrapped GSW use the same parameters, so their noise is measured against the same decryption limit q/4:

| Setup | Used by | n | ℓ | q | N | m |
|---|---|---|---|---|---|---|
| `LeveledInsecureSetup` | `--scheme leveled` | 4 | 53 | 2⁵³ | 265 | 441 |
| `BootstrappedInsecureSetup` | `--scheme bootstrapped` and `--scheme both` (both schemes) | 4 | 53 | 2⁵³ | 265 | 441 |

The error distribution χ samples uniformly from {0, …, n−1}, and the secret key t is binary.

## Circuits

A circuit is a text file in `test/circuits/` with one gate per line. The gate on line *k* is gate number *k*. A gate
refers to its inputs by their gate numbers, and the output of the circuit is the last gate.

| Gate | Meaning |
|---|---|
| `Input` | The next input, with Alice's inputs first and then Bob's |
| `Add a b` | a ⊕ b |
| `Mul a b` | a ∧ b |
| `Not a` | ¬a |

Included circuits:

| Circuit | Inputs | Computes |
|---|---|---|
| `bloodtype.circuit` | Alice 3, Bob 3 | Blood type compatibility: ∏ᵢ (xᵢ ∨ ¬yᵢ), where Alice is the recipient and Bob the donor |
| `simple_multiplication.circuit` | 2 | x · y |
| `power{n}_left.circuit` | 1 | xⁿ as ((x·x)·x)·… |
| `power{n}_right.circuit` | 1 | xⁿ as x·(x·(x·…)) |
| `left_associative_multiplication.circuit`, `right_associative_multiplication.circuit`, `balanced_multiplication.circuit` | 8 | The product of 8 inputs, with different association orders |

New power circuits can be generated with:

```
uv run python -m test.generate_power_circuit 20                 # power20_left.circuit and power20_right.circuit
uv run python -m test.generate_power_circuit 20 --assoc right   # only power20_right.circuit
```

An existing circuit file is never overwritten.
