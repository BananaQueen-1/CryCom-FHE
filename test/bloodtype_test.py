from itertools import product

import pytest

from circuit.circuit import CIRCUIT_DIR
from parties.Alice import Alice
from parties.Bob import Bob
from scheme.scheme import LeveledGSW, BootstrappedGSW
from scheme.setup import LeveledInsecureSetup, BootstrappedInsecureSetup

BLOOD_TYPES = list(product((0, 1), repeat=3))
TRUTH_TABLE = [
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0],
    [1, 0, 1, 0, 1, 0, 1, 0],
    [1, 1, 1, 1, 1, 1, 1, 1],
]
ALL_PAIRS = list(product(range(8), repeat=2))


def evaluate(scheme, x, y):
    alice = Alice(scheme, list(x))
    bob = Bob(scheme, CIRCUIT_DIR / "bloodtype.circuit", list(y))
    bob.receive_public_key_and_inputs(*alice.send_public_key_and_inputs())
    return alice.decrypt_result(bob.eval_circuit())


@pytest.mark.parametrize("i, j", ALL_PAIRS)
def test_bloodtype_leveled(i, j):
    assert evaluate(LeveledGSW(LeveledInsecureSetup()), BLOOD_TYPES[i], BLOOD_TYPES[j]) == TRUTH_TABLE[i][j]

@pytest.mark.parametrize("i, j", ALL_PAIRS)
def test_bloodtype_bootstrapped(i, j):
    assert evaluate(BootstrappedGSW(LeveledGSW(BootstrappedInsecureSetup())), BLOOD_TYPES[i], BLOOD_TYPES[j]) == TRUTH_TABLE[i][j]