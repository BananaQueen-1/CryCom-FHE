from itertools import product

import numpy as np

from Alice import Alice
from Bob import Bob
from scheme import LeveledGSW, BootstrappedGSW, ExperimentalBootstrappedGSW
from setup import BootstrappedInsecureSetup

if __name__ == '__main__':
    setup = BootstrappedInsecureSetup()
    scheme = ExperimentalBootstrappedGSW(LeveledGSW(setup))

    sk, pk = scheme.keygen()
    c = scheme.encrypt(pk, 1)
    eval_res = scheme.eval("circuits/power100_right.circuit", pk, [c], sk)
    res = scheme.decrypt(sk, eval_res)
    print("Result was", res)
    assert res == 1



