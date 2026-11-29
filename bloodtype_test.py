from itertools import product

import numpy as np

from Alice import Alice
from Bob import Bob
from scheme import LeveledGSW, BootstrappedGSW
from setup import LeveledInsecureSetup, BootstrappedInsecureSetup

if __name__ == '__main__':
    print("Running Clean")
    #Running a test on small inputs to determine correctness.
    truth_table = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1]
    ])

    setup = LeveledInsecureSetup()
    scheme = LeveledGSW(setup)
    for i, (x_0, x_1, x_2) in enumerate(product((0, 1), repeat=3)):
        for j, (y_0, y_1, y_2) in enumerate(product((0, 1), repeat=3)):
            print("Running combination i,j:", i, j)
            alice = Alice(scheme, x_0, x_1, x_2)
            bob = Bob(scheme, "circuits/bloodtype.circuit", y_0, y_1, y_2)
            bob.receive_public_key_and_inputs(*alice.send_public_key_and_inputs())
            result = alice.decrypt_result(bob.eval_circuit())
            assert result == truth_table[i][j]
    print("Leveled GSW correctly evaluated the truth table on all inputs\n")



