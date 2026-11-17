from Alice import Alice
from Bob import Bob
import random
import secrets
import numpy as np
from circuit import parse_circuit
from itertools import product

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

    for i, (x_0, x_1, x_2) in enumerate(product((0, 1), repeat=3)):
        for j, (y_0, y_1, y_2) in enumerate(product((0, 1), repeat=3)):
            alice = Alice(24, 1, x_0, x_1, x_2)
            bob = Bob("circuits/bloodtype.circuit", y_0, y_1, y_2)
            bob.receive_public_information(*alice.send_public_information())
            result = alice.get_eval_result(bob.eval_circuit())
            assert result == truth_table[i][j]
    print("Hurrai")




