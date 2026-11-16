import random
import secrets
import numpy as np
from HomomorphicOperations import homomorphic_operations
from circuit import parse_circuit

class Bob:
    def __init__(self, circuit_path, y_0, y_1, y_2):
        self.pk = None
        self.n = None
        self.N = None
        self.ell = None
        self.q = None
        self.m = None
        self.x_0 = None
        self.x_1 = None
        self.x_2 = None
        self.y_0 = 1-y_0
        self.y_1 = 1-y_1
        self.y_2 = 1-y_2
        self.circuit_path = circuit_path

    def Enc(self, msg, he):
        # Random matrix R (Nxm)
        R = np.array([
            [secrets.randbelow(2) for _ in range(self.m)]
            for _ in range(self.N)
        ], dtype=object)
        bitdecomp = he.BitDecomp(R@self.pk)
        I_N = np.identity(self.N, dtype=object)
        m_timesI = msg * I_N
        c = he.Flatten(m_timesI + bitdecomp)
        return c

    def receive_public_information(self, pk, n, N, ell, q, m, x_0, x_1, x_2):
        self.pk = pk
        self.x_0 = x_0
        self.x_1 = x_1
        self.x_2 = x_2
        self.n = n
        self.N = N
        self.ell = ell
        self.q = q
        self.m = m

    def eval_circuit(self):
        he = homomorphic_operations(self.n, self.N, self.ell, self.q)
        gates = parse_circuit(self.circuit_path, [self.x_0, self.x_1, self.x_2, self.Enc(self.y_0, he), self.Enc(self.y_1, he), self.Enc(self.y_2, he)], he)
        state = {}

        for gate in gates:
            state = gate.apply(state)
        return state[17]
