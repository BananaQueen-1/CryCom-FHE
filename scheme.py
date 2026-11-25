import secrets
from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import numpy as np

from HomomorphicOperations import HomomorphicOperations
from circuit import parse_circuit
from gate import Gate
from key import SecretKey, PublicKey
from setup import GSWSetup


class FHEScheme(ABC):
    @abstractmethod
    def keygen(self):
        """Key generation algorithm"""

    @abstractmethod
    def encrypt(self, pk: PublicKey, msg):
        """Encryption algorithm"""

    @abstractmethod
    def decrypt(self, sk: SecretKey, c):
        """Decryption algorithm"""

    @abstractmethod
    def eval(self, circuit_path: Path, pk: PublicKey, inputs, sk: SecretKey):
        """Evaluation algorithm"""


class LeveledGSW(FHEScheme):

    def __init__(self, setup: GSWSetup):
        self.setup = setup
        self.he = HomomorphicOperations(setup.n, setup.N, setup.ell, setup.q)
        self.g = self.he.gadget_vec()
        self.G = self.he.gadget_matrix(setup.n + 1)

    @override
    def keygen(self):
        t, sk = self._secret_keygen()
        pk = self._public_keygen(t)
        return sk, pk

    @override
    def encrypt(self, pk, msg):
        m, N = self.setup.m, self.setup.N
        R = np.array([
            [secrets.randbelow(2) for _ in range(m)]
            for _ in range(N)
        ], dtype=object)
        mask = self.he.BitDecomp(R @ pk.A)
        I_N = np.identity(N, dtype=object)
        M = msg * I_N + mask
        c = self.he.Flatten(M)
        return c

    @override
    def decrypt(self, sk, c):
        ell, q = self.setup.ell, self.setup.q
        i = ell - 1 # Can do this because we always choose q to be a perfect square
        c_i = c[i, :]
        x_i = np.inner(c_i, sk.v.reshape(-1)).item() % q
        return round(x_i / sk.v[i, 0].item())

    @override
    def eval(self, circuit_path, pk, inputs, sk):
        gates = parse_circuit(circuit_path, inputs, self.he, self.setup.q)
        state = {}
        for i, gate in enumerate(gates):
            state = gate.apply(state)
        return state[len(state)]

    def _secret_keygen(self):
        # sample t from Z_q^n
        n, q = self.setup.n, self.setup.q
        t = np.array([secrets.randbelow(q) for _ in range(n)], dtype=object)
        t = t.reshape(n, 1)
        sk = [1]
        for i in t:
            sk.append(q - i)  # This should be minus in mod q representation
        sk = np.array(sk, dtype=object).reshape(n + 1, 1)
        v = self.he.Powersof2(self.G, sk)
        return t, SecretKey(v)

    def _public_keygen(self, t):
        n, m, q = self.setup.n, self.setup.m, self.setup.q
        B = np.array([
            [secrets.randbelow(q) for _ in range(n)] for _ in range(m)
        ], dtype=object)

        e = np.array(
            [self.setup.chi() for _ in range(m)]
            , dtype=object).reshape(m, 1)

        b = (B @ t + e) % q
        A = np.hstack((b, B))
        return PublicKey(A)

class BootstrappedGSW(FHEScheme):

    def __init__(self, base: LeveledGSW):
        self.base = base

    @override
    def keygen(self):
        sk, pk = self.base.keygen()
        #pk.add_evaluation_key(self._create_evaluation_key(sk, pk))
        return sk, pk

    @override
    def encrypt(self, pk, msg):
        return self.base.encrypt(pk, msg)

    @override
    def decrypt(self, sk, c):
        return self.base.decrypt(sk, c)

    @override
    def eval(self, circuit_path, pk, inputs, sk):
        #TODO for now we give the secret key to use instead of the decryption circuitz
        gates = parse_circuit(circuit_path, inputs, self.base.he, self.base.setup.q)
        state = {}
        for i, gate in enumerate(gates):
            print(f"Evaluating gate {i} out of {len(gates)}")
            state = gate.apply(state)
            state[len(state)] = self.encrypt(pk, self.decrypt(sk, state[len(state)]))
        return state[len(state)]

    def _decryptc(self, ek, c) -> list[Gate]:
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""

    def _create_evaluation_key(self, sk, pk):
        # TODO this is very slow right now, why?
        # Get individual bits of the secret key
        vbits = [[int(b) for b in bin(v_i.item())[2:]] for v_i in sk.v.reshape(-1)]
        # Encrypt all bits of the secret key
        ek = [[self.encrypt(pk, b) for b in vb] for vb in vbits]
        return ek
