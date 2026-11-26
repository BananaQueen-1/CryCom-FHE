import secrets
from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import numpy as np

from Approx_GCD import decrypt
from HomomorphicOperations import HomomorphicOperations
from circuit import parse_circuit
from gate import Gate, Mul, Add, Input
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
        ], dtype=np.uint64)
        mask = self.he.BitDecomp(R @ pk.A)
        I_N = np.identity(N, dtype=np.uint64)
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
        t = np.array([secrets.randbelow(q) for _ in range(n)], dtype=np.uint64)
        t = t.reshape(n, 1)
        # sk = (1, -t) with -t in mod q representation
        sk = np.concatenate(([1], (q - t.reshape(-1)))).astype(np.uint64).reshape(n + 1, 1)
        v = self.he.Powersof2(self.G, sk)
        return t, SecretKey(sk, v)

    def _public_keygen(self, t):
        n, m, q = self.setup.n, self.setup.m, self.setup.q
        B = np.array([
            [secrets.randbelow(q) for _ in range(n)] for _ in range(m)
        ], dtype=np.uint64)

        e = np.array(
            [self.setup.chi() for _ in range(m)]
            , dtype=np.uint64).reshape(m, 1)

        b = (B @ t + e) % q
        A = np.hstack((b, B))
        return PublicKey(A)

class BootstrappedGSW(FHEScheme):

    def __init__(self, base: LeveledGSW):
        self.base = base
        self.ctr = 0

    @override
    def keygen(self):
        sk, pk = self.base.keygen()
        #pk.add_evaluation_key(self._create_evaluation_key(sk, pk))
        return sk, pk

    @override
    def encrypt(self, pk, msg):
        self.ctr += 1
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
            state_dec = {}
            decryption_circuit = self._decryptc(pk.ek, sk, state[len(state)])
            for gated in decryption_circuit:
                state_dec = gated.apply(state_dec)
            decrypted_partial_result = round(state_dec[len(state_dec)]) % 2
            print("Partial result:", decrypted_partial_result)
            state[len(state)] = self.encrypt(pk, decrypted_partial_result)
        return state[len(state)]

    def eval_old(self, circuit_path, pk, inputs, sk):
        #TODO for now we give the secret key to use instead of the decryption circuitz
        gates = parse_circuit(circuit_path, inputs, self.base.he, self.base.setup.q)
        state = {}
        for i, gate in enumerate(gates):
            print(f"Evaluating gate {i} out of {len(gates)}")
            state = gate.apply(state)
            state[len(state)] = self.encrypt(pk, self.decrypt(sk, state[len(state)]))
        return state[len(state)]

    def _decryptc(self, ek, sk: SecretKey, c) -> list[Gate]:
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q = self.base.setup.ell, self.base.G, self.base.setup.q
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G
        qhat = 2 / q
        r = (qhat * u_i) % 2
        print(np.shape(r))
        #Do bit decomposition later
        #s = np.array([np.asarray(s_i).item() for s_i in sk.s.reshape(-1)], dtype=np.uint64)
        #s = self.base.he.BitDecomp(s)
        s = sk.s.reshape(-1)
        n = len(s)
        gates: list[Gate] = []
        for i in range(n):
            s_i = s[i]
            r_i = r[i]
            gates.append(Input(2*i + 1, s_i))
            gates.append(Input(2*i + 2, r_i))
        for i in range(n):
            gates.append(Mul(2*n + i + 1, [2*i+1, 2*i+2]))

        gates.append(Add(3*n + 1, [2*n+1, 2*n+2]))
        for i in range(n-2):
            gates.append(Add(3*n + i + 2, [2*n + i + 3, 3*n + i + 1]))
        return gates

    def dec_for_bootstrapping(self, sk: SecretKey, c):
        ell, G, q = self.base.setup.ell, self.base.G, self.base.setup.q
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G
        qhat = 2 / q
        r = (qhat * u_i) % 2
        res = round(np.inner(r, sk.s.reshape(-1))) % 2
        return res

    def dec_for_bootstrapping_old(self, sk: SecretKey, c):
        ell, G, q = self.base.setup.ell, self.base.G, self.base.setup.q
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G
        uisk = np.inner(u_i, sk.s.reshape(-1))
        res = (2 * uisk // q) % 2
        return int(res)

    def _create_evaluation_key(self, sk: SecretKey, pk: PublicKey):
        # Get individual bits of the secret key
        #vbits = [[int(b) for b in bin(v_i.item())[2:]] for v_i in sk.v.reshape(-1)]
        s = np.array([np.asarray(s_i).item() for s_i in sk.s.reshape(-1)], dtype=np.uint64)
        sbits = self.base.he.BitDecomp(s)
        # Encrypt all bits of the secret key
        #ek = [[self.encrypt(pk, b) for b in vb] for vb in vbits]
        print(len(sbits))
        ek = [self.encrypt(pk, sb) for sb in sbits]
        return ek
