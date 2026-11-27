import secrets
from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import numpy as np
from numpy.f2py.auxfuncs import throw_error
from numpy.ma.core import left_shift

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
        i = ell - 1  # Can do this because we always choose q to be a perfect square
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
        t = np.array([secrets.randbelow(2) for _ in range(n)], dtype=np.uint64)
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

        # In the decryption circuits, when left shifting, we pad with zeroes.
        # This is a small optimization, that we can always employ an encryption of the same zero, and return this reference.
        self.null_reference = 0

    @override
    def keygen(self):
        sk, pk = self.base.keygen()
        # pk.add_evaluation_key(self._create_evaluation_key(sk, pk))
        return sk, pk

    @override
    def encrypt(self, pk, msg):
        return self.base.encrypt(pk, msg)

    @override
    def decrypt(self, sk, c):
        return self.base.decrypt(sk, c)

    @override
    def eval(self, circuit_path, pk, inputs, sk):
        # TODO for now we give the secret key to use instead of the decryption circuitz
        gates = parse_circuit(circuit_path, inputs, self.base.he, self.base.setup.q)
        state = {}
        for i, gate in enumerate(gates):
            print(f"Evaluating gate {i} out of {len(gates)}")
            state = gate.apply(state)
            state_dec = {}
            decryption_circuit, res = self._decryptcButForBits(pk.ek, sk, state[len(state)])
            for j, gated in enumerate(decryption_circuit):
                state_dec = gated.apply(state_dec)
            print("Result from the decryption circuit:", state_dec[res])
        return state[len(state)]

    def eval_old(self, circuit_path, pk, inputs, sk):
        # TODO for now we give the secret key to use instead of the decryption circuitz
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
        r = qhat * u_i
        s = sk.s.reshape(-1)
        n = len(s)
        gates: list[Gate] = []
        for i in range(n):
            s_i = s[i]
            r_i = r[i]
            gates.append(Input(2 * i + 1, s_i))
            gates.append(Input(2 * i + 2, r_i))
        for i in range(n):
            gates.append(Mul(2 * n + i + 1, [2 * i + 1, 2 * i + 2]))

        gates.append(Add(3 * n + 1, [2 * n + 1, 2 * n + 2]))
        for i in range(n - 2):
            gates.append(Add(3 * n + i + 2, [2 * n + i + 3, 3 * n + i + 1]))
        return gates

    def ThreeTwoAddition(self, add1, add2, add3, start_index, gates):
        # Here i am assuming that start-index is an index that is free and where the first value can go, this might be wrong.
        # add1, add2, add3 can be thought of as being bit vectors
        # But actually they are lists of index values, where these index point to the gates where these bit values can be found.
        n = len(add1)
        u = []  # Let u be the indexes where you can find (add1 xor add2 xor add3)
        v = [self.null_reference]  # Let v be the indexes where you can find
        for i in range(n):
            gates.append(Add(start_index + 2 * i, [add1[i], add2[i]]))
            gates.append(Add(start_index + 2 * i + 1, [start_index + 2 * i, add3[i]]))
            u.append(start_index + 2 * i + 1)
        # Here we are occupying 2n gate indexes, and u is accounted for, now we just need to compute v.
        new_start = 2 * n + start_index
        # Now we work on the majority computation Maj(x_i, y_i, z_i) = (x_i and y_i) or (x_i and z_i) or (y_i and z_i)
        for i in range(n - 1):
            gates.append(Mul(new_start + i * 5, [add1[i], add2[i]]))
            gates.append(Mul(new_start + i * 5 + 1, [add1[i], add3[i]]))
            gates.append(Mul(new_start + i * 5 + 2, [add2[i], add3[i]]))
            gates.append(Add(new_start + i * 5 + 3, [new_start + i * 5, new_start + i * 5 + 1]))
            gates.append(Add(new_start + i * 5 + 4, [new_start + i * 5 + 3, new_start + i * 5 + 2]))
            v.append(new_start + i * 5 + 4)
        end_index = new_start + 5 * (n - 1)
        # We won't account for the last v here, since it is assumed to overflow the range which is relevant for decryption.
        return u, v, end_index

    def left_shift(self, bits, factor):
        """
        bits is the bit representation of some value. Each index of bits is a reference to some value in the circuit.
        We return this value left shifted by factor.
        Since we are not interested in the bits to the left of the most significant bit, we drop these.
        We pad the right of the vector with null_references to pad with zeroes.
        """

        return [self.null_reference] * factor + list(bits[:len(bits) - factor])

    def carry_look_ahead_add(self, u, v, start_index, gates):
        """u and v are vectors of length ell that are references to bits"""
        # It is very important that very mul here is left associative, otherwise it won't work.
        # This is a ripple carry, since it is easier to implement.
        carry = [self.null_reference]
        p = []
        for i in range(1, self.base.setup.ell):
            new_index = start_index + 4 * i - 4
            # Look at the values for the previous bit to see if they carry over.
            j = i - 1
            gates.append(Mul(new_index, [u[j], v[j]]))  # g_j
            gates.append(Add(new_index + 1, [u[j], v[j]]))  # p_j
            p.append(new_index + 1)
            gates.append(Mul(new_index + 2, [carry[j], new_index + 1]))  # c_j \land p_j
            gates.append(Add(new_index + 3, [new_index + 2, new_index]))  # (c_j \land p_j) \oplus g_j
            carry.append(new_index + 3)
        end_index = start_index + 4 * (self.base.setup.ell - 1)
        gates.append(Add(end_index, [u[-1], v[-1]]))  # p_{ell-1}
        p.append(end_index)
        end_index += 1
        return p, carry, end_index

    def mult_bits_constant(self, r, sc, gates, start_index):
        """
        r is a vector of references to a bit, sc is a reference to a single bit.
        return a vector of references to    r * sc
        """
        n = len(r)
        r_sc = []  # Indexes where the new values r_sc can be found
        for bit in r:
            if bit ==1:
                r_sc.append(sc)
            # Note that sc should be some specific value
            else:
                r_sc.append(self.null_reference)
        end_index = start_index + n
        return r_sc, start_index

    def make_additive_circuit(self, inputs, gates, start_index):
        """
        input is a matrix of bits, which can be interpreted as a vector of values in Z_q
        return the sum of all entries of this vector in the 3-2 add representation
        """
        n = len(inputs)
        # Base case
        if n == 2:
            return inputs, start_index
        if n < 2:
            raise ValueError("Expected at least two input vectors")
        res = []
        iterations = n // 3
        # Reduce each group of three vectors to two vectors
        for i in range(iterations):
            u, v, start_index = self.ThreeTwoAddition(inputs[3 * i], inputs[3 * i + 1], inputs[3 * i + 2], start_index,
                                                      gates)
            res.append(u)
            res.append(v)
        # Preserve the remaining zero, one or two vectors
        res.extend(inputs[3 * iterations:])
        return self.make_additive_circuit(res, gates, start_index)

    def mult_bits(self, r, s, gates, start_index):
        # Sub-Goal evaluate r1 * s1
        n = len(r)
        ri_sij = []  # List over all the multiplications r_i * s_ij
        for i in range(n):
            rsc, end_index = self.mult_bits_constant(r[i], s, gates, start_index)
            start_index = end_index
            ri_sij.append(rsc)

        # Left shift each bit vector with the appropriate factor
        ri_sij_ls = []  # Here we left shift all the different multiplications, by the appropriate amount.
        for i in range(n):
            ri_sij_ls.append(self.left_shift(ri_sij[i], i))

        add_res, end_index = self.make_additive_circuit(ri_sij_ls, gates, start_index)
        u, v = add_res[0], add_res[1]
        # p, c, end_index = self.carry_look_ahead_add(u, v, index, gates)
        return u, v, end_index

    def r_to_float(self, r):
        number = sum(int(b) * 2 ** i for i, b in enumerate(r))
        scalar = 2 ** (-self.base.setup.ell + 1)
        return number * scalar

    def BitDecompositionOverR(self, r):
        # Note, that we make this LSB first instead.
        ell = self.base.setup.ell
        scalar = int(r * 2 ** (ell - 1))
        return [(scalar >> i) & 1 for i in range(ell)]

    def round_bits(self, p, c, gates, start_index):
        # First compute the first integer bit, then compute the rounding bit
        gates.append(Add(start_index, [p[-1], c[-1]]))
        gates.append(Add(start_index + 1, [p[-2], c[-2]]))
        # Round to nearest integer modulo 2
        gates.append(Add(start_index + 2, [start_index, start_index + 1]))
        return start_index + 2, start_index + 3

    def _decryptcButForBits(self, ek, sk, c):
        ell = self.base.setup.ell
        G = self.base.G
        q = self.base.setup.q
        n = self.base.setup.n

        c_i = c[ell - 1, :]
        u = (c_i @ G) % q

        gates = []
        gates.append(Input(self.null_reference, 0))
        gates.append(Input(1, 1))

        start_index = 2
        partial_products = []

        # Public coefficient u_0
        partial_products.append([
            1 if (int(u[0]) >> j) & 1
            else self.null_reference
            for j in range(ell)
        ])

        # Compute r_i * t_i
        for i in range(1, n + 1):
            t_i = (-int(sk.s.reshape(-1)[i])) % q

            gates.append(Input(start_index, t_i))
            secret_ref = start_index
            start_index += 1

            r_i = (-int(u[i])) % q

            bits = [
                (r_i >> j) & 1
                for j in range(ell)
            ]

            product, start_index = self.mult_bits_constant(
                bits, secret_ref, gates, start_index
            )

            partial_products.append(product)

        res, start_index = self.make_additive_circuit(
            partial_products, gates, start_index
        )

        p, carry, start_index = self.carry_look_ahead_add(
            res[0], res[1], start_index, gates
        )

        result, start_index = self.round_bits(
            p, carry, gates, start_index
        )

        print("Size of gates:", len(gates))

        return gates, result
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
        # vbits = [[int(b) for b in bin(v_i.item())[2:]] for v_i in sk.v.reshape(-1)]
        s = np.array([np.asarray(s_i).item() for s_i in sk.s.reshape(-1)], dtype=np.uint64)
        sbits = self.base.he.BitDecomp(s)
        # Encrypt all bits of the secret key
        # ek = [[self.encrypt(pk, b) for b in vb] for vb in vbits]
        print(len(sbits))
        ek = [self.encrypt(pk, sb) for sb in sbits]
        return ek
