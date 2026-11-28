import secrets
from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import numpy as np

from HomomorphicOperations import HomomorphicOperations
from circuit import parse_circuit
from gate import Gate, Mul, Add, Input
from key import SecretKey, PublicKey
from setup import GSWSetup

def compute_error(c, v, q, mu):
    c = np.asarray(c, dtype=object)
    v = np.asarray(v, dtype=object).reshape(-1)
    q = int(q)
    mu = int(mu)

    error = (c @ v - mu * v) % q
    error = (error + q // 2) % q - q // 2

    return max(abs(e) for e in error)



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
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        for i, gate in enumerate(gates):
            state = gate.apply(state, self.base.he)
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

        #In the decryption circuits, when left shifting, we pad with zeroes.
        #This is a small optimization, that we can always employ an encryption of the same zero, and return this reference.
        self.null_reference = 0

    @override
    def keygen(self):
        sk, pk = self.base.keygen()
        pk.add_evaluation_key(self._create_evaluation_key(sk, pk))
        return sk, pk

    @override
    def encrypt(self, pk, msg):
        return self.base.encrypt(pk, msg)

    @override
    def decrypt(self, sk, c):
        return self.base.decrypt(sk, c)

    @override
    def eval(self, circuit_path, pk, inputs, sk):
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        for i, gate in enumerate(gates):
            state = gate.apply(state, self.base.he)
            if not isinstance(gate, Input):
                # Input gates do not need to be bootstrapped
                state[len(state)] = self._bootstrap(pk.ek, sk, state[len(state)])
        return state[len(state)]

    def _bootstrap(self, ek, sk: SecretKey, val):
        decryption_circuit, res = self._decryptc(ek, val)
        decryption_state = {}
        for j, gated in enumerate(decryption_circuit):
            decryption_state = gated.apply(decryption_state, self.base.he)
        expected_dec = self.decrypt(sk, val)
        actual_dec = self.decrypt(sk, decryption_state[res])
        assert expected_dec == actual_dec
        assert expected_dec == 1
        return decryption_state[res]

    def _decryptc(self, ek, c) -> tuple[list[Gate], int]:
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q, n, N = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n, self.base.setup.N
        gates: list[Gate] = []
        idx = 1

        r0, r = self._compute_r(c)
        r0_refs, t_refs, idx = self._create_input_gates(r0, ek, gates, idx)
        p, c, idx = self._create_inner_product_gates(r, r0_refs, t_refs, gates, idx)
        res = self._round_bits(p, c, gates, idx)

        print("Size of gates:", np.size(gates))
        return gates, res

    def _compute_r(self, c):
        ell, G, q, n = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G % q
        qhat = 2 / q
        r_before_bitdecomp = (-(qhat * u_i)) % 2
        r = [self._r_bit_decomp(r_i) for r_i in r_before_bitdecomp]
        r[0] = self._r_bit_decomp(qhat * u_i[0])  # s_0 = 1, so no negation
        r = [bits[-6:] for bits in r]
        return r[0], r

    def _create_input_gates(self, r0, ek, gates, idx):
        """
        Creates the input gates for the decryption circuit for t and r0.
        """
        n, N = self.base.setup.n, self.base.setup.N
        t_refs = []
        gates.append(Input(self.null_reference, np.zeros((N, N), dtype=np.uint64)))
        for i in range(n):
            gates.append(Input(idx, ek[i]))
            t_refs.append(idx)
            idx += 1

        r0_refs = []
        for i in range(len(r0)):
            # This is not optimal to encrypt these values, should probably be optimised later.
            gates.append(Input(idx, r0[i] * np.eye(N, dtype=np.uint64)))
            r0_refs.append(idx)
            idx += 1
        return r0_refs, t_refs, idx

    def _create_inner_product_gates(self, r, r0_refs, t_refs, gates, idx):
        """
        Computes the inner product between r and t.
        r is a matrix of bits, where each row corresponds to the binary representation of a value.
        t is a single vector of bits, where each corresponds to a value.
        """
        products = self._mult_bit_vectors(r, r0_refs, t_refs)
        res, idx = self.create_addition_circuit(products, gates, idx)
        u, v = res[0], res[1]
        p, c, idx = self._ripple_carry_add(u, v, gates, idx)
        return p, c, idx

    def _mult_bit_vectors(self, r, r0_refs, t_refs):
        """
        Computes the multiplication between r_i and t_i in the inner product between r and t
        r is vector of values, where each value is represented by its bit decomposition.
        All values of t are bits, so it is just a single vector.
        """
        products = []
        products.append(r0_refs)
        for i in range(1, self.base.setup.n + 1):
            rtc = self.mult_bits_constant(r[i], t_refs[i - 1])
            products.append(rtc)
        return products

    def mult_bits_constant(self, r, tc):
        """
        r is a vector of known bits, tc is a reference to a single bit.
        return a vector of references to r * tc
        """
        r_tc = [] #Indexes where the new values r_tc can be found
        for i in range(len(r)):
            #Note that tc should be some specific value
            ref = 0
            if r[i] == 0: ref = self.null_reference
            if r[i] == 1: ref = tc
            r_tc.append(ref)
        return r_tc

    def _ripple_carry_add(self, u, v, gates, idx):
        """
        u and v are vectors that are references to bits.
        We make sure to make operations left associative in the sense that the most noisy value is always on the left
        """
        carry = [self.null_reference]
        p = []
        assert len(u) == len(v)
        for i in range(1,len(u)):
            #Look at the values for the previous bit to see if they carry over.
            j = i - 1
            ref_gj, idx = self._mult(v[j], u[j], gates, idx) # g_j
            ref_pj, idx = self._add(v[j], u[j], gates, idx) # p_j
            ref_mult_cj_pj, idx = self._mult(carry[j], ref_pj, gates, idx) # c_j * p_j
            ref_res, idx = self._add(ref_mult_cj_pj, ref_gj, gates, idx) # (c_j * p_j) + g_j
            p.append(ref_pj)
            carry.append(ref_res)
        ref_p_last, idx = self._add(v[-1], u[-1], gates, idx)
        p.append(ref_p_last)
        return p, carry, idx

    def three_two_addition(self, u, v, val, gates, idx):
        #u,v are the values from the previous 3-2 addition, and val is the value to add on, either a u or a v.
        n = len(u)
        new_u = [] #Let u be the indexes where you can find (add1 xor add2 xor add3)
        new_v = [self.null_reference] #Let v be the indexes where you can find

        #Compute u
        for i in range(n):
            #v is computed from more gates than u, so put it to the left
            ref, idx = self._add(v[i], u[i], gates, idx)
            ref, idx = self._add(ref, val[i], gates, idx)
            new_u.append(ref)

        #Compute v
        for i in range(n-1):
            ref1, idx = self._mult(v[i], u[i], gates, idx)
            ref2, idx = self._add(v[i], u[i], gates, idx)
            ref3, idx = self._mult(ref2, val[i], gates, idx)
            ref4, idx = self._add(ref3, ref1, gates, idx)
            new_v.append(ref4)
        return new_u, new_v, idx

    def _right_shift(self, bits, factor):
        """
        bits is the bit representation of some value with LSB first. Each index of bits is a reference to some value in the circuit.
        We return this value right shifted by factor.
        Since we are not interested in the bits to the right of the most significant bit, we drop these.
        We pad the left of the vector with null_references to pad with zeroes.
        """
        return [self.null_reference] * factor + list(bits[:len(bits) - factor])
    
    def create_addition_circuit(self, inputs, gates, idx):
        """
        input is a matrix of bits, which can be interpreted as a vector of values
        return the sum of all entries of this vector in the 3-2 add representation
        """
        n = len(inputs)
        # Base case
        if n == 2:
            return inputs, idx
        if n < 2:
            raise ValueError("Expected at least two input vectors")
        res = []
        iterations = n // 3
        # Reduce each group of three vectors to two vectors
        for i in range(iterations):
            u, v, idx = self.three_two_addition(inputs[3 * i], inputs[3 * i + 1], inputs[3 * i + 2], gates, idx)
            res.append(u)
            res.append(v)
        # Preserve the remaining zero, one or two vectors
        res.extend(inputs[3 * iterations:])
        return self.create_addition_circuit(res, gates, idx)

    def _r_to_float(self, r):
        number = sum(int(b) * 2 ** i for i, b in enumerate(r))
        scalar = 2 ** (-self.base.setup.ell + 1)
        return number * scalar

    def _r_bit_decomp(self, r):
        #Note, that we make this LSB first.
        ell = self.base.setup.ell
        scalar = int(r * 2 ** (ell - 1))
        return [(scalar >> i) & 1 for i in range(ell)]

    def _round_bits(self, p, c, gates, idx):
        #First compute the first integer bit, then compute the rounding bit
        ref1, idx = self._add(p[-1], c[-1], gates, idx)
        ref2, idx = self._add(p[-2], c[-2], gates, idx)

        # Round to nearest integer modulo 2
        ref3, idx = self._add(ref1, ref2, gates, idx)
        return ref3

    def _add(self, a, b, gates, idx):
        if a == self.null_reference: return b, idx  # x xor 0 = x
        if b == self.null_reference: return a, idx
        gates.append(Add(idx, [a, b]))
        return idx, idx + 1

    def _mult(self, a, b, gates, idx):
        if self.null_reference in (a, b): return self.null_reference, idx  # x and 0 = 0
        gates.append(Mul(idx, [a, b]))
        return idx, idx + 1

    def _create_evaluation_key(self, sk: SecretKey, pk):
        # Get encryption of the bits in t.
        t = [(-int(s_i)) % self.base.setup.q for s_i in sk.s.reshape(-1)[1:]]
        ek = [self.encrypt(pk, tdog) for tdog in t]
        return ek

class ExperimentalBootstrappedGSW(BootstrappedGSW):
    def __init__(self, base: LeveledGSW):
        super().__init__(base)

    @override
    def eval(self, circuit_path, pk, inputs, sk):
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        before_res = 1
        for i, gate in enumerate(gates):
            if isinstance(gate, Input):
                state = gate.apply(state)
            if not isinstance(gate, Input):
                print(f"Evaluating gate {i} out of {len(gates)}")
                # First compute all the values on the circuit.
                state = gate.apply(state, self.base.he)
                state_dec_test = {}
                decryption_circuit_test, res_test = self._decryptc(sk, state[len(state)])
                for j, gated in enumerate(decryption_circuit_test):
                    state_dec_test = gated.apply(state_dec_test)

                print("q: ", self.base.setup.q)
                print("Error before refreshing: ",
                      compute_error(state[len(state)], sk.v, self.base.setup.q, before_res))
                before_res = state_dec_test[res_test]

                state_dec = {}
                decryption_circuit, res = super()._decryptc(pk.ek, state[len(state)])
                for j, gated in enumerate(decryption_circuit):
                    state_dec = gated.apply(state_dec, self.base.he, sk, self.base.setup.q, state_dec_test[j])
                expected_dec = self.decrypt(sk, state[len(state)])
                actual_dec = self.decrypt(sk, state_dec[res])

                print("Error after refreshing: ",
                      compute_error(state_dec[res], sk.v, self.base.setup.q, state_dec_test[res_test]))

                assert expected_dec == actual_dec
                assert expected_dec == 1
                state[len(state)] = state_dec[res]
        return state[len(state)]

    def _decryptc(self, sk, c) -> tuple[list[Gate], int]:
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q, n, N = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n, self.base.setup.N
        gates: list[Gate] = []
        idx = 1

        r0, r = self._compute_r(c)
        r0_refs, t_refs, idx = self._create_input_gates(r0, sk, gates, idx)
        p, c, idx = self._create_inner_product_gates(r, r0_refs, t_refs, gates, idx)
        res = self._round_bits(p, c, gates, idx)

        print("Size of gates:", np.size(gates))
        return gates, res

    def _create_input_gates(self, r0, sk, gates, idx):
        """
        Creates the input gates for the decryption circuit for t and r0.
        """
        n, N, q = self.base.setup.n, self.base.setup.N, self.base.setup.q
        t = [(-int(s_i)) % q for s_i in sk.s.reshape(-1)[1:]]
        t_refs = []
        gates.append(Input(self.null_reference, 0))
        for i in range(n):
            gates.append(Input(idx, t[i]))
            t_refs.append(idx)
            idx += 1

        r0_refs = []
        for i in range(len(r0)):
            # This is not optimal to encrypt these values, should probably be optimised later.
            gates.append(Input(idx, r0[i]))
            r0_refs.append(idx)
            idx += 1
        return r0_refs, t_refs, idx

    def _decryptcButForBitsButWithoutEncryptions(self, pk, sk: SecretKey, c):
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q, n = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G % q
        qhat = 2 / q
        r_first = qhat * u_i
        r_0 = [self._r_bit_decomp(r_i) for r_i in r_first][0]
        r_before_bitdecomp = (-(qhat * u_i)) % 2
        r = [self._r_bit_decomp(r_i) for r_i in r_before_bitdecomp]
        r[0] = r_0
        r = [bits[-6:] for bits in r]
        r_0 = r[0]
        #We want to change this, such that now we just use this t, t is now bits, which should make it a lot more simple.
        t = [(-int(s_i)) % q for s_i in sk.s.reshape(-1)[1:]]

        s = np.array([np.asarray(s_i).item() for s_i in sk.s.reshape(-1)], dtype=np.uint64)
        s = self.base.he.BitDecomp(s)
        s = np.asarray(s).reshape(-1, ell).tolist()
        N = self.base.setup.N
        gates: list[Gate] = []
        start_index = 1
        t_refs = []
        gates.append(Input(self.null_reference, 0))
        for i in range(n):
            gates.append(Input(start_index, t[i]))
            t_refs.append(start_index)
            start_index = start_index + 1

        r0_indexes = []
        for i in range(len(r_0)):
            #This is not optimal to encrypt these values, should probably be optimised later.
            gates.append(Input(start_index,  r_0[i]))
            r0_indexes.append(start_index)
            start_index += 1

        partial_products = []
        partial_products.append(r0_indexes)
        for i in range(1, n + 1):
            rtc = self.mult_bits_constant(r[i], t_refs[i-1])
            partial_products.append(rtc)

        res, end_index = self.create_addition_circuit(partial_products, gates, start_index)
        start_index = end_index
        u, v = res[0], res[1]

        p, c, end_index = self._ripple_carry_add(u, v, start_index, gates)
        start_index = end_index

        res, end_index = self._round_bits(p, c, gates, start_index)

        print("Size of gates:", np.size(gates))
        return gates, res
