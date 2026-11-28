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
        gates = parse_circuit(circuit_path, inputs, self.he, self.setup.q)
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
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        for i, gate in enumerate(gates):
            if isinstance(gate, Input):
                state = gate.apply(state)
            if not isinstance(gate, Input):
                print(f"Evaluating gate {i} out of {len(gates)}")
                state = gate.apply(state, self.base.he)
                state_dec = {}
                decryption_circuit, res = self._decryptcButForBits(pk, sk, state[len(state)])
                for j, gated in enumerate(decryption_circuit):
                    state_dec = gated.apply(state_dec, self.base.he)
                expected_dec = self.decrypt(sk, state[len(state)])
                actual_dec = self.decrypt(sk, state_dec[res])
                #print("Expected result: ", expected_dec)
                #print("Result from the decryption circuit:", actual_dec)
                assert expected_dec == actual_dec
                assert expected_dec == 1
                state[len(state)] = state_dec[res]
        return state[len(state)]

    def eval_for_experiment(self, circuit_path, pk, inputs, sk):
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        before_res = 1
        for i, gate in enumerate(gates):
            if isinstance(gate, Input):
                state = gate.apply(state)
            if not isinstance(gate, Input):
                print(f"Evaluating gate {i} out of {len(gates)}")
                #First compute all the values on the circuit.
                state = gate.apply(state, self.base.he)
                state_dec_test = {}
                decryption_circuit_test, res_test = self._decryptcButForBitsButWithoutEncryptions(pk, sk, state[len(state)])
                for j, gated in enumerate(decryption_circuit_test):
                    state_dec_test = gated.apply(state_dec_test)

                print("q: ", self.base.setup.q)
                print("Error before refreshing: ", compute_error(state[len(state)], sk.v, self.base.setup.q, before_res))
                before_res = state_dec_test[res_test]

                state_dec = {}
                decryption_circuit, res = self._decryptcButForBits(pk, sk, state[len(state)])
                for j, gated in enumerate(decryption_circuit):

                    state_dec = gated.apply(state_dec, self.base.he, sk, self.base.setup.q, state_dec_test[j])
                expected_dec = self.decrypt(sk, state[len(state)])
                actual_dec = self.decrypt(sk, state_dec[res])

                print("Error after refreshing: ", compute_error(state_dec[res], sk.v, self.base.setup.q, state_dec_test[res_test]))

                assert expected_dec == actual_dec
                assert expected_dec == 1
                state[len(state)] = state_dec[res]
        return state[len(state)]

    def eval_old(self, circuit_path, pk, inputs, sk):
        #TODO for now we give the secret key to use instead of the decryption circuitz
        gates = parse_circuit(circuit_path, inputs)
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
            gates.append(Input(2*i + 1, s_i))
            gates.append(Input(2*i + 2, r_i))
        for i in range(n):
            gates.append(Mul(2*n + i + 1, [2*i+1, 2*i+2]))

        gates.append(Add(3*n + 1, [2*n+1, 2*n+2]))
        for i in range(n-2):
            gates.append(Add(3*n + i + 2, [2*n + i + 3, 3*n + i + 1]))
        return gates

    def ThreeTwoAddition(self, add1, add2, add3, start_index, gates):
        #Here i am assuming that start-index is an index that is free and where the first value can go, this might be wrong.
        #add1, add2, add3 can be thought of as being bit vectors
        #But actually they are lists of index values, where these index point to the gates where these bit values can be found.
        n = len(add1)
        u = [] #Let u be the indexes where you can find (add1 xor add2 xor add3)
        v = [self.null_reference] #Let v be the indexes where you can find
        for i in range(n):
            #add2 corresponds to v of the previous level, which carry more noise, so put it on the left
            ref, new_ref = self._add(add2[i], add1[i], gates, start_index)
            ref, new_ref = self._add(ref, add3[i], gates, new_ref)
            u.append(ref)
            start_index = new_ref
        #Here we are occupying 2n gate indexes, and u is accounted for, now we just need to compute v.
        #Now we work on the majority computation Maj(x_i, y_i, z_i) = (x_i and y_i) or (x_i and z_i) or (y_i and z_i)
        for i in range(n-1):
            ref1, new_ref = self._mult(add2[i], add1[i], gates, start_index)
            ref2, new_ref = self._add(add2[i], add1[i], gates, new_ref)
            ref3, new_ref = self._mult(ref2, add3[i], gates, new_ref)
            ref4, new_ref = self._add(ref3, ref1, gates, new_ref)
            start_index = new_ref
            v.append(ref4)
        #We won't account for the last v here, since it is assumed to overflow the range which is relevant for decryption.
        return u, v, start_index

    def _add(self, a, b, gates, idx):
        if a == self.null_reference: return b, idx  # x xor 0 = x
        if b == self.null_reference: return a, idx
        gates.append(Add(idx, [a, b]))
        return idx, idx + 1

    def _mult(self, a, b, gates, idx):
        if self.null_reference in (a, b): return self.null_reference, idx  # x and 0 = 0
        gates.append(Mul(idx, [a, b]))
        return idx, idx + 1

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
        #It is very important that very mul here is left associative, otherwise it won't work.
        #This is a ripple carry, since it is easier to implement.
        carry = [self.null_reference]
        p = []
        for i in range(1,len(u)):
            new_index = start_index + 4*i - 4
            #Look at the values for the previous bit to see if they carry over.
            j = i - 1
            gates.append(Mul(new_index, [v[j], u[j]])) # g_j
            gates.append(Add(new_index + 1, [v[j], u[j]])) # p_j
            p.append(new_index+1)
            gates.append(Mul(new_index + 2, [carry[j], new_index + 1])) #c_j \land p_j
            gates.append(Add(new_index + 3, [new_index + 2, new_index])) # (c_j \land p_j) \oplus g_j
            carry.append(new_index + 3)
        end_index = start_index + 4*(len(u) - 1)
        gates.append(Add(end_index, [u[-1], v[-1]]))  # p_{ell-1}
        p.append(end_index)
        end_index += 1
        return p, carry, end_index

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
            u, v, start_index = self.ThreeTwoAddition(inputs[3 * i], inputs[3 * i + 1], inputs[3 * i + 2], start_index, gates)
            res.append(u)
            res.append(v)
        # Preserve the remaining zero, one or two vectors
        res.extend(inputs[3 * iterations:])
        return self.make_additive_circuit(res, gates, start_index)

    """
    def mult_bits(self, r, t_bit_ref, gates, start_index):
        #r is the vector of known bits, t_bit is a reference to a single bit
        n = len(r)
        ri_sij = [] #List over all the multiplications r_i * s_ij
        for i in range(n):
            rsc = self.mult_bits_constant(r, s[i], gates, start_index)
            ri_sij.append(rsc)
            
        #Left shift each bit vector with the appropriate factor
        ri_sij_ls = [] #Here we left shift all the different multiplications, by the appropriate amount.
        for i in range(n):
            ri_sij_ls.append(self.left_shift(ri_sij[i], i))
            
        add_res, end_index = self.make_additive_circuit(ri_sij_ls, gates, start_index)
        u, v = add_res[0], add_res[1]
        return u, v, end_index
    """

    def r_to_float(self, r):
        number = sum(int(b) * 2 ** i for i, b in enumerate(r))
        scalar = 2 ** (-self.base.setup.ell + 1)
        return number * scalar

    def BitDecompositionOverR(self, r):
        #Note, that we make this LSB first instead.
        ell = self.base.setup.ell
        scalar = int(r * 2 ** (ell - 1))
        return [(scalar >> i) & 1 for i in range(ell)]

    def round_bits(self, p, c, gates, start_index):
        #First compute the first integer bit, then compute the rounding bit
        gates.append(Add(start_index, [p[-1], c[-1]]))
        gates.append(Add(start_index + 1, [p[-2], c[-2]]))
        # Round to nearest integer modulo 2
        gates.append(Add(start_index + 2, [start_index, start_index + 1]))
        return start_index + 2, start_index + 3

    def _decryptcButForBits(self, pk, sk: SecretKey, c):
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q, n = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G % q
        qhat = 2 / q
        r_first = qhat * u_i
        r_0 = [self.BitDecompositionOverR(r_i) for r_i in r_first][0]
        r_before_bitdecomp = (-(qhat * u_i)) % 2
        r = [self.BitDecompositionOverR(r_i) for r_i in r_before_bitdecomp]
        r[0] = r_0
        r = [bits[-6:] for bits in r]
        r_0 = r[0]
        #We want to change this, such that now we just use this t, t is now bits, which should make it a lot more simple.
        t = [(-int(s_i)) % q for s_i in sk.s.reshape(-1)[1:]]
        t_enc = self._create_evaluation_key(t, pk)

        s = np.array([np.asarray(s_i).item() for s_i in sk.s.reshape(-1)], dtype=np.uint64)
        s = self.base.he.BitDecomp(s)
        s = np.asarray(s).reshape(-1, ell).tolist()
        N = self.base.setup.N
        gates: list[Gate] = []
        start_index = 1
        t_refs = []
        gates.append(Input(self.null_reference, np.zeros((N, N), dtype=np.uint64)))
        for i in range(n):
            gates.append(Input(start_index, t_enc[i]))
            t_refs.append(start_index)
            start_index = start_index + 1

        r0_indexes = []
        for i in range(len(r_0)):
            #This is not optimal to encrypt these values, should probably be optimised later.
            gates.append(Input(start_index,  r_0[i]*np.eye(N, dtype=np.uint64)))
            r0_indexes.append(start_index)
            start_index += 1

        partial_products = []
        partial_products.append(r0_indexes)
        for i in range(1, n + 1):
            rtc = self.mult_bits_constant(r[i], t_refs[i-1])
            partial_products.append(rtc)

        res, end_index = self.make_additive_circuit(partial_products, gates, start_index)
        start_index = end_index
        u, v = res[0], res[1]

        p, c, end_index = self.carry_look_ahead_add(u, v, start_index, gates)
        start_index = end_index

        res, end_index = self.round_bits(p,c,gates, start_index)

        print("Size of gates:", np.size(gates))
        return gates, res

    def _decryptcButForBitsButWithoutEncryptions(self, pk, sk: SecretKey, c):
        """Creates the decryption circuit with the given evaluation key and ciphertext hardcoded"""
        ell, G, q, n = self.base.setup.ell, self.base.G, self.base.setup.q, self.base.setup.n
        i = ell - 1
        c_i = c[i, :]
        u_i = c_i @ G % q
        qhat = 2 / q
        r_first = qhat * u_i
        r_0 = [self.BitDecompositionOverR(r_i) for r_i in r_first][0]
        r_before_bitdecomp = (-(qhat * u_i)) % 2
        r = [self.BitDecompositionOverR(r_i) for r_i in r_before_bitdecomp]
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

        res, end_index = self.make_additive_circuit(partial_products, gates, start_index)
        start_index = end_index
        u, v = res[0], res[1]

        p, c, end_index = self.carry_look_ahead_add(u, v, start_index, gates)
        start_index = end_index

        res, end_index = self.round_bits(p,c,gates, start_index)

        print("Size of gates:", np.size(gates))
        return gates, res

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

    def _create_evaluation_key(self, t, pk):
        # Get encryption of the bits in t.
        ek = [self.encrypt(pk, tdog) for tdog in t]
        return ek
