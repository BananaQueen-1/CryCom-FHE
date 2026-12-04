import secrets
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import numpy as np
from circuit.gate import Gate, Mul, Add, Input, Not
from tqdm import tqdm

from scheme.gadget import Gadget
from circuit.circuit import parse_circuit
from scheme.key import SecretKey, PublicKey
from scheme.setup import GSWSetup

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
    def eval(self, circuit_path: Path, pk: PublicKey, inputs):
        """Evaluation algorithm"""

class LeveledGSW(FHEScheme):

    def __init__(self, setup: GSWSetup):
        self.setup = setup
        self.gadget = Gadget(setup.n, setup.N, setup.ell, setup.q)
        self.g = self.gadget.gadget_vec()
        self.G = self.gadget.gadget_matrix(setup.n + 1)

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
        mask = self.gadget.BitDecomp(R @ pk.A)
        I_N = np.identity(N, dtype=np.uint64)
        M = msg * I_N + mask
        c = self.gadget.Flatten(M)
        return c

    @override
    def decrypt(self, sk, c):
        ell, q = self.setup.ell, self.setup.q
        i = ell - 1 # Can do this because we always choose q to be a perfect square
        c_i = c[i, :]
        x_i = np.inner(c_i, sk.v.reshape(-1)).item() % q
        return round(x_i / sk.v[i, 0].item()) % 2

    @override
    def eval(self, circuit_path, pk, inputs):
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        for gate in tqdm(gates, desc="Evaluating circuit", unit="gate"):
            state = gate.apply(state, self.gadget)
        return state[len(state)]

    def _secret_keygen(self):
        # sample t from Z_q^n
        n, q = self.setup.n, self.setup.q
        t = np.array([secrets.randbelow(2) for _ in range(n)], dtype=np.uint64)
        t = t.reshape(n, 1)

        # sk = (1, -t) with -t in mod q representation
        sk = np.concatenate(([1], (q - t.reshape(-1)))).astype(np.uint64).reshape(n + 1, 1)
        v = self.gadget.Powersof2(self.G, sk)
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

class ExperimentalLeveledGSW(LeveledGSW):
    """
    Leveled evaluation that also tracks noise. Every gate is evaluated twice,
    once encrypted and once in plaintext, so every wire has a known integer
    message mu, and the noise of the ciphertext on that wire is |C v - mu v|.
    """

    @override
    def eval(self, circuit_path, pk, inputs, sk=None, plain_inputs=None):
        if plain_inputs is None:
            plain_inputs = [self.decrypt(sk, c) for c in inputs]
        gates = parse_circuit(circuit_path, inputs)
        plain_gates = parse_circuit(circuit_path, plain_inputs)
        state, plain = {}, {}
        self.records = []
        self.eval_time = 0.0
        for gate, plain_gate in tqdm(zip(gates, plain_gates), total=len(gates), desc="Evaluating circuit", unit="gate"):
            start = time.perf_counter()
            state = gate.apply(state, self.gadget)
            gate_time = time.perf_counter() - start
            self.eval_time += gate_time
            plain = plain_gate.apply(plain)
            g = gate.gate_number
            error = self._noise(sk, state[g], plain[g])

            self.records.append({"gate": g, "type": type(gate).__name__, "error": error, "time": gate_time})
        return state[len(state)]

    def _noise(self, sk, c, mu):
        return compute_error(c, sk.v, self.setup.q, mu)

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
    def eval(self, circuit_path, pk, inputs):
        gates = parse_circuit(circuit_path, inputs)
        state = {}
        for gate in tqdm(gates, desc="Evaluating circuit", unit="gate"):
            state = gate.apply(state, self.base.gadget)
            if not isinstance(gate, (Input, Not)):
                # Input and not gates do not need to be bootstrapped
                state[len(state)] = self._bootstrap(pk.ek, state[len(state)])
        return state[len(state)]

    def _bootstrap(self, ek, val):
        decryption_circuit, res = self._decryptc(ek, val)
        decryption_state = {}
        for j, gated in enumerate(decryption_circuit):
            decryption_state = gated.apply(decryption_state, self.base.gadget)
        return decryption_state[res]

    def _decryptc(self, ek, c, plaintext=False) -> tuple[list[Gate], int]:
        """
        Creates the decryption circuit with the given evaluation key and ciphertext hardcoded.
        With plaintext=True, ek must be the bits of t, and the circuit computes on plain integers instead.
        """
        gates: list[Gate] = []
        idx = 1

        r0, r = self._compute_r(c)
        r0_refs, t_refs, idx = self._create_input_gates(r0, ek, gates, idx, plaintext)
        p, c, idx = self._create_inner_product_gates(r, r0_refs, t_refs, gates, idx)
        res = self._round_bits(p, c, gates, idx)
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

    def _create_input_gates(self, r0, ek, gates, idx, plaintext=False):
        """
        Creates the input gates for the decryption circuit for t and r0.
        With plaintext=True the constants stay plain integers instead of trivial encryptions,
        so the same circuit can be evaluated without encryption.
        """
        n, N = self.base.setup.n, self.base.setup.N
        # Known constants: plain integers, or trivial noiseless encryptions 0 and I_N
        encode0 = (lambda: 0) if plaintext else (lambda: np.zeros((N, N), dtype=np.uint64))
        encode1 = (lambda: 1) if plaintext else (lambda: np.eye(N, dtype=np.uint64))
        t_refs = []
        gates.append(Input(self.null_reference, encode0()))
        for i in range(n):
            gates.append(Input(idx, ek[i]))
            t_refs.append(idx)
            idx += 1

        r0_refs = []
        for i in range(len(r0)):
            # This is not optimal to encrypt these values, should probably be optimised later.
            gates.append(Input(idx, encode1() if r0[i] == 1 else encode0()))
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
        for i in range(1, self.base.setup.n + 1):
            rtc = self.mult_bits_constant(r[i], t_refs[i - 1])
            products.append(rtc)
        products.append(r0_refs)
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
        """a xor b, which the Add gate computes."""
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
    """
    Bootstrapped evaluation that also tracks noise. Every gate is evaluated twice in lockstep,
    once encrypted and once in plaintext, so every wire has a known integer
    message mu, and the noise of the ciphertext on that wire is |C v - mu v|.
    """

    @override
    def eval(self, circuit_path, pk, inputs, sk=None, plain_inputs=None):
        if plain_inputs is None:
            plain_inputs = [self.decrypt(sk, c) for c in inputs]
        q = self.base.setup.q
        t_bits = [(-int(s_i)) % q for s_i in sk.s.reshape(-1)[1:]]

        gates = parse_circuit(circuit_path, inputs)
        plain_gates = parse_circuit(circuit_path, plain_inputs)
        state, plain = {}, {}
        self.records = []
        self.eval_time = 0.0
        for gate, plain_gate in tqdm(zip(gates, plain_gates), total=len(gates), desc="Evaluating circuit", unit="gate"):
            start = time.perf_counter()
            state = gate.apply(state, self.base.gadget)
            gate_time = time.perf_counter() - start
            self.eval_time += gate_time
            plain = plain_gate.apply(plain)
            if isinstance(gate, (Input, Not)):
                # Input and not gates do not need to be bootstrapped
                continue
            g = gate.gate_number
            before_bootstrap_error = self._noise(sk, state[g], plain[g])

            start = time.perf_counter()
            dec_gates, res = self._decryptc(pk.ek, state[g])
            bootstrap_time = time.perf_counter() - start
            plain_dec_gates, _ = self._decryptc(t_bits, state[g], plaintext=True)
            dec_state, plain_dec, decryption_noise, run_time = self._run_lockstep(dec_gates, plain_dec_gates, sk)
            bootstrap_time += run_time
            self.eval_time += bootstrap_time

            assert plain_dec[res] % 2 == self.decrypt(sk, state[g]), "decryption circuit computed the wrong bit"
            state[g], plain[g] = dec_state[res], plain_dec[res]
            after_bootstrap_error = self._noise(sk, state[g], plain[g])

            self.records.append({"gate": g, "before bootstrapping error": before_bootstrap_error,
                                 "after bootstrapping error": after_bootstrap_error, "decryption noise": decryption_noise,
                                 "size": len(dec_gates), "time": gate_time, "bootstrapping time": bootstrap_time})
        return state[len(state)]

    def _run_lockstep(self, gates, plain_gates, sk):
        """Evaluates the encrypted and the plaintext version of the same circuit, measuring noise on every wire,
        and the time spent on the encrypted evaluation."""
        state, plain, noise, elapsed = {}, {}, [], 0.0
        for gate, plain_gate in zip(gates, plain_gates):
            start = time.perf_counter()
            state = gate.apply(state, self.base.gadget)
            elapsed += time.perf_counter() - start
            plain = plain_gate.apply(plain)
            g = gate.gate_number
            noise.append(self._noise(sk, state[g], plain[g]))
        return state, plain, noise, elapsed

    def _noise(self, sk, c, mu):
        return compute_error(c, sk.v, self.base.setup.q, mu)