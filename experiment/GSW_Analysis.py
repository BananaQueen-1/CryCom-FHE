import os
import random
import secrets
import numpy as np

from experiment.Approx_GCD_Analysis import number_of_trials
from scheme.gadget import Gadget
from circuit.circuit import parse_circuit, CIRCUIT_DIR

class error_analysis:
    def __init__(self, security_param, L, circuit_path):
        self.gsw_lambda = security_param
        self.L = L
        self.circuit_path = circuit_path

        #Parameters that should be configured in setup
        self.n = None
        self.q = None
        self.N = None
        self.m = None
        self.chi = None
        self.ell = None

        self.setup_insecure()

        #Key generation
        self.sk = None
        self.v = None
        self.A = None

        self.he = Gadget(self.n, self.N, self.ell, self.q)

        self.SecretKeyGen()
        self.PublicKeyGen()

        self.g = self.he.gadget_vec()
        self.G = self.he.gadget_matrix(self.n + 1)

    def send_public_information(self):
        return (self.pk, self.n, self.N, self.ell, self.q, self.m,  self.Enc(self.x_0), self.Enc(self.x_1), self.Enc(self.x_2))

    def Powersof2(self,G, a):
        return (G @ a) % self.q

    def setup(self):
        #Let L be the multiplicative depth of the circuit
        #Select the security parameters in relation to Shai Halevi
        #TODO does rounding matter for n
        self.n = max(self.gsw_lambda, int(4*self.L*np.log2(self.L)))
        self.ell = self.n
        #q= 2^n^epsilon (epsilon < 1) for simplicity in insecure version epsilon = 1
        self.q = 2**self.n
        #N = n * log(q)
        self.N = self.n * (self.n+1)
        #m in Shai Halevi
        self.m = 1 + 2*self.n*(2 + self.n)
        #Define chi, such that it is bounded by n
        self.chi = lambda: random.randint(0, self.n)

    def setup_insecure(self):
        #clearly insecure setup
        self.n = 2
        self.ell = 40
        self.q = 2 ** self.ell
        self.N = (self.n + 1) * self.ell
        self.m = 1 + 2 * self.n * (self.ell + 2)
        self.chi = lambda: random.randint(0, self.n)

    def SecretKeyGen(self):
        #sample t from Z_q^n
        t = np.array([secrets.randbelow(2) for _ in range(self.n)], dtype=object)
        sk = [1]
        for i in t:
            sk.append(self.q - i) #This should be minus in mod q representation
        sk = np.array(sk,dtype=object).reshape(self.n+1,1)
        self.sk = sk
        self.v = self.Powersof2(self.he.gadget_matrix(self.n+1), sk)

    def PublicKeyGen(self):
        B = np.array([
            [secrets.randbelow(self.q) for _ in range(self.n)] for _ in range(self.m)
        ], dtype=object )
        e = np.array(
            [self.chi() for _ in range(self.m)]
         ,dtype=object ).reshape(self.m, 1)

        self.e = e

        # Recover t from sk
        t = np.array(
            [self.q -i for i in self.sk[1:]]).reshape(self.n,1)

        b = (B @ t + e) % self.q

        A = np.hstack((b,B))
        self.pk = A

    def Enc(self, msg):
        # Random matrix R (Nxm)
        R = np.array([
            [secrets.randbelow(2) for _ in range(self.m)]
            for _ in range(self.N)
        ], dtype=object)
        bitdecomp = self.he.BitDecomp(R@self.pk)
        I_N = np.identity(self.N, dtype=object)
        m_timesI = msg * I_N
        c = self.he.Flatten(m_timesI + bitdecomp)
        return c

    def dec_gsw(self, c):
        i = self.ell - 1
        c_i = c[i, :]
        x_i = int(np.inner(c_i, self.v.reshape(-1))) % self.q
        return round(x_i/self.v[i, 0])

    def eval_circuit(self):
        he = Gadget(self.n, self.N, self.ell, self.q)
        gates = parse_circuit(self.circuit_path, [ self.Enc(1) for _ in range(0,8)])
        state = {}

        for gate in gates:
            state = gate.apply(state,he)
        return state[len(gates)]


if __name__ == '__main__':

    er = error_analysis(24,1,None)
    # we test all three orders several times, and then we check how do they look wrt each other on average

    #we run a loop tracking the files in the dir, then we take  a loop for running the analysis on each of
    # these files, compute the average, and then lastly compare.
    output_file = open('outputs.txt', 'w')
    averages = {}
    for file in os.listdir(CIRCUIT_DIR):
        file_name = file.split(".")[0]
        if((file_name.startswith("ba")) or
                (file_name.startswith("l")) or
                (file_name.startswith("r"))):
            er.circuit_path = os.path.join(CIRCUIT_DIR, file)
            output_file.write(f'{file_name}\n')
            final_error = 0
            for i in range(number_of_trials):
                result = (er.eval_circuit())

                final_error += int(np.max((result @ er.v -er.v))%er.q)

            errror_str = f'final error is {final_error}'
            output_file.write(errror_str + "\n")
    output_file.close()
