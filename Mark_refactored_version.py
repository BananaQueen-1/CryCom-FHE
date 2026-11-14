import random
import secrets
import numpy as np

class GSW:
    #Here GSW is basically just Alice for the experimental setup we should derive later.
    def __init__(self, security_param, L):
        self.gsw_lambda = security_param
        self.L = L

        #Parameters that should be configured in setup
        self.n = None
        self.q = None
        self.N = None
        self.m = None
        self.chi = None

        self.setup()
        self.ell = self.n
        self.g = self.gadget_vec()
        self.G = self.gadget_matrix(self.n)
        self.print_security_param()

        #Key generation
        self.sk = None
        self.v = None
        self.A = None

        self.SecretKeyGen()
        self.PublicKeyGen()


    def gadget_vec(self):
        #g = [1, 2, 2^2, ...., 2^\ell]
        return np.array([2 ** j for j in range(self.ell)], dtype=object).reshape(self.ell, 1)

    def gadget_matrix(self, k):
        identity_k = np.identity(k,dtype=object)
        g = self.gadget_vec()
        return  np.kron(identity_k,g)

    def Powersof2(self,G, a):
        return (G @ a) % self.q

    def setup(self):
        #Let L be the multiplicative depth of the circuit
        #I suggest, that we just pick the parameters according to the calculation where we know it works.
        #Select the security parameters in relation to Shai Halevi, and the derivation that we do
        #TODO does rounding matter for n
        self.n = max(self.gsw_lambda, int(4*self.L*np.log2(self.L)))
        #q= 2^n^epsilon (epsilon < 1) for simplicity in insecure version epsilon = 1
        self.q = 2**self.n
        #N = n * log(q)
        self.N = self.n * (self.n+1)
        #m in Shai Halevi
        self.m = 1 + 2*self.n*(2 + self.n)
        #Define chi, such that it is bounded by n
        self.chi = lambda: random.randint(0, self.n)

    def print_security_param(self):
        print("n: ", self.n)
        print("q: ", self.q)
        print("N: ", self.N)
        print("m: ", self.m)

    def BitDecompInv(self,G, bitrep):
        #It seems that this is the correct implementation wise.
        #something here is not right.

        return  (bitrep @ G) % self.q

    def BitDecomp(self,a):
        if np.ndim(a) == 2:
            result = []
            for row in a:
                result.append(self.BitDecomp(row))
            print(np.shape(result))
            return np.array(result, dtype=object)

        bitrep = []
        for elem in a:
            bits = [int(b) for b in format(int(elem % self.q), f'0{self.n}b')]
            #They come in the wrong order here, so revert
            bitrep.extend(bits[::-1])
        return np.array(bitrep, dtype=object)

    def Flatten(self,vec):
        bitDecompInv = self.BitDecompInv(self.gadget_matrix(self.n+1), vec)
        print(np.shape(bitDecompInv))
        result = self.BitDecomp(bitDecompInv)
        return result

    def test_vec(self):
        return np.array([self.chi() for _ in range(self.n)])

    def SecretKeyGen(self):
        #sample t from Z_q^n
        t = np.array([secrets.randbelow(self.q) for _ in range(self.n)], dtype=object)
        print("shape of t: ", np.shape(t))
        sk = [1]
        for i in t:
            sk.append(self.q - i) #This should be minus in mod q representation
        sk = np.array(sk,dtype=object).reshape(self.n+1,1)
        self.sk = sk
        self.v = self.Powersof2(self.gadget_matrix(self.n+1), sk)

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
        bitdecomp = self.BitDecomp(R@self.pk)
        I_N = np.identity(self.N, dtype=object)
        m_timesI = msg * I_N
        c = self.Flatten(m_timesI + bitdecomp)
        return c

    def dec(self, c):
        i = self.ell - 1
        c_i = c[i, :]
        x_i = int(np.inner(c_i, self.v.reshape(-1))) % self.q
        #Remember that this is regev encryption like, so we look at where x_i fits within the interval of q.
        return int(self.q // 4 <= x_i < 3 * self.q // 4)

if __name__ == '__main__':
    print("Running Clean")
    #Running a test on small inputs to determine correctness.
    gsw = GSW(16,1)
    a = gsw.test_vec()
    #Doing BitDecomp and then inverse should do nothing
    print("Doing BitDecomp and then inverse should do nothing \n", gsw.BitDecompInv(gsw.G,gsw.BitDecomp(a)), a)
    c = gsw.Enc(1)
    #Nice, this seems to be working.
    print("The cipher text:", np.shape(c))
    print(gsw.dec(c))

