
import secrets
from traceback import print_tb

import  numpy as np
from numpy.ma.core import identity


class GSW:
    def __init__(self, security_param, L):
        self.security_param= security_param
        self.L = L

        #Setup -> params, ell, N
        self.params = self.Setup(security_param,L)
        self.n, self.q, self.chi, self.m = self.params


        # Construct gadget matrix G
        self.g = self.gadget_vec()
        self.G = self.gadget_matrix(self.g, self.k)


        ############Keys############
        self.sk = None
        self.pk = None
        self.extendedvector = None

    # Gadget Vector g
    def gadget_vec(self):
       """"result = []
        for j in range(self.ell):
            term = (2 ** j) % self.q
            result.append(term)
        return result"""
       return np.array([2**j for j in range(self.ell)], dtype=object).reshape(self.ell, 1)


    def gadget_matrix(self,vec,k):
        identity_k = np.identity(k,dtype=object)

        g = self.gadget_vec()

        return  np.kron(identity_k,g)

    def BitDecomp(self,a):
        if np.ndim(a) == 2:
            reuslt = []
            for row in a:
                reuslt.append(self.BitDecomp(row))
            return np.array(reuslt, dtype=object)


        bitrep = []
        for elem in a:
            bits = []
            for i in range(self.ell):
                bit = elem % 2
                elem = elem // 2
                bits.append(bit)
            bitrep.extend(bits)
        return np.array(bitrep, dtype=object)


    def BitDecompInv(self,bitrep):
        """if np.ndim(bitrep) == 2:
            result = []
            for row in bitrep:
                originalrow = self.BitDecompInv(row)
                result.append(originalrow)
            return np.array(result)

        result = []
        for i in range(0, len(bitrep), self.ell):
            ith_elem = bitrep[i:i + self.ell]
            temp = 0
            # we want to recover each original element
            for j in range(len(ith_elem)):
                term = ith_elem[j] * (2 ** j)
                temp += term
            result.append(temp % self.q)
        return result  """

        return  (bitrep @ self.G) % self.q


    def Powersof2(self,a):
        """if np.ndim(a) == 2:
            result = []
            for row in a:
                result.append(self.Powersof2(row))
            return np.array(result)
        result = []
        for i in a:
            for j in range(self.ell):
                term = (i * 2 ** j) % self.q
                result.append(term)
        print(result)
        return result    """
        return (self.G @ a) % self.q

    def Flatten(self,vec):
        return self.BitDecomp(self.BitDecompInv(vec))


    def Setup(self,security_param, L):

        n = security_param
        chi = [-1,0,1]

        #we initially have q small
        q = 2**8
        while True:
            ell = q.bit_length()
            N= (n+1) * ell
            m = n* ell

            #make error bound B0
            B0= m

            #check  correctness wrt L
            if (N+1)**L * B0 <= q // 8:
                break

            #else we increase q
            q *=2
        self.ell = ell
        self.k = n+1
        self.N = self.k * ell
        return (n,q,chi,m)



    def SecretKeyGen(self,params):
        #samplw t from Z_q^n
        n,q,chi,m = params
        t = np.array([secrets.randbelow(q) for _ in range(n)], dtype=object)
        sk = [1]
        for i in t:
            sk.append((-i) % q)
        sk = np.array(sk,dtype=object).reshape(n+1,1)
        self.sk = sk

        self.extendedvector = self.Powersof2(sk)
        return sk


    def PublicKeyGen(self, params, sk):
        n, q, chi, m = params

        B = np.array([
            [secrets.randbelow(q) for _ in range(n)] for _ in range(m)
        ], dtype=object )

        e = np.array(
            [secrets.choice(chi) for _ in range(m)]
         ,dtype=object ).reshape(m, 1)

        self.e = e

        # Recover t from sk
        t = np.array(
            [(-i) % q for i in sk[1:]] ).reshape(n,1)

        b = (B @ t +e) % q

        A = np.hstack((b,B))
        self.pk = A

        print("B:", B.shape)  # (m, n)
        print("t:", t.shape)  # (n, 1)
        print("e:", e.shape)  # (m, 1)
        print("b:", b.shape)  # (m, 1)
        print("A:", A.shape)  # (m, n+1)
        return A

    def Enc(self, params, pk, msg):
        # Random matrix R (Nxm)
        R = np.array([
            [secrets.randbelow(q) for _ in range(self.m)] for _ in range(self.N)
        ], dtype=object)
        print(R.shape)
        print(pk.shape)
        bitdecomp = self.BitDecomp(R@pk)
        I_N = np.identity(self.N, dtype=object)
        m_timesI = msg * I_N
        c = self.Flatten(m_timesI + bitdecomp)
        return c

if __name__ == '__main__':
    gsw = GSW(2,2)
    params = gsw.params
    n, q, chi, m = params
    a = [[secrets.randbelow(q) for _ in range(gsw.N)] for _ in range(m)]
    flattened = gsw.Flatten(a)


    #now we test, BitDecompInv(Flatten(a)) = BitDecompInv(a)
    assert np.array_equal(gsw.BitDecompInv(flattened),gsw.BitDecompInv(a))

    sk = gsw.SecretKeyGen(params)

    #now we test, extendedvector = G @ sk
    assert np.array_equal(gsw.extendedvector, (gsw.G @ sk) % q )

    #now we test, sk has n+1 entries
    assert len(sk) == (n+1)


    #now we test, extendedvector has N entries
    assert len(gsw.extendedvector) == gsw.N

    #now we test, Powersof2(sk) = [sk_i * 2**j mod q], for each i and j = 0,...,ell-1
    expected = [
        (i * 2 ** j) % q
        for i in sk
        for j in range(gsw.ell)
    ]

    assert np.array_equal(gsw.Powersof2(sk), expected)
    k = n +1
    g_vec = gsw.gadget_vec()



    pk = gsw.PublicKeyGen(params, sk)
    assert np.array_equal((pk @ sk) %q, (gsw.e)%q)

    # now we test enctryption
    for msg in [0, 1]:
        C = gsw.Enc(params, pk, msg)

        assert C.shape == (gsw.N, gsw.N)
        assert np.all((C == 0) | (C == 1))








