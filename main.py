
import secrets

import numpy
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


    def gadget_vec(self):
        result = []
        print(self.ell)
        for j in range(self.ell):
            term = (2 ** j) % self.q
            result.append(term)
        return result
    def gadget_matrix(self,vec,k):
        identity_k = np.identity(k,dtype=object)
        print(identity_k.shape)
        g = np.array(vec).reshape(self.ell, 1)
        print(g.shape)

        return  np.kron(identity_k,g)

    def BitDecomp(self,a):
        if np.ndim(a) == 2:
            reuslt = []
            for row in a:
                reuslt.append(self.BitDecomp(row))
            return np.array(reuslt)


        bitrep = []
        for elem in a:
            bits = []
            for i in range(self.ell):
                bit = elem % 2
                elem = elem // 2
                bits.append(bit)
            bitrep.extend(bits)
        return bitrep

    def BitDecompInv(self,bitrep):

        if np.ndim(bitrep) == 2:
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
        return result

    def Powersof2(self,a):
        if np.ndim(a) == 2:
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
        return result

    def Flatten(self,vec):
        return self.BitDecomp(self.BitDecompInv(vec))


    def Setup(self,security_param, L):

        n = self.security_param
        chi = [-1,0,1]

        #we initially have q small
        q = 2**8
        while True:
            ell = int(np.floor(np.log2(q))) + 1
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
        t = [secrets.randbelow(q) for _ in range(n)]
        sk = [1]
        for i in t:
            sk.append((-i) % q)
        self.sk = sk
        self.extendedvector = self.Powersof2(sk)
        return sk

    def PublicKeyGen(self, params, sk):
        # generate B rand (mxn)  matrix
        n, q, chi, m = params
        B = np.random.randn(m, n)
        #e = np.exp(chi, m)
        #retrive t from sk
        #t = sk[1:] * (-1)
        #print(t)
        #b = B * t + e

        pass




if __name__ == '__main__':
    gsw = GSW(1,2)
    params = gsw.params
    n, q, chi, m = params
    a = [[secrets.randbelow(q) for _ in range(n)] for _ in range(m)]

    flattened = gsw.Flatten(a)


    #now we test, BitDicompInv(Flatten(a)) = BitDecompInv(a)

    assert np.array_equal(gsw.BitDecompInv(flattened),gsw.BitDecompInv(a))
    sk = gsw.SecretKeyGen(params)
    gsw.PublicKeyGen(params, sk)
    assert len(sk) == (n+1)
    assert len(gsw.extendedvector) == gsw.N
    k = n +1
    g_vec = gsw.gadget_vec()

    print(gsw.gadget_matrix(g_vec, k).shape)
    print(gsw.N)

