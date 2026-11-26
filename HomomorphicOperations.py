import numpy as np

class HomomorphicOperations:
    def __init__(self, n, N, ell, q):
        self.n = n
        self.N = N
        self.ell = ell
        self.q = q

    def gadget_vec(self):
        # g = [1, 2, 2^2, ...., 2^\ell]
        return np.array([2 ** j for j in range(self.ell)], dtype=np.uint64).reshape(self.ell, 1)

    def gadget_matrix(self, k):
        identity_k = np.identity(k, dtype=np.uint64)
        g = self.gadget_vec()
        return np.kron(identity_k, g)

    def Powersof2(self, G, a):
        return (G @ a) % self.q

    def BitDecompInv(self, G, bitrep):
        return (bitrep @ G) % self.q

    def BitDecomp(self, a):
        if np.ndim(a) == 2:
            result = []
            for row in a:
                result.append(self.BitDecomp(row))
            return np.array(result, dtype=np.uint64)
        bitrep = []
        for elem in a:
            bits = [int(b) for b in format(int(elem % self.q), f'0{self.ell}b')]
            bitrep.extend(bits[::-1])
        return np.array(bitrep, dtype=np.uint64)

    def Flatten(self, vec):
        bitDecompInv = self.BitDecompInv(self.gadget_matrix(self.n + 1), vec)
        result = self.BitDecomp(bitDecompInv)
        return result

    def Mul(self, c1, c2):
        return self.Flatten(c1 @ c2)

    def MulC(self, con, c):
        I_N = np.identity(self.N, dtype=np.uint64)
        return self.Flatten((con @ I_N) @ c)

    def Add(self, c1, c2):
        return self.Flatten(c1 + c2)