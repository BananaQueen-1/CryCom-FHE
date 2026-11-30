import os
import numpy as np
from circuit.circuit import parse_circuit, CIRCUIT_DIR
from experiment.Approx_GCD import  keygen, encrypt, decrypt, multiply_ciphers, add_ciphers
from experiment.GSW_Analysis import number_of_trials, make_file

class gcd_homomorphism:
    @staticmethod
    def scalar(c):
        return int(np.asarray(c, dtype=object).item())

    @staticmethod
    def wrap(c):
        return  np.asarray( [[int(c)]], dtype=object)

    def Add(self,c1,c2):
        return  self.wrap(add_ciphers(self.scalar(c1), self.scalar(c2)))
    def Mul(self,c1,c2):
        return self.wrap(multiply_ciphers(self.scalar(c1), self.scalar(c2)))
    def MulC(self,c, const):
        return  self.Mul(c,const)

class error_analysis:
    def __init__(self, security_param, L, circuit_path):
        self.gsw_lambda = security_param
        self.L = L
        self.circuit_path = circuit_path
        self.pk, self.sk = keygen()
        self.he = gcd_homomorphism()



        self.v = np.array([[1]], dtype=object)

        self.q = int(self.sk)



    def gcd_enc(self, msg):
        return self.he.wrap((encrypt(msg, self.pk)))
    def gcd_dec(self, c):
        return decrypt(self.he.scalar(c), self.sk)




    def eval_circuit(self):
        gates = (
            parse_circuit(self.circuit_path, [ self.gcd_enc(1) for _ in range(0,8)], self.he, self.v, self.q))
        state = {}


        for gate in gates:
            state = gate.apply(state)
        return state[len(gates)]

if __name__ == '__main__':

    er = error_analysis(24,1, CIRCUIT_DIR / "left_associative_multiplication.circuit")
    # we test all three orders several times, and then we check how do they look wrt each other on average

    #we run a loop tracking the files in the dir, then we take  a loop for running the analysis on each of
    # these files, compute the average, and then lastly compare.
    output_file = make_file()
    averages = {}
    for file in os.listdir(CIRCUIT_DIR):
        file_name = file.split(".")[0]
        if((file_name.startswith("B")) or
                (file_name.startswith("L")) or
                (file_name.startswith("R"))):
            er.circuit_path = os.path.join(CIRCUIT_DIR, file)
            output_file.write(f'{file_name}\n')
            final_error = 0
            for i in range(number_of_trials):
                result = er.eval_circuit()
                final_error += int(np.max((result @ er.v -er.v)%er.q))

            errror_str = f'final error is {final_error}'
            output_file.write(errror_str + "\n")
    output_file.close()






