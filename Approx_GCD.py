import secrets
import numpy as np
from itertools import product

n = 128
def get_big_odd(bitsize):
    tmp = secrets.randbits(bitsize)
    if tmp % 2 == 1:
        return tmp
    return get_big_odd(bitsize)

def choose_rand_big(bitsize):
    return secrets.randbits(bitsize)

def choose_small_int(small_bitsize):
    return secrets.randbits(small_bitsize)

def choose_rand_subset_of_s():
    return format(secrets.randbits(128), '0128b')

def keygen():
    p = get_big_odd(256)
    y = []
    for i in range(n):
        r_i = choose_small_int(12)
        q_i = choose_rand_big(128)
        y_i = p * q_i + 2 * r_i
        y.append(y_i)
    return y, p

def encrypt(m, public_key):
    subset = choose_rand_subset_of_s()
    sum = 0
    for (i, bit) in enumerate(subset):
        if bit == '1':
            sum += public_key[i]
    return m + sum

def decrypt(m, p):
    return (m % p) % 2

def add_ciphers(c1, c2):
    return c1 + c2

def multiply_ciphers(c1, c2):
    return c1 * c2

class Bob:
    def __init__(self, y1, y2, y3):
        self.y1 = not y1
        self.y2 = not y2
        self.y3 = not y3
        self.cx1 = None
        self.cx2 = None
        self.cx3 = None
        self.pk = None

    def receive(self, c1, c2, c3, pk):
        self.cx1 = c1
        self.cx2 = c2
        self.cx3 = c3
        self.pk = pk

    def evaluate(self):
        cy1 = encrypt(self.y1, self.pk)
        cy2 = encrypt(self.y2, self.pk)
        cy3 = encrypt(self.y3, self.pk)

        xor1 = add_ciphers(self.cx1, cy1)
        and1 = multiply_ciphers(self.cx1, cy1)
        or1 = add_ciphers(xor1, and1)

        xor2 = add_ciphers(self.cx2, cy2)
        and2 = multiply_ciphers(self.cx2, cy2)
        or2 = add_ciphers(xor2, and2)

        xor3 = add_ciphers(self.cx3, cy3)
        and3 = multiply_ciphers(self.cx3, cy3)
        or3 = add_ciphers(xor3, and3)

        and12 = multiply_ciphers(or1, or2)
        return multiply_ciphers(and12, or3)

class Alice:

    def __init__(self, x_0, x_1, x_2):
        self.x_0 = x_0
        self.x_1 = x_1
        self.x_2 = x_2
        self.pk, self.sk = keygen()

    def send_Bob(self):
        return encrypt(self.x_0, self.pk), encrypt(self.x_1, self.pk), encrypt(self.x_2, self.pk), self.pk

    def get_result_Bob(self, c):
        return decrypt(c, self.sk)

if __name__ == '__main__':
    truth_table = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1]
    ])

    for i, (x_0, x_1, x_2) in enumerate(product((0, 1), repeat=3)):
        for j, (y_0, y_1, y_2) in enumerate(product((0, 1), repeat=3)):
            bob = Bob(y_0, y_1, y_2)
            alice = Alice(x_0, x_1, x_2)
            bob.receive(*alice.send_Bob())
            assert alice.get_result_Bob(bob.evaluate()) == truth_table[i][j]
    print("Hurrai")

