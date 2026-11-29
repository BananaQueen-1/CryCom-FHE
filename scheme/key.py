from dataclasses import dataclass


"""
Utility classes for key management for both leveled and bootstrapped GSW implementations
"""
class SecretKey():
    def __init__(self, s, v):
        self.s = s
        self.v = v

class PublicKey():
    def __init__(self, A):
        self.A = A
        # Possible evaluation key ek to be used for bootstrapping, None by default
        self.ek = None

    def add_evaluation_key(self, ek):
        self.ek = ek