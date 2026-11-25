from scheme import FHEScheme


class Alice:
    def __init__(self, scheme: FHEScheme, x_0, x_1, x_2):
        #Here x0, x1, x2 represent the public parameters of Alice
        self.inputs = [x_0, x_1, x_2]
        self.scheme = scheme
        self.sk, self.pk = scheme.keygen()

    def send_public_key_and_inputs(self):
        inputs = [self.scheme.encrypt(self.pk, x_i) for x_i in self.inputs]
        return self.pk, inputs

    def decrypt_result(self, c):
        return self.scheme.decrypt(self.sk, c)
