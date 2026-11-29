from scheme.scheme import FHEScheme


class Alice:
    def __init__(self, scheme: FHEScheme, inputs):
        self.inputs = inputs
        self.scheme = scheme
        self.sk, self.pk = scheme.keygen()

    def send_public_key_and_inputs(self):
        encrypted_inpputs = [self.scheme.encrypt(self.pk, x_i) for x_i in self.inputs]
        return self.pk, encrypted_inpputs

    def decrypt_result(self, c):
        return self.scheme.decrypt(self.sk, c)
