from scheme import FHEScheme


class Bob:
    def __init__(self, scheme: FHEScheme, circuit_path, y_0, y_1, y_2):
        self.circuit_path = circuit_path
        self.scheme = scheme
        self.bob_inputs = [1 - y_0, 1 - y_1, 1 - y_2]

        self.pk = None
        self.inputs = None

    def receive_public_key_and_inputs(self, pk, alice_inputs):
        self.pk = pk
        self.inputs = alice_inputs + [self.scheme.encrypt(pk, y_i) for y_i in self.bob_inputs]

    def eval_circuit(self):
        return self.scheme.eval(self.circuit_path, self.pk, self.inputs)