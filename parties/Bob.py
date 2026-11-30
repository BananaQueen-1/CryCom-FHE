from scheme.scheme import FHEScheme, ExperimentalLeveledGSW, ExperimentalBootstrappedGSW


class Bob:
    def __init__(self, scheme: FHEScheme, circuit_path, inputs):
        self.circuit_path = circuit_path
        self.scheme = scheme
        self.bob_inputs = inputs

        self.pk = None
        self.inputs = None

    def receive_public_key_and_inputs(self, pk, alice_inputs):
        self.pk = pk
        self.inputs = alice_inputs + [self.scheme.encrypt(pk, y_i) for y_i in self.bob_inputs]

    def eval_circuit(self, sk=None):
        if isinstance(self.scheme, (ExperimentalLeveledGSW, ExperimentalBootstrappedGSW)):
            #If we are running the experimental setup to analyze noise, Bob should be given the secret key
            assert sk is not None
            return self.scheme.eval(self.circuit_path, self.pk, self.inputs, sk=sk)
        return self.scheme.eval(self.circuit_path, self.pk, self.inputs)