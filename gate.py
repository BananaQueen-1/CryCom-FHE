from abc import ABC, abstractmethod
import numpy as np

class Gate(ABC):
    """A single gate from a circuit description."""

    @abstractmethod
    def apply(self, input: dict[int, any]) -> dict[int, any]:
        """Return a new state with the gate applied."""
        pass

class Input(Gate):
    def __init__(self, gate_number: int, value, protocol=None):
        self.gate_number = gate_number
        self.value = value
        self.protocol = protocol

    def apply(self, input: dict[int, any]) -> dict[int, any]:
        input[self.gate_number] = self.value
        return input

class Add(Gate):
    def __init__(self, gate_number: int, args: list[int], protocol=None):
        if not len(args) == 2:
            raise ValueError(f"Add gates require two arguments, args were: {args} at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.protocol = protocol
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, any]) -> dict[int, any]:
        if self.protocol is None:
            input[self.gate_number] = (input[self.arg1] + input[self.arg2]) % 2
            return input
        input[self.gate_number] = self.protocol.Add(input[self.arg1], input[self.arg2])
        return input

class Mul(Gate):
    def __init__(self, gate_number: int, args: list[int], protocol=None, v=None, q=None):
        if not len(args) == 2:
            raise ValueError(f"Add with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.protocol = protocol
        self.arg2 = int(args[1])
        self.v = v
        self.q = q

    def apply(self, input: dict[int, any]) -> dict[int, any]:
        # An encryption should always be on the form Cv = uv + e mod q
        # Recall u is the message
        # Therefore Cv - uv = e
        if self.protocol is None:
            input[self.gate_number] = (input[self.arg1] * input[self.arg2]) % 2
            return input
        mul_res = self.protocol.Mul(input[self.arg1], input[self.arg2])
        #print(f'error at gate: {self.gate_number} is {np.max((mul_res @ self.v - self.v) % self.q)}')
        input[self.gate_number] = mul_res
        return input

class MulC(Gate):
    def __init__(self, gate_number: int, args: list[int], protocol=None):
        if not len(args) == 2:
            raise ValueError(f"Multiplication with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.protocol = protocol
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, any]) -> dict[int, any]:
        if self.protocol is None:
            input[self.gate_number] = (input[self.arg1] * input[self.arg2]) % 2
            return input
        input[self.gate_number] = self.protocol.MulC(input[self.arg1], input[self.arg2])
        return input