from abc import ABC, abstractmethod
import numpy as np


def compute_error(c, v, q, mu):
    c = np.asarray(c, dtype=object)
    v = np.asarray(v, dtype=object).reshape(-1)
    q = int(q)
    mu = int(mu)

    error = (c @ v - mu * v) % q
    error = (error + q // 2) % q - q // 2

    return max(abs(e) for e in error)


class Gate(ABC):
    """A single gate from a circuit description."""

    @abstractmethod
    def apply(self, input: dict[int, any], protocol = None, sk=None, q=None, actual_value = None) -> dict[int, any]:
        """Return a new state with the gate applied."""
        pass

class Input(Gate):
    def __init__(self, gate_number: int, value):
        self.gate_number = gate_number
        self.value = value

    def apply(self, input: dict[int, any], protocol = None, sk=None, q=None, actual_value = None) -> dict[int, any]:
        input[self.gate_number] = self.value
        return input

class Add(Gate):
    def __init__(self, gate_number: int, args: list[int], v=None, q=None):
        if not len(args) == 2:
            raise ValueError(f"Add gates require two arguments, args were: {args} at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, any], protocol = None, sk=None, q=None, actual_value = None) -> dict[int, any]:
        if protocol is None:
            input[self.gate_number] = (input[self.arg1] + input[self.arg2])
            return input
        add_res = protocol.Add(input[self.arg1], input[self.arg2])
        if sk is not None:
            print(f'error at add gate: {self.gate_number} with input gates: {self.arg1}, {self.arg2} is {np.max(add_res @ sk.v - actual_value*sk.v) % q}')
        input[self.gate_number] = add_res
        return input

class Mul(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Add with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, any], protocol = None, sk=None, q=None, actual_value = None) -> dict[int, any]:
        # An encryption should always be on the form Cv = uv + e mod q
        # Recall u is the message
        # Therefore Cv - uv = e
        if protocol is None:
            input[self.gate_number] = (input[self.arg1] * input[self.arg2])
            return input
        mul_res = protocol.Mul(input[self.arg1], input[self.arg2])
        if sk is not None:
            print(f'error at mul gate: {self.gate_number} with input gates: {self.arg1}, {self.arg2} is {np.max(mul_res @ sk.v - actual_value*sk.v) % q}')
        input[self.gate_number] = mul_res
        return input

class MulC(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Multiplication with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, any], protocol = None, sk=None, q=None, actual_value = None) -> dict[int, any]:
        if protocol is None:
            input[self.gate_number] = (input[self.arg1] * input[self.arg2])
            return input
        input[self.gate_number] = protocol.MulC(input[self.arg1], input[self.arg2])
        return input