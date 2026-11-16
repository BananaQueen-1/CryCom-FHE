from abc import ABC, abstractmethod

class Gate(ABC):
    """A single gate from a circuit description."""

    @abstractmethod
    def apply(self, input: dict[int, int]) -> dict[int, int]:
        """Return a new state with the gate applied."""
        pass


#TODO below implementations of apply are just for testing purposes, need to make actual homomorphic operations
class Input(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 1:
            raise ValueError(f"Input gates require one argument, args were: {args} at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg = int(args[0])

    def apply(self, input: dict[int, int]) -> dict[int, int]:
        return input | {self.gate_number: self.arg}

class Add(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Add gates require two arguments, args were: {args} at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, int]) -> dict[int, int]:
        return input | {self.gate_number: (input[self.arg1] + input[self.arg2]) % 2}


class AddC(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Add with constant gates require two arguments, args were: {args} at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, int]) -> dict[int, int]:
        return input | {self.gate_number: (input[self.arg1] + input[self.arg2]) % 2}

class Mul(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Add with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, int]) -> dict[int, int]:
        return input | {self.gate_number: (input[self.arg1] * input[self.arg2]) % 2}

class MulC(Gate):
    def __init__(self, gate_number: int, args: list[int]):
        if not len(args) == 2:
            raise ValueError(f"Multiplication with constant gates require two arguments, args were: {args} at at gate number: {gate_number}")
        self.gate_number = gate_number
        self.arg1 = int(args[0])
        self.arg2 = int(args[1])

    def apply(self, input: dict[int, int]) -> dict[int, int]:
        return input | {self.gate_number: (input[self.arg1] * input[self.arg2]) % 2}