from abc import ABC, abstractmethod
from typing import Any

import numpy as np

State = dict[int, Any]

class Gate(ABC):
    """A single gate from a circuit description."""
    def __init__(self, gate_number: int):
        self.gate_number = gate_number

    @abstractmethod
    def apply(self, state: State, protocol = None) -> State:
        """Return a new state with the gate applied."""
        pass

class Input(Gate):
    def __init__(self, gate_number: int, value):
        self.gate_number = gate_number
        self.value = value

    def apply(self, state: State, protocol = None) -> State:
        state[self.gate_number] = self.value
        return state

class BinaryGate(Gate):
    """A gate computing its output from the outputs of the gates arg1 and arg2."""

    def __init__(self, gate_number: int, args: list[int]):
        if len(args) != 2:
            raise ValueError(f"binary gates require two arguments, args were: {args} at gate number: {gate_number}")
        super().__init__(gate_number)
        self.arg1, self.arg2 = int(args[0]), int(args[1])

    def apply(self, state: State, protocol=None) -> State:
        a, b = state[self.arg1], state[self.arg2]
        state[self.gate_number] = self._plain(a, b) if protocol is None else self._encrypted(protocol, a, b)
        return state

    @abstractmethod
    def _plain(self, a, b): ...

    @abstractmethod
    def _encrypted(self, protocol, a, b): ...

class Add(BinaryGate):
    def _plain(self, a, b):
        return a + b

    def _encrypted(self, protocol, a, b):
        return protocol.Add(a, b)


class Mul(BinaryGate):
    def _plain(self, a, b):
        return a * b

    def _encrypted(self, protocol, a, b):
        return protocol.Mul(a, b)


class MulC(BinaryGate):
    def _plain(self, a, b):
        return a * b

    def _encrypted(self, protocol, a, b):
        return protocol.MulC(a, b)