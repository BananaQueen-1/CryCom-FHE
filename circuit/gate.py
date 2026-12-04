from abc import ABC, abstractmethod
from typing import Any, override

import numpy as np

State = dict[int, Any]

class Gate(ABC):
    """A single gate from a circuit description."""
    def __init__(self, gate_number: int):
        self.gate_number = gate_number

    @abstractmethod
    def apply(self, state: State, gadget=None) -> State:
        """Return a new state with the gate applied."""
        pass

class UnaryGate(Gate):
    def __init__(self, gate_number: int, arg):
        super().__init__(gate_number)
        self.arg = arg

    @abstractmethod
    def apply(self, state: State, gadget=None) -> State:
        """Return a new state with the gate applied."""
        pass

class Input(UnaryGate):
    @override
    def apply(self, state: State, gadget = None) -> State:
        state[self.gate_number] = self.arg
        return state

class Not(UnaryGate):
    @override
    def apply(self, state: State, gadget = None) -> State:
        a = state[self.arg]
        state[self.gate_number] = self._plain(a) if gadget is None else self._encrypted(gadget, a)
        return state

    def _plain(self, val):
        return 1 - val

    def _encrypted(self, gadget, c):
        return gadget.Flatten(np.eye(gadget.N, dtype=np.uint64) - c)

class BinaryGate(Gate):
    """A gate computing its output from the outputs of the gates arg1 and arg2."""

    def __init__(self, gate_number: int, args: list[int]):
        if len(args) != 2:
            raise ValueError(f"binary gates require two arguments, args were: {args} at gate number: {gate_number}")
        super().__init__(gate_number)
        self.arg1, self.arg2 = int(args[0]), int(args[1])

    def apply(self, state: State, gadget=None) -> State:
        a, b = state[self.arg1], state[self.arg2]
        state[self.gate_number] = self._plain(a, b) if gadget is None else self._encrypted(gadget, a, b)
        return state

    @abstractmethod
    def _plain(self, a, b):
        pass

    @abstractmethod
    def _encrypted(self, gadget, a, b):
        pass

class Add(BinaryGate):
    """
    Addition of bits, a xor b, computed as (a and not b) + (not a and b) with Not and Mul gates.
    Plain addition would give the integer a + b, which is 2 when both bits are 1, but the two terms here
    are never both 1, so their sum is always a bit. This assumes a and b are bits.
    """
    def _plain(self, a, b):
        left, right = self._terms(a, b)
        return left + right

    def _encrypted(self, gadget, a, b):
        left, right = self._terms(a, b, gadget)
        return gadget.Flatten(left + right)

    @staticmethod
    def _terms(a, b, gadget=None):
        """Evaluates a and not b, and not a and b, by applying Not and Mul gates to a scratch state."""
        state = {1: a, 2: b}
        for gate in (Not(3, 1), Not(4, 2), Mul(5, [1, 4]), Mul(6, [3, 2])):
            state = gate.apply(state, gadget)
        return state[5], state[6]


class Mul(BinaryGate):
    def _plain(self, a, b):
        return a * b

    def _encrypted(self, gadget, a, b):
        return gadget.Flatten(a @ b)


class MulC(BinaryGate):
    def _plain(self, a, b):
        return a * b

    def _encrypted(self, gadget, a, b):
        I_N = np.identity(gadget.N, dtype=np.uint64)
        return gadget.Flatten((a @ I_N) @ b)