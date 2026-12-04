import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np


class GSWSetup(ABC):
    security_param: int
    L: int
    n: int
    q: int
    N: int
    m: int
    ell: int

    @abstractmethod
    def chi(self) -> int:
        """Sample small error from error distribution chi"""

@dataclass(frozen=True)
class HaleviSetup(GSWSetup):
    security_param: int
    L: int
    n: int = field(init=False)
    ell: int = field(init=False)
    q: int = field(init=False)
    N: int = field(init=False)
    m: int = field(init=False)

    def __post_init__(self) -> None:
        n = max(self.security_param, int(4 * self.L * np.log2(self.L)))
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "ell", n)
        object.__setattr__(self, "q", 2 ** n)
        object.__setattr__(self, "N", n * (n + 1))
        object.__setattr__(self, "m", 1 + 2 * n * (2 + n))

    @override
    def chi(self):
        return secrets.randbelow(self.n)

@dataclass(frozen=True)
class LeveledInsecureSetup(GSWSetup):
    n: int = 4
    ell: int = 53
    q: int = field(init=False)
    N: int = field(init=False)
    m: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", 2 ** self.ell)
        object.__setattr__(self, "N", (self.n + 1) * self.ell)
        object.__setattr__(self, "m", 1 + 2 * self.n * (self.ell + 2))

    @override
    def chi(self) -> int:
        return secrets.randbelow(self.n)

@dataclass(frozen=True)
class BootstrappedInsecureSetup(GSWSetup):
    n: int = 4
    ell: int = 53
    q: int = field(init=False)
    N: int = field(init=False)
    m: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", 2 ** self.ell)
        object.__setattr__(self, "N", (self.n + 1) * self.ell)
        object.__setattr__(self, "m", 1 + 2 * self.n * (self.ell + 2))

    @override
    def chi(self) -> int:
        return secrets.randbelow(self.n)