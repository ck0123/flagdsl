"""Abstract Rule base class. Each rule walks events/buffers/address_map."""
from abc import ABC, abstractmethod

from flagdsl.ir import Violation


class Rule(ABC):
    id: str = ""

    @abstractmethod
    def check(self, events: list, buffers: dict, address_map: dict) -> list[Violation]:
        ...
