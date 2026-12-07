"""Binary heap numbering: root 1, children 2*n and 2*n+1."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    lengths: tuple
    root_end: int = 4
    branch_end: int = 8

    def __post_init__(self):
        if not 1 < self.root_end < self.branch_end < len(self.lengths):
            raise ValueError('Require 2 <= root_end < branch_end < number of levels')
        for k, length in enumerate(self.lengths):
            if length < 2 ** self.depth(k):
                raise ValueError(f'Level {k + 1} too short for its spatial partition')

    def depth(self, k):
        return int(k >= self.root_end) + int(k >= self.branch_end)

    def levels(self, node):
        if not 1 <= node <= 7:
            raise ValueError('Expected node 1..7')
        return [k for k in range(len(self.lengths)) if self.depth(k) == node.bit_length()-1]

    def span(self, node, length):
        count = 1 << (node.bit_length()-1)
        i = node - count
        return i * length // count, (i + 1) * length // count

    def ancestor(self, node, k):
        return node >> (node.bit_length()-1-self.depth(k))

    def width(self, node, k):
        start, end = self.span(node, self.lengths[k])
        return end-start
