"""GO ontology DAG data structure and order-ideal operations.

Convention:
- Edges parent -> child mean "parent is the more general function, child is a
  sub-function". A protein annotated with child must be annotated with every
  ancestor on the parent chain. A valid predicted label set must therefore be
  an order ideal: for every member, all its ancestors are also included.

This module provides:
- ancestor / descendant transitive closure
- order-ideal check (is_order_ideal)
- order-ideal projection (ancestor_closure, minimal upward-closed superset)
- subgraph edge extraction (for isotonic regression)
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple


class GODAG:
    """GO DAG represented as an adjacency list; nodes are GO terms (strings)."""

    def __init__(self) -> None:
        self.parents: Dict[str, List[str]] = defaultdict(list)   # child -> its ancestors (more general)
        self.children: Dict[str, List[str]] = defaultdict(list)  # parent -> its descendants
        self._anc_cache: Dict[str, Set[str]] = {}
        self._desc_cache: Dict[str, Set[str]] = {}

    @classmethod
    def from_edges(cls, edges: Iterable[Tuple[str, str]]) -> "GODAG":
        """edges: (parent, child) pairs, parent being the ancestor of child."""
        g = cls()
        for parent, child in edges:
            if parent == child:  # ignore self-loops
                continue
            g.children[parent].append(child)
            g.parents[child].append(parent)
        return g

    @property
    def nodes(self) -> Set[str]:
        return set(self.parents) | set(self.children)

    def ancestors(self, node: str) -> Set[str]:
        """All ancestors of node (excluding itself)."""
        if node in self._anc_cache:
            return self._anc_cache[node]
        seen: Set[str] = set()
        stack = [node]
        while stack:
            n = stack.pop()
            for p in self.parents.get(n, []):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        self._anc_cache[node] = seen
        return seen

    def descendants(self, node: str) -> Set[str]:
        """All descendants of node (excluding itself)."""
        if node in self._desc_cache:
            return self._desc_cache[node]
        seen: Set[str] = set()
        stack = [node]
        while stack:
            n = stack.pop()
            for c in self.children.get(n, []):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        self._desc_cache[node] = seen
        return seen

    def is_order_ideal(self, label_set: Iterable[str]) -> bool:
        """Whether label_set is an order ideal: every member's ancestors are included."""
        label_set = set(label_set)
        for node in label_set:
            for anc in self.ancestors(node):
                if anc not in label_set:
                    return False
        return True

    def ancestor_closure(self, label_set: Iterable[str]) -> Set[str]:
        """Minimal order-ideal superset: label_set union all its ancestors."""
        label_set = set(label_set)
        out = set(label_set)
        for node in label_set:
            out |= self.ancestors(node)
        return out

    def subgraph_edges(self, nodes: Iterable[str]) -> List[Tuple[str, str]]:
        """Extract (parent, child) edges within the induced subgraph on nodes."""
        nodes = set(nodes)
        edges: List[Tuple[str, str]] = []
        for child in nodes:
            for parent in self.parents.get(child, []):
                if parent in nodes:
                    edges.append((parent, child))
        return edges

    def add_term(self, node: str) -> None:
        """Register an isolated node with no edge relations."""
        if node not in self.parents and node not in self.children:
            self.parents[node] = []
            self.children[node] = []
