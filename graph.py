"""Graph construction and traversal utilities for stock relationships."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class StockGraph:
    adjacency: dict[str, dict[str, float]] = field(default_factory=dict)

    def add_node(self, ticker: str) -> None:
        self.adjacency.setdefault(ticker, {})

    def add_edge(self, source: str, target: str, weight: float) -> None:
        self.add_node(source)
        self.add_node(target)
        self.adjacency[source][target] = weight
        self.adjacency[target][source] = weight

    def neighbors(self, ticker: str) -> dict[str, float]:
        return self.adjacency.get(ticker, {})

    def degree(self, ticker: str) -> int:
        return len(self.neighbors(ticker))

    def nodes(self) -> list[str]:
        return sorted(self.adjacency.keys())

    def edges(self) -> list[tuple[str, str, float]]:
        edge_list: list[tuple[str, str, float]] = []
        seen: set[tuple[str, str]] = set()
        for source, neighbors in self.adjacency.items():
            for target, weight in neighbors.items():
                key = tuple(sorted((source, target)))
                if key not in seen:
                    seen.add(key)
                    edge_list.append((source, target, weight))
        return sorted(edge_list, key=lambda item: abs(item[2]), reverse=True)

    def has_node(self, ticker: str) -> bool:
        return ticker in self.adjacency

    def find_path(self, start: str, end: str) -> list[str] | None:
        """Return one shortest unweighted path between two stocks."""
        if start not in self.adjacency or end not in self.adjacency:
            return None
        if start == end:
            return [start]

        queue: deque[tuple[str, list[str]]] = deque([(start, [start])])
        visited = {start}

        while queue:
            current, path = queue.popleft()
            for neighbor in self.adjacency[current]:
                if neighbor == end:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None


def build_stock_graph(
    correlation_matrix: pd.DataFrame,
    threshold: float = 0.7,
    use_absolute_value: bool = True,
) -> StockGraph:
    """Build a graph from stock correlations above the given threshold."""
    graph = StockGraph()
    tickers = list(correlation_matrix.columns)

    for ticker in tickers:
        graph.add_node(ticker)

    for i, source in enumerate(tickers):
        for target in tickers[i + 1 :]:
            correlation = float(correlation_matrix.loc[source, target])
            score = abs(correlation) if use_absolute_value else correlation
            if score >= threshold:
                graph.add_edge(source, target, correlation)

    return graph
