"""Analysis helpers for the stock network project."""

from __future__ import annotations

from typing import Any

import pandas as pd

from graph import StockGraph


def get_related_stocks(graph: StockGraph, ticker: str) -> list[tuple[str, float]]:
    """Return adjacent stocks sorted by strongest correlation first."""
    neighbors = graph.neighbors(ticker.upper())
    return sorted(neighbors.items(), key=lambda item: abs(item[1]), reverse=True)


def get_top_correlated_pairs(
    correlation_matrix: pd.DataFrame,
    top_n: int = 10,
) -> list[tuple[str, str, float]]:
    """Return the strongest unique correlation pairs."""
    pairs: list[tuple[str, str, float]] = []
    tickers = list(correlation_matrix.columns)

    for i, source in enumerate(tickers):
        for target in tickers[i + 1 :]:
            correlation = float(correlation_matrix.loc[source, target])
            pairs.append((source, target, correlation))

    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    return pairs[:top_n]


def rank_stocks_by_degree(graph: StockGraph) -> list[tuple[str, int]]:
    """Rank stocks by number of direct connections in the graph."""
    ranking = [(ticker, graph.degree(ticker)) for ticker in graph.nodes()]
    ranking.sort(key=lambda item: (-item[1], item[0]))
    return ranking


def summarize_graph(graph: StockGraph) -> dict[str, Any]:
    """Return lightweight summary statistics for the network."""
    node_count = len(graph.nodes())
    edge_count = len(graph.edges())
    isolated_nodes = [ticker for ticker in graph.nodes() if graph.degree(ticker) == 0]
    average_degree = 0 if node_count == 0 else round((2 * edge_count) / node_count, 2)
    strongest_edge = graph.edges()[0] if edge_count else None
    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "average_degree": average_degree,
        "isolated_nodes": isolated_nodes,
        "strongest_edge": strongest_edge,
    }
