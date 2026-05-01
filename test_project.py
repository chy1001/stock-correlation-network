"""Standalone tests for the SI 507 stock network project."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis import (
    get_related_stocks,
    get_top_correlated_pairs,
    rank_stocks_by_degree,
    summarize_graph,
)
from data import (
    MarketDataConfig,
    compute_daily_returns,
    get_cache_path,
    load_prices_from_cache,
    normalize_tickers,
    save_prices_to_cache,
)
from graph import StockGraph, build_stock_graph


def test_normalize_tickers() -> None:
    normalized = normalize_tickers(["aapl", " AAPL ", "msft", "", "MsFt"])
    assert normalized == ["AAPL", "MSFT"]


def test_compute_daily_returns() -> None:
    prices = pd.DataFrame(
        {
            "AAA": [100.0, 110.0, 121.0],
            "BBB": [50.0, 55.0, 60.5],
        }
    )
    returns = compute_daily_returns(prices)
    assert returns.shape == (2, 2)
    assert round(float(returns.iloc[0]["AAA"]), 3) == 0.100
    assert round(float(returns.iloc[1]["BBB"]), 3) == 0.100


def test_cache_round_trip() -> None:
    prices = pd.DataFrame({"AAA": [100.0, 101.0], "BBB": [50.0, 51.0]})
    with TemporaryDirectory() as temp_dir:
        config = MarketDataConfig(
            tickers=["AAA", "BBB"],
            start_date="2024-01-01",
            end_date="2024-01-10",
            cache_dir=Path(temp_dir),
        )
        cache_path = save_prices_to_cache(prices, config)
        loaded = load_prices_from_cache(config)

        assert cache_path == get_cache_path(config)
        assert loaded is not None
        assert list(loaded.columns) == ["AAA", "BBB"]
        assert loaded.shape == (2, 2)


def test_stock_graph_basics() -> None:
    graph = StockGraph()
    graph.add_edge("A", "B", 0.8)
    graph.add_edge("B", "C", -0.7)
    graph.add_node("D")

    assert graph.has_node("A") is True
    assert graph.degree("B") == 2
    assert graph.find_path("A", "C") == ["A", "B", "C"]
    assert graph.find_path("A", "D") is None
    assert graph.find_path("A", "A") == ["A"]
    assert len(graph.edges()) == 2


def test_build_stock_graph_and_analysis() -> None:
    correlation_matrix = pd.DataFrame(
        [
            [1.0, 0.9, 0.2],
            [0.9, 1.0, -0.8],
            [0.2, -0.8, 1.0],
        ],
        columns=["AAA", "BBB", "CCC"],
        index=["AAA", "BBB", "CCC"],
    )

    graph = build_stock_graph(correlation_matrix, threshold=0.7)
    related = get_related_stocks(graph, "BBB")
    top_pair = get_top_correlated_pairs(correlation_matrix, top_n=1)[0]
    ranking = rank_stocks_by_degree(graph)
    summary = summarize_graph(graph)

    assert len(graph.edges()) == 2
    assert related[0][0] == "AAA"
    assert top_pair[:2] == ("AAA", "BBB")
    assert ranking[0] == ("BBB", 2)
    assert summary["node_count"] == 3
    assert summary["edge_count"] == 2
    assert summary["strongest_edge"][:2] == ("AAA", "BBB")


def test_high_threshold_produces_no_edges() -> None:
    correlation_matrix = pd.DataFrame(
        [
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ],
        columns=["AAA", "BBB", "CCC"],
        index=["AAA", "BBB", "CCC"],
    )

    graph = build_stock_graph(correlation_matrix, threshold=0.95)
    summary = summarize_graph(graph)

    assert len(graph.edges()) == 0
    assert summary["edge_count"] == 0
    assert summary["isolated_nodes"] == ["AAA", "BBB", "CCC"]


def test_invalid_ticker_and_empty_neighbors() -> None:
    graph = StockGraph()
    graph.add_node("AAA")

    assert graph.has_node("ZZZ") is False
    assert get_related_stocks(graph, "ZZZ") == []
    assert rank_stocks_by_degree(graph) == [("AAA", 0)]


def run_all_tests() -> None:
    test_normalize_tickers()
    test_compute_daily_returns()
    test_cache_round_trip()
    test_stock_graph_basics()
    test_build_stock_graph_and_analysis()
    test_high_threshold_produces_no_edges()
    test_invalid_ticker_and_empty_neighbors()
    print("All standalone tests passed.")


if __name__ == "__main__":
    run_all_tests()
