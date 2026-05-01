"""Command-line entry point for the SI 507 stock network project."""

from __future__ import annotations

from dataclasses import dataclass

from analysis import (
    get_related_stocks,
    get_top_correlated_pairs,
    rank_stocks_by_degree,
    summarize_graph,
)
from data import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    DEFAULT_TICKERS,
    MarketDataConfig,
    build_correlation_matrix,
    compute_daily_returns,
    get_price_data,
    normalize_tickers,
)
from graph import build_stock_graph
from visualization import export_graph_visualization


DEFAULT_THRESHOLD = 0.7


@dataclass
class AppState:
    config: MarketDataConfig
    threshold: float = DEFAULT_THRESHOLD
    prices_source: str = "unknown"
    correlation_matrix: object | None = None
    graph: object | None = None


def build_project_data(
    config: MarketDataConfig,
    threshold: float,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> tuple:
    """Load prices, returns, correlation matrix, and graph for the CLI."""
    prices, source = get_price_data(config, use_cache=use_cache, refresh_cache=refresh_cache)
    returns = compute_daily_returns(prices)
    correlation_matrix = build_correlation_matrix(returns)
    graph = build_stock_graph(correlation_matrix, threshold=threshold)
    return prices, returns, correlation_matrix, graph, source


def create_default_state() -> AppState:
    return AppState(
        config=MarketDataConfig(
            tickers=DEFAULT_TICKERS,
            start_date=DEFAULT_START_DATE,
            end_date=DEFAULT_END_DATE,
        )
    )


def print_header() -> None:
    print("\n" + "=" * 56)
    print("Stock Correlation Network")
    print("Course practice project. Not investment advice.")
    print("=" * 56)


def print_status(state: AppState) -> None:
    print("\nCurrent settings")
    print(f"- Tickers: {len(state.config.tickers)}")
    print(f"- Date range: {state.config.start_date} to {state.config.end_date}")
    print(f"- Correlation threshold: {state.threshold:.2f}")
    print(f"- Data source on last load: {state.prices_source}")


def print_menu() -> None:
    print("\nChoose an option:")
    print("1. View network summary")
    print("2. Search for related stocks")
    print("3. Show strongest correlated pairs")
    print("4. Find a path between two stocks")
    print("5. Rank stocks by connectivity")
    print("6. Export graph visualization")
    print("7. Update threshold")
    print("8. Update ticker list")
    print("9. Reload data from Yahoo Finance")
    print("0. Exit")


def reload_state(state: AppState, refresh_cache: bool = False) -> None:
    """Refresh all derived project data in-place."""
    _, _, correlation_matrix, graph, source = build_project_data(
        config=state.config,
        threshold=state.threshold,
        use_cache=True,
        refresh_cache=refresh_cache,
    )
    state.correlation_matrix = correlation_matrix
    state.graph = graph
    state.prices_source = source


def show_summary(state: AppState) -> None:
    summary = summarize_graph(state.graph)
    print("\nNetwork summary")
    print(f"- Stocks in network: {summary['node_count']}")
    print(f"- Edges in network: {summary['edge_count']}")
    print(f"- Average degree: {summary['average_degree']}")
    strongest_edge = summary["strongest_edge"]
    if strongest_edge:
        source, target, weight = strongest_edge
        print(f"- Strongest edge: {source} <-> {target} ({weight:.3f})")
    if summary["isolated_nodes"]:
        print("- Isolated stocks:", ", ".join(summary["isolated_nodes"]))
    else:
        print("- Isolated stocks: none")


def show_related_stocks(state: AppState) -> None:
    ticker = input("Enter a stock ticker: ").strip().upper()
    if not state.graph.has_node(ticker):
        print(f"{ticker} is not in the dataset.")
        return

    related = get_related_stocks(state.graph, ticker)
    if not related:
        print(f"{ticker} has no graph connections at the current threshold.")
        return

    print(f"\nStocks related to {ticker}")
    for index, (neighbor, weight) in enumerate(related, start=1):
        relation = "positive" if weight >= 0 else "negative"
        print(f"{index:>2}. {neighbor:<6} correlation {weight:.3f} ({relation})")


def show_top_pairs(state: AppState) -> None:
    top_pairs = get_top_correlated_pairs(state.correlation_matrix)
    print("\nStrongest correlated pairs")
    for index, (source, target, correlation) in enumerate(top_pairs, start=1):
        print(f"{index:>2}. {source:<6} {target:<6} {correlation:.3f}")


def show_path(state: AppState) -> None:
    start = input("Start ticker: ").strip().upper()
    end = input("End ticker: ").strip().upper()
    path = state.graph.find_path(start, end)
    if path is None:
        print(f"No path found between {start} and {end}.")
        return
    print(f"Path length: {len(path) - 1}")
    print(" -> ".join(path))


def show_ranking(state: AppState) -> None:
    ranking = rank_stocks_by_degree(state.graph)
    print("\nStocks ranked by number of connections")
    for index, (ticker, degree) in enumerate(ranking, start=1):
        print(f"{index:>2}. {ticker:<6} degree {degree}")


def show_visualization(state: AppState) -> None:
    output_path = export_graph_visualization(state.graph)
    print(f"Saved graph visualization to {output_path}")


def update_threshold(state: AppState) -> None:
    raw_value = input("Enter a new threshold between 0 and 1: ").strip()
    try:
        threshold = float(raw_value)
    except ValueError:
        print("Threshold must be a number.")
        return

    if not 0 <= threshold <= 1:
        print("Threshold must be between 0 and 1.")
        return

    state.threshold = threshold
    reload_state(state, refresh_cache=False)
    print(f"Threshold updated to {state.threshold:.2f}.")


def update_ticker_list(state: AppState) -> None:
    print("Enter tickers separated by commas. Example: AAPL, MSFT, JPM, XOM")
    raw_value = input("New ticker list: ").strip()
    tickers = normalize_tickers(raw_value.split(","))
    if len(tickers) < 2:
        print("Enter at least two valid tickers.")
        return

    state.config.tickers = tickers
    reload_state(state, refresh_cache=False)
    print(f"Ticker list updated. Loaded {len(tickers)} stocks.")


def main() -> None:
    state = create_default_state()
    print_header()
    print("Loading market data. This may take a few seconds on the first run.")

    try:
        reload_state(state, refresh_cache=False)
    except Exception as exc:
        print(f"Could not initialize project data: {exc}")
        return

    while True:
        print_status(state)
        print_menu()
        choice = input("Enter your choice: ").strip()

        if choice == "1":
            show_summary(state)
        elif choice == "2":
            show_related_stocks(state)
        elif choice == "3":
            show_top_pairs(state)
        elif choice == "4":
            show_path(state)
        elif choice == "5":
            show_ranking(state)
        elif choice == "6":
            show_visualization(state)
        elif choice == "7":
            update_threshold(state)
        elif choice == "8":
            update_ticker_list(state)
        elif choice == "9":
            reload_state(state, refresh_cache=True)
            print("Data reloaded from Yahoo Finance and cache refreshed.")
        elif choice == "0":
            print("Exiting project.")
            break
        else:
            print("Invalid choice. Enter one of the listed menu numbers.")


if __name__ == "__main__":
    main()
