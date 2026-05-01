"""Streamlit interface for the SI 507 stock correlation network project."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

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


SECTOR_MAP = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "GOOGL": "Technology",
    "AMZN": "Technology",
    "META": "Technology",
    "NVDA": "Technology",
    "TSLA": "Technology",
    "JPM": "Finance",
    "BAC": "Finance",
    "GS": "Finance",
    "V": "Finance",
    "MA": "Finance",
    "JNJ": "Healthcare",
    "PFE": "Healthcare",
    "UNH": "Healthcare",
    "XOM": "Energy",
    "CVX": "Energy",
    "WMT": "Consumer",
    "DIS": "Consumer",
    "KO": "Consumer",
}

SECTOR_COLORS = {
    "Technology": "#4C78A8",
    "Finance": "#F58518",
    "Healthcare": "#54A24B",
    "Energy": "#E45756",
    "Consumer": "#72B7B2",
    "Unknown": "#999999",
}


@st.cache_data(show_spinner=False)
def load_project_data(
    tickers: tuple[str, ...],
    threshold: float,
    start_date: str,
    end_date: str,
    refresh_cache: bool,
) -> dict[str, object]:
    """Load prices, returns, correlation matrix, and graph for the app."""
    config = MarketDataConfig(
        tickers=list(tickers),
        start_date=start_date,
        end_date=end_date,
    )
    prices, source = get_price_data(config, use_cache=True, refresh_cache=refresh_cache)
    returns = compute_daily_returns(prices)
    correlation_matrix = build_correlation_matrix(returns)
    graph = build_stock_graph(correlation_matrix, threshold=threshold)
    summary = summarize_graph(graph)
    return {
        "config": config,
        "prices": prices,
        "returns": returns,
        "correlation_matrix": correlation_matrix,
        "graph": graph,
        "summary": summary,
        "source": source,
    }


def build_network_figure(graph) -> plt.Figure:
    """Build a sector-colored matplotlib figure for the stock network."""
    network = nx.Graph()
    for ticker in graph.nodes():
        network.add_node(ticker, sector=SECTOR_MAP.get(ticker, "Unknown"))
    for source, target, weight in graph.edges():
        network.add_edge(source, target, weight=weight)

    positions = nx.spring_layout(network, seed=507)
    node_colors = [
        SECTOR_COLORS.get(network.nodes[node]["sector"], SECTOR_COLORS["Unknown"])
        for node in network.nodes()
    ]
    edge_colors = [
        "#1F77B4" if data["weight"] >= 0 else "#D62728"
        for _, _, data in network.edges(data=True)
    ]
    edge_widths = [
        1.5 + abs(data["weight"]) * 2.5 for _, _, data in network.edges(data=True)
    ]

    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw_networkx_nodes(
        network,
        pos=positions,
        node_color=node_colors,
        edgecolors="#17202A",
        node_size=1400,
        ax=ax,
    )
    nx.draw_networkx_labels(network, pos=positions, font_size=10, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(
        network,
        pos=positions,
        edge_color=edge_colors,
        width=edge_widths,
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("Stock Correlation Network by Sector")
    ax.axis("off")
    return fig


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Convert a matplotlib figure to PNG bytes for download."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def threshold_comparison_table(correlation_matrix: pd.DataFrame) -> pd.DataFrame:
    """Show how network density changes under different thresholds."""
    rows = []
    for threshold in [0.7, 0.6, 0.5]:
        graph = build_stock_graph(correlation_matrix, threshold=threshold)
        summary = summarize_graph(graph)
        rows.append(
            {
                "Threshold": threshold,
                "Edges": summary["edge_count"],
                "Average Degree": summary["average_degree"],
                "Isolated Stocks": len(summary["isolated_nodes"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Stock Correlation Network", layout="wide")
    st.title("Stock Correlation Network")
    st.caption("SI 507 final project. Course practice only, not investment advice.")

    st.sidebar.header("Controls")
    ticker_text = st.sidebar.text_area(
        "Ticker list",
        value=", ".join(DEFAULT_TICKERS),
        help="Enter stock tickers separated by commas.",
    )
    threshold = st.sidebar.slider(
        "Correlation threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.70,
        step=0.05,
    )
    refresh_cache = st.sidebar.checkbox("Force fresh Yahoo Finance download", value=False)

    tickers = normalize_tickers(ticker_text.split(","))
    if len(tickers) < 2:
        st.error("Enter at least two valid stock tickers.")
        return

    try:
        data = load_project_data(
            tickers=tuple(tickers),
            threshold=threshold,
            start_date=DEFAULT_START_DATE,
            end_date=DEFAULT_END_DATE,
            refresh_cache=refresh_cache,
        )
    except Exception as exc:
        st.error(f"Could not load project data: {exc}")
        return

    graph = data["graph"]
    correlation_matrix = data["correlation_matrix"]
    summary = data["summary"]
    prices = data["prices"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Stocks", summary["node_count"])
    col2.metric("Edges", summary["edge_count"])
    col3.metric("Average Degree", summary["average_degree"])
    col4.metric("Data Source", str(data["source"]).title())

    strongest_edge = summary["strongest_edge"]
    if strongest_edge:
        source, target, weight = strongest_edge
        st.info(f"Strongest relationship: `{source}` and `{target}` with correlation `{weight:.3f}`")
    else:
        st.warning("No edges were created at the current threshold.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "Related Stocks", "Top Pairs", "Path Finder", "Visualization"]
    )

    with tab1:
        st.subheader("Network Summary")
        st.write(
            "This section shows the current network size and how the graph changes when the "
            "correlation threshold is relaxed."
        )
        st.dataframe(threshold_comparison_table(correlation_matrix), use_container_width=True)
        ranking_df = pd.DataFrame(
            rank_stocks_by_degree(graph), columns=["Ticker", "Degree"]
        )
        st.subheader("Connectivity Ranking")
        st.dataframe(ranking_df, use_container_width=True)
        st.subheader("Price Sample")
        st.dataframe(prices.tail(), use_container_width=True)

    with tab2:
        st.subheader("Related Stocks")
        selected_ticker = st.selectbox("Choose a ticker", options=graph.nodes())
        related = get_related_stocks(graph, selected_ticker)
        if not related:
            st.warning("This stock has no graph connections at the current threshold.")
        else:
            related_df = pd.DataFrame(related, columns=["Ticker", "Correlation"])
            related_df["Direction"] = related_df["Correlation"].apply(
                lambda value: "Positive" if value >= 0 else "Negative"
            )
            st.dataframe(related_df, use_container_width=True)

    with tab3:
        st.subheader("Strongest Correlated Pairs")
        pair_count = st.slider("Number of pairs", min_value=5, max_value=20, value=10, step=1)
        top_pairs = get_top_correlated_pairs(correlation_matrix, top_n=pair_count)
        top_pairs_df = pd.DataFrame(
            top_pairs, columns=["Stock 1", "Stock 2", "Correlation"]
        )
        st.dataframe(top_pairs_df, use_container_width=True)
        st.download_button(
            "Download top pairs as CSV",
            top_pairs_df.to_csv(index=False).encode("utf-8"),
            file_name="top_correlated_pairs.csv",
            mime="text/csv",
        )

    with tab4:
        st.subheader("Path Finder")
        path_col1, path_col2 = st.columns(2)
        start_ticker = path_col1.selectbox("Start ticker", options=graph.nodes(), key="path_start")
        end_ticker = path_col2.selectbox("End ticker", options=graph.nodes(), index=min(1, len(graph.nodes()) - 1), key="path_end")
        path = graph.find_path(start_ticker, end_ticker)
        if path is None:
            st.warning("No path exists between these two stocks at the current threshold.")
        else:
            st.success(f"Path length: {len(path) - 1}")
            st.code(" -> ".join(path))

    with tab5:
        st.subheader("Sector-Colored Network")
        fig = build_network_figure(graph)
        st.pyplot(fig, use_container_width=True)
        st.download_button(
            "Download network PNG",
            figure_to_png_bytes(fig),
            file_name="stock_network.png",
            mime="image/png",
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
