"""Visualization helpers for the stock correlation network."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from graph import StockGraph


DEFAULT_VISUALIZATION_PATH = Path("outputs") / "stock_network.png"


def export_graph_visualization(
    graph: StockGraph,
    output_path: Path = DEFAULT_VISUALIZATION_PATH,
) -> Path:
    """Render the stock graph to a PNG image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    network = nx.Graph()
    for ticker in graph.nodes():
        network.add_node(ticker)
    for source, target, weight in graph.edges():
        network.add_edge(source, target, weight=weight)

    plt.figure(figsize=(12, 8))
    if network.number_of_edges() == 0:
        positions = nx.circular_layout(network)
        nx.draw_networkx(
            network,
            pos=positions,
            node_color="#5DADE2",
            edge_color="#BFC9CA",
            font_size=10,
            node_size=1200,
        )
    else:
        positions = nx.spring_layout(network, seed=507)
        edge_colors = [
            "#1F77B4" if data["weight"] >= 0 else "#D62728"
            for _, _, data in network.edges(data=True)
        ]
        widths = [1.5 + (abs(data["weight"]) * 2.5) for _, _, data in network.edges(data=True)]
        nx.draw_networkx_nodes(
            network,
            pos=positions,
            node_color="#F4D03F",
            edgecolors="#17202A",
            node_size=1400,
        )
        nx.draw_networkx_labels(network, pos=positions, font_size=10, font_weight="bold")
        nx.draw_networkx_edges(
            network,
            pos=positions,
            edge_color=edge_colors,
            width=widths,
            alpha=0.8,
        )

    plt.title("Stock Correlation Network")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
