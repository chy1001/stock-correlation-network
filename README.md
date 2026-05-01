# SI 507 Final Project: Stock Correlation Network

This project explores relationships between stocks by turning market data into a graph. Each stock is a node, and an edge connects two stocks when their returns are strongly correlated over time.

I used historical stock price data from Yahoo Finance and focused on a group of 20 stocks across technology, finance, healthcare, energy, and consumer sectors. The goal is to show how a graph can make patterns easier to see than a flat table of numbers.

This project is for course practice only and is not intended for investment decisions.

## What the project can do

- download and cache historical stock price data
- compute daily returns and correlations
- build a stock relationship graph
- show related stocks for a selected ticker
- rank the strongest correlated pairs
- find a path between two stocks
- rank stocks by how connected they are
- visualize the network

There are two ways to use the project:

- a command-line version
- a Streamlit web app

## Files

- [`SI507_stock_network_project.ipynb`](/Users/chloy/Desktop/SI%20507/project/SI507_stock_network_project.ipynb): full notebook version with explanation, analysis, and tests
- [`main.py`](/Users/chloy/Desktop/SI%20507/project/main.py): command-line interface
- [`streamlit_app.py`](/Users/chloy/Desktop/SI%20507/project/streamlit_app.py): Streamlit interface
- [`test_project.py`](/Users/chloy/Desktop/SI%20507/project/test_project.py): standalone tests

## Setup

Create and activate the virtual environment, then install dependencies:

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Run the project

Run the command-line version:

```bash
python main.py
```

Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Run the notebook:

Open [`SI507_stock_network_project.ipynb`](/Users/chloy/Desktop/SI%20507/project/SI507_stock_network_project.ipynb) in Jupyter or VS Code and run the cells from top to bottom.

## Testing

Run the standalone tests with:

```bash
python test_project.py
```

The notebook also includes a testing section for core behaviors and edge cases.
