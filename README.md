# bess-dispatch

Power price forecasting, trading and battery energy storage (BESS) dispatch optimisation.

## Layout

```
src/bess/    library code (data loading, forecasts, optimiser, backtester)
notebooks/   exploration, numbered: 01_price_data.ipynb, 02_lp_dispatch.ipynb, ...
tests/       pytest tests
data/        local data, gitignored (sources documented in data/README.md)
```

Workflow: explore in a notebook, then move working code into `src/bess/` and import it back.

## Setup

```bash
uv sync                      # create .venv and install deps
cp .env.example .env         # add API keys
uvx nbstripout --install     # strip notebook outputs on commit (once per clone)
uv run jupyter lab
uv run pytest
```
