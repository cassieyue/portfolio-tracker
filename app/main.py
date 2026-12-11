"""Module-level app for `uvicorn app.main:app` (binds to 127.0.0.1 by default)."""
import os
from pathlib import Path

from app.api import create_app
from app.engine.market import MarketData
from app.store import Store

DATA = Path(os.environ.get("PT_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))

app = create_app(Store(DATA / "trades.db"), MarketData(DATA / "cache"))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
