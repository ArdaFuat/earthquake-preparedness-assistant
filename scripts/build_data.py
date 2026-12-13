"""Build the whole data layer: PDF chunks (fixed + section), Chroma index, SQLite database.

Usage:  python scripts/build_data.py            (downloads the USGS catalogue, needs internet)
        python scripts/build_data.py --no-fetch (keeps the earthquakes already in data/app.db)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.db import build_db  # noqa: E402
from prep.ingest import build_all  # noqa: E402
from prep.retrieval import build_index  # noqa: E402

if __name__ == "__main__":
    print("chunks:", build_all())
    print("chroma:", build_index())
    print("sqlite:", build_db(fetch="--no-fetch" not in sys.argv))
