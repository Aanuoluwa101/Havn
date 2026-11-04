"""Create the schema from the SQLAlchemy models.

The models are the source of truth; this script is the only thing that should
ever create a table. Run it after enabling the vector extension by hand in
Supabase's SQL editor -- that one step is Postgres environment setup, not a
table definition:

    create extension if not exists vector;

    python scripts/create_tables.py

No Alembic yet. Once the schema settles and holds data worth preserving, add
real migrations rather than dropping and recreating.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import inspect, text

from havn.config import EMBEDDING_DIM, EMBEDDING_MODEL
from havn.db import get_engine
from havn.models import Base


def main() -> int:
    engine = get_engine()

    with engine.connect() as connection:
        installed = connection.execute(
            text("select 1 from pg_extension where extname = 'vector'")
        ).scalar()
    if not installed:
        print(
            "The `vector` extension is not enabled on this database.\n"
            "Run this once in Supabase's SQL editor, then re-run this script:\n"
            "    create extension if not exists vector;"
        )
        return 1

    before = set(inspect(engine).get_table_names())
    Base.metadata.create_all(engine)
    after = set(inspect(engine).get_table_names())

    created = sorted(after - before)
    existing = sorted(t for t in Base.metadata.tables if t in before)

    for name in created:
        print(f"created  {name}")
    for name in existing:
        print(f"exists   {name} (left untouched)")

    print(
        f"\nembedding column: vector({EMBEDDING_DIM}) for {EMBEDDING_MODEL}.\n"
        "Changing the embedding model later means re-embedding every row, so "
        "this dimension is effectively fixed."
    )
    print(
        "No index on `embedding` yet -- a plain scan is fine at seed-data "
        "scale. Add HNSW and a composite (bedrooms, area, rent) index when real "
        "query volume justifies it."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
