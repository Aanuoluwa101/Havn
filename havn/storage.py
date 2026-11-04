"""Supabase Storage uploads.

The supabase-py client is used here and nowhere else -- everything touching
`properties` goes through SQLAlchemy, because the `<->` vector operator needs
real SQL.

One public bucket (`property-media`) holds photos and video. Public read is
fine for a demo with no sensitive media; no signed URLs yet.
"""
from __future__ import annotations

import mimetypes
from pathlib import Path

from supabase import Client, create_client

if not __package__:
    # Run as a plain file (python havn/storage.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import STORAGE_BUCKET, load_settings

_client: Client | None = None


def get_client() -> Client:
    global _client
    if _client is None:
        settings = load_settings()
        _client = create_client(settings.supabase_url, settings.supabase_api_key)
    return _client


def upload_media(local_path: Path, *, source_ref: str) -> str:
    """Upload one file and return its public URL.

    Objects are keyed by source_ref (e.g. "listings/7/7.mp4") so a re-run
    overwrites rather than accumulating duplicates of the same video.
    """
    key = f"{source_ref.strip('/')}/{local_path.name}"
    content_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"

    bucket = get_client().storage.from_(STORAGE_BUCKET)
    bucket.upload(
        path=key,
        file=local_path.read_bytes(),
        file_options={
            "content-type": content_type,
            # Re-running ingestion on a folder should replace the object, not
            # fail on a duplicate key.
            "upsert": "true",
        },
    )
    return bucket.get_public_url(key)


def upload_many(paths: list[Path], *, source_ref: str) -> list[str]:
    return [upload_media(path, source_ref=source_ref) for path in paths]
