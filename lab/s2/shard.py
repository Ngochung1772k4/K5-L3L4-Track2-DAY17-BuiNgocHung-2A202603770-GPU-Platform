"""Section 2 · stage 5b · deterministic, balanced parcel sharding.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
Use the full parcel ID as the key and a stable digest so every spawned process
assigns the same parcel to the same worker.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # The full parcel ID is unique; using only the depot creates a hot shard.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    if n < 1:
        raise ValueError("n must be at least 1")
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n
