"""Section 2 · ways to run N tasks.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

The process runner uses a top-level picklable callable and ordered argument columns,
so it works with the Windows/macOS ``spawn`` start method. The async runner limits
in-flight coroutines with a semaphore and preserves task order.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    if not tasks:
        return []
    columns = tuple(map(list, zip(*tasks)))
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, *columns))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    if n < 1:
        raise ValueError("n must be at least 1")
    semaphore = asyncio.Semaphore(n)

    async def run_one(task):
        async with semaphore:
            return await afn(*task)

    return await asyncio.gather(*(run_one(task) for task in tasks))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
