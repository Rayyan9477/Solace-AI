"""pytest plugin: run one part of a suite. SHARD=i/n keeps every n-th collected test, starting at i (0-based)."""
import os
import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    part = os.environ.get("SHARD")
    if not part:
        return
    i, n = map(int, part.split("/"))
    assert 0 <= i < n
    total = len(items)
    dropped = [item for k, item in enumerate(items) if k % n != i]
    items[:] = [item for k, item in enumerate(items) if k % n == i]
    config.hook.pytest_deselected(items=dropped)
    print(f"\nSHARD {i}/{n}: {len(items)} of {total} tests")
