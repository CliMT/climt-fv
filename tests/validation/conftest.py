"""The published comparisons take hours, so they run only when asked for by name:
``-m validation`` or ``-m validation_quick``. A default ``-m`` in pyproject.toml
would not do, because any other ``-m`` (CI's ``-m "not slow"``) replaces it."""

TIERS = ("validation", "validation_quick")


def pytest_collection_modifyitems(config, items):
    if any(tier in (config.option.markexpr or "") for tier in TIERS):
        return
    keep = [item for item in items if not any(item.get_closest_marker(tier) for tier in TIERS)]
    if len(keep) < len(items):
        config.hook.pytest_deselected(items=[item for item in items if item not in keep])
        items[:] = keep
