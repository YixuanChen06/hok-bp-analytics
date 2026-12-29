import pytest
from src.analytics.review import choose


def test_selection_uses_only_earlier_complete_windows():
    history = [dict(end=f"2026-01-0{i}", loss={14: 0.4, 365: 0.5}) for i in (1, 2, 3)]
    assert choose(history, "2026-01-04") == 14
    with pytest.raises(ValueError):
        choose(history, "2026-01-03")
