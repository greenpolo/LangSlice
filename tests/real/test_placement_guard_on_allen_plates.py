"""The placement guard on the Allen reference atlas plates
(:mod:`tests.invariants.test_placement_guard`): it reads the installed
``allen_mouse_25um``, so it runs with the real-tissue tests, which have it."""

from __future__ import annotations

import pytest

from tests.invariants.test_placement_guard import checked

pytestmark = pytest.mark.slow


def test_the_allen_plates_sit_where_they_sat() -> None:
    assert checked("allen") == []
