from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import supervision as sv
from supervision.depth.colormaps import _colorize, _rgb_lut


def test_depth_colormap_grayscale_is_ramp() -> None:
    """Grayscale entry i is (i, i, i)."""
    lut = _rgb_lut(sv.DepthColormap.GRAYSCALE)

    np.testing.assert_array_equal(lut, np.repeat(np.arange(256)[:, None], 3, 1))


class TestDepthColormapFromValue:
    @pytest.mark.parametrize(
        ("value", "match"),
        [
            # Neither a member nor a string raises instead of passing.
            pytest.param(None, "Invalid depth colormap", id="none"),
            pytest.param(3, "Invalid depth colormap", id="integer"),
            # An unknown name is quoted back in the message.
            pytest.param("jet", "jet", id="unknown-name"),
        ],
    )
    def test_rejects_invalid_value(self, value: Any, match: str) -> None:
        """Values naming no depth colormap raise a descriptive ValueError."""
        with pytest.raises(ValueError, match=match):
            sv.DepthColormap.from_value(value)

    def test_returns_member_unchanged(self) -> None:
        """Passing a `sv.DepthColormap` back in resolves to that same member."""
        member = sv.DepthColormap.CIVIDIS

        assert sv.DepthColormap.from_value(member) is member

    @pytest.mark.parametrize("text", ["viridis", "Viridis", "VIRIDIS"])
    def test_ignores_case(self, text: str) -> None:
        """A colormap name resolves whatever its letter case."""
        assert sv.DepthColormap.from_value(text) is sv.DepthColormap.VIRIDIS


def test_depth_colormap_list_holds_every_colormap_name() -> None:
    """`list` returns the string value of each of the six colormaps."""
    assert sorted(sv.DepthColormap.list()) == [
        "cividis",
        "grayscale",
        "inferno",
        "magma",
        "turbo",
        "viridis",
    ]


@pytest.mark.parametrize("name", sv.DepthColormap.list())
def test_colorize_table_entries_are_exact_at_their_coordinates(name: str) -> None:
    """At t = i / 255 the colour is exactly table entry i, in BGR order."""
    colormap = sv.DepthColormap.from_value(name)
    t = np.arange(256) / 255

    colors = _colorize(t, colormap)

    np.testing.assert_array_equal(colors[:, ::-1], _rgb_lut(colormap))
