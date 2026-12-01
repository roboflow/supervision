"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.io.json_sink import (
        JSONSink,
    )

__all__ = [
    "JSONSink",
]

moved_module(
    __name__,
    {"supervision.io.json_sink": __all__},
)
