"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.io.csv_sink import (
        BASE_HEADER,
        CSVSink,
        WriterProtocol,
    )

__all__ = [
    "BASE_HEADER",
    "CSVSink",
    "WriterProtocol",
]

moved_module(
    __name__,
    {"supervision.io.csv_sink": __all__},
)
