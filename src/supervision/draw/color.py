from __future__ import annotations

from dataclasses import dataclass
from decimal import InvalidOperation
from typing import Any, cast

import numpy as np

from supervision.utils.internal import classproperty

DEFAULT_COLOR_PALETTE = [
    "A351FB",
    "FF4040",
    "FFA1A0",
    "FF7633",
    "FFB633",
    "D1D435",
    "4CFB12",
    "94CF1A",
    "40DE8A",
    "1B9640",
    "00D6C1",
    "2E9CAA",
    "00C4FF",
    "364797",
    "6675FF",
    "0019EF",
    "863AFF",
    "530087",
    "CD3AFF",
    "FF97CA",
    "FF39C9",
]

LEGACY_COLOR_PALETTE = [
    "#A351FB",
    "#E6194B",
    "#3CB44B",
    "#FFE119",
    "#0082C8",
    "#F58231",
    "#911EB4",
    "#46F0F0",
    "#F032E6",
    "#D2F53C",
    "#FABEBE",
    "#008080",
    "#E6BEFF",
    "#AA6E28",
    "#FFFAC8",
    "#800000",
    "#AAFFC3",
]

ROBOFLOW_COLOR_PALETTE = ["C28DFC", "A351FB", "8315F9", "6706CE", "5905B3", "4D049A"]


def _validate_color_channels(channels: tuple[Any, ...], format_name: str) -> None:
    """Validate that color channels fit in the inclusive byte range.

    Args:
        channels: Tuple of channel values in the order implied by `format_name`.
        format_name: Format label included in error messages (e.g., `"RGB"`).

    Raises:
        ValueError: If a channel is a duration, cannot be compared to the channel
            bounds, or is not in the inclusive range 0-255.

    Example:
        ```pycon
        >>> _validate_color_channels((-1, 128, 0), "RGB")
        Traceback (most recent call last):
        ValueError: RGB values must be in range 0-255, got (-1, 128, 0)

        ```
    """
    # NumPy durations can compare as integer counts without being color channels.
    if any(isinstance(value, np.timedelta64) for value in channels):
        raise ValueError(f"{format_name} channels cannot be durations, got {channels}")
    try:
        in_range = all(0 <= value <= 255 for value in channels)
    except (TypeError, InvalidOperation) as error:
        raise ValueError(
            f"{format_name} values must be real numbers in range 0-255, got {channels}"
        ) from error
    if not in_range:
        raise ValueError(f"{format_name} values must be in range 0-255, got {channels}")


def _validate_color_hex(color_hex: str) -> None:
    """Validate a 3-, 4-, 6-, or 8-digit hex color with an optional leading hash."""
    color_hex = color_hex.removeprefix("#")
    if not all(c in "0123456789abcdefABCDEF" for c in color_hex):
        raise ValueError("Invalid characters in color hash")
    if len(color_hex) not in (3, 4, 6, 8):
        raise ValueError("Invalid length of color hash")


@dataclass
class Color:
    """Represents a color in RGBA format.

    This class provides methods to work with colors, including creating colors from hex
    codes, converting colors to hex strings, RGB tuples, BGR tuples, RGBA tuples,
    and BGRA tuples.

    Attributes:
        r: Red channel value (0-255).
        g: Green channel value (0-255).
        b: Blue channel value (0-255).
        a: Alpha channel value (0-255). Default is 255 (fully opaque).

    Example:
        ```pycon
        >>> import supervision as sv
        >>> sv.Color.WHITE
        Color(r=255, g=255, b=255)

        ```

    | Constant   | Hex Code   | RGB               |
    |------------|------------|-------------------|
    | `WHITE`    | `#FFFFFF`  | `(255, 255, 255)` |
    | `BLACK`    | `#000000`  | `(0, 0, 0)`       |
    | `GREY`     | `#808080`  | `(128, 128, 128)` |
    | `RED`      | `#FF0000`  | `(255, 0, 0)`     |
    | `GREEN`    | `#00FF00`  | `(0, 255, 0)`     |
    | `BLUE`     | `#0000FF`  | `(0, 0, 255)`     |
    | `YELLOW`   | `#FFFF00`  | `(255, 255, 0)`   |
    | `ROBOFLOW` | `#A351FB`  | `(163, 81, 251)`  |
    """

    r: int
    g: int
    b: int
    a: int = 255

    def __post_init__(self) -> None:
        """Validate that direct Color construction uses byte-sized channels."""
        # Reject a color when any channel is outside the byte range.
        if not (
            # All four channels, alpha included, must fit in one byte (0-255).
            0 <= self.r <= 255
            and 0 <= self.g <= 255
            and 0 <= self.b <= 255
            and 0 <= self.a <= 255
        ):
            raise ValueError(
                "Color values must be in range 0-255, "
                f"got ({self.r}, {self.g}, {self.b}, {self.a})"
            )

    @classmethod
    def from_hex(cls, color_hex: str) -> Color:
        """Create a Color instance from a hex string.

        Args:
            color_hex: The hex string representing the color. This string can
                start with '#' followed by 3, 4, 6, or 8 hexadecimal characters.
                For 3- or 4-character codes, each character is doubled to form the
                full hex code. Surrounding whitespace is ignored.

        Returns:
            An instance representing the color.

        Raises:
            TypeError: If `color_hex` is not a string.
            ValueError: If `color_hex` has more than one leading `#`, a character
                that is not a hexadecimal digit, or a length other than 3, 4, 6 or
                8 digits.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color.from_hex('#ff00ff')
            Color(r=255, g=0, b=255)
            >>> sv.Color.from_hex('#f0f')
            Color(r=255, g=0, b=255)

            >>> sv.Color.from_hex('#ff00ff80')
            Color(r=255, g=0, b=255, a=128)
            >>> sv.Color.from_hex('#f0f8')
            Color(r=255, g=0, b=255, a=136)

            ```
        """
        if not isinstance(color_hex, str):
            raise TypeError(
                f"Expected color_hex to be a string, got {type(color_hex).__name__}."
            )
        # Trim the supplied text without invoking a subclass's strip override.
        color_hex = str.strip(color_hex)
        _validate_color_hex(color_hex)
        color_hex = color_hex.removeprefix("#")
        if len(color_hex) == 3:
            color_hex = "".join(c * 2 for c in color_hex)
        elif len(color_hex) == 4:
            color_hex = "".join(c * 2 for c in color_hex)

        if len(color_hex) == 6:
            r, g, b = (int(color_hex[i : i + 2], 16) for i in range(0, 6, 2))
            return cls(r, g, b)
        else:  # len(color_hex) == 8
            r, g, b, a = (int(color_hex[i : i + 2], 16) for i in range(0, 8, 2))
            return cls(r, g, b, a)

    @classmethod
    def from_rgb_tuple(cls, color_tuple: tuple[int, int, int]) -> Color:
        """Create a Color instance from an RGB tuple.

        Args:
            color_tuple: A tuple representing the color in RGB format, where each
                element is an integer in the range 0-255.

        Returns:
            An instance representing the color.

        Raises:
            ValueError: If an RGB channel is a duration, cannot be compared to the
                channel bounds, or is not in the inclusive range 0-255.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color.from_rgb_tuple((255, 255, 0))
            Color(r=255, g=255, b=0)

            ```
        """
        r, g, b = color_tuple
        _validate_color_channels((r, g, b), "RGB")
        return cls(r=r, g=g, b=b)

    @classmethod
    def from_bgr_tuple(cls, color_tuple: tuple[int, int, int]) -> Color:
        """Create a Color instance from a BGR tuple.

        Args:
            color_tuple: A tuple representing the color in BGR format, where each
                element is an integer in the range 0-255.

        Returns:
            An instance representing the color.

        Raises:
            ValueError: If a BGR channel is a duration, cannot be compared to the
                channel bounds, or is not in the inclusive range 0-255.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color.from_bgr_tuple((0, 255, 255))
            Color(r=255, g=255, b=0)

            ```
        """
        b, g, r = color_tuple
        _validate_color_channels((b, g, r), "BGR")
        return cls(r=r, g=g, b=b)

    @classmethod
    def from_rgba_tuple(cls, color_tuple: tuple[int, int, int, int]) -> Color:
        """Create a Color instance from an RGBA tuple.

        Args:
            color_tuple: A tuple representing the color in RGBA format, where each
                element is an integer in the range 0-255.

        Returns:
            An instance representing the color.

        Raises:
            ValueError: If an RGBA channel is a duration, cannot be compared to the
                channel bounds, or is not in the inclusive range 0-255.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color.from_rgba_tuple((255, 255, 0, 128))
            Color(r=255, g=255, b=0, a=128)

            ```
        """
        r, g, b, a = color_tuple
        _validate_color_channels((r, g, b, a), "RGBA")
        return cls(r=r, g=g, b=b, a=a)

    @classmethod
    def from_bgra_tuple(cls, color_tuple: tuple[int, int, int, int]) -> Color:
        """Create a Color instance from a BGRA tuple.

        Args:
            color_tuple: A tuple representing the color in BGRA format, where each
                element is an integer in the range 0-255.

        Returns:
            An instance representing the color.

        Raises:
            ValueError: If a BGRA channel is a duration, cannot be compared to the
                channel bounds, or is not in the inclusive range 0-255.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color.from_bgra_tuple((0, 255, 255, 128))
            Color(r=255, g=255, b=0, a=128)

            ```
        """
        b, g, r, a = color_tuple
        _validate_color_channels((b, g, r, a), "BGRA")
        return cls(r=r, g=g, b=b, a=a)

    def as_hex(self) -> str:
        """Converts the Color instance to a hex string.

        Returns:
            The hexadecimal color string. Returns `#RRGGBBAA` if alpha is not 255,
                otherwise returns `#RRGGBB`.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color(r=255, g=255, b=0).as_hex()
            '#ffff00'

            >>> sv.Color(r=255, g=0, b=255, a=128).as_hex()
            '#ff00ff80'

            ```
        """
        if self.a != 255:
            return f"#{self.r:02x}{self.g:02x}{self.b:02x}{self.a:02x}"
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    def as_rgb(self) -> tuple[int, int, int]:
        """Returns the color as an RGB tuple.

        Returns:
            RGB tuple.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color(r=255, g=255, b=0).as_rgb()
            (255, 255, 0)

            ```
        """
        return self.r, self.g, self.b

    def as_bgr(self) -> tuple[int, int, int]:
        """Returns the color as a BGR tuple.

        Returns:
            BGR tuple.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color(r=255, g=255, b=0).as_bgr()
            (0, 255, 255)

            ```
        """
        return self.b, self.g, self.r

    def as_rgba(self) -> tuple[int, int, int, int]:
        """Returns the color as an RGBA tuple.

        Returns:
            RGBA tuple.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color(r=255, g=255, b=0, a=128).as_rgba()
            (255, 255, 0, 128)

            ```
        """
        return self.r, self.g, self.b, self.a

    def as_bgra(self) -> tuple[int, int, int, int]:
        """Returns the color as a BGRA tuple.

        Returns:
            BGRA tuple.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.Color(r=255, g=255, b=0, a=128).as_bgra()
            (0, 255, 255, 128)

            ```
        """
        return self.b, self.g, self.r, self.a

    @classproperty
    def WHITE(cls) -> Color:
        return Color.from_hex("#FFFFFF")

    @classproperty
    def BLACK(cls) -> Color:
        return Color.from_hex("#000000")

    @classproperty
    def GREY(cls) -> Color:
        return Color.from_hex("#808080")

    @classproperty
    def RED(cls) -> Color:
        return Color.from_hex("#FF0000")

    @classproperty
    def GREEN(cls) -> Color:
        return Color.from_hex("#00FF00")

    @classproperty
    def BLUE(cls) -> Color:
        return Color.from_hex("#0000FF")

    @classproperty
    def YELLOW(cls) -> Color:
        return Color.from_hex("#FFFF00")

    @classproperty
    def ROBOFLOW(cls) -> Color:
        return Color.from_hex("#A351FB")

    def __hash__(self) -> int:
        return hash((self.r, self.g, self.b, self.a))

    def __repr__(self) -> str:
        if self.a == 255:
            return f"Color(r={self.r}, g={self.g}, b={self.b})"
        return f"Color(r={self.r}, g={self.g}, b={self.b}, a={self.a})"

    def __eq__(self, other: Any) -> bool:
        # Two colors are equal only when all four channels match.
        return (
            # Only another Color is comparable; this also guards the reads below.
            isinstance(other, Color)
            # Equal by value, alpha included: opaque and translucent copies differ.
            and self.r == other.r
            and self.g == other.g
            and self.b == other.b
            and self.a == other.a
        )


@dataclass
class ColorPalette:
    colors: list[Color]

    @classproperty
    def DEFAULT(cls) -> ColorPalette:
        """Returns a default color palette.

        Returns:
            A ColorPalette instance with default colors.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.ColorPalette.DEFAULT  # doctest: +ELLIPSIS
            ColorPalette(colors=[Color(r=163, g=81, b=251), Color(r=255, g=64, b=64), ...])

            ```

        ![default-color-palette](https://media.roboflow.com/
        supervision-annotator-examples/default-color-palette.png)
        """  # noqa: E501 // docs
        return ColorPalette.from_hex(color_hex_list=DEFAULT_COLOR_PALETTE)

    @classproperty
    def ROBOFLOW(cls) -> ColorPalette:
        """Returns a Roboflow color palette.

        Returns:
            A ColorPalette instance with Roboflow colors.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.ColorPalette.ROBOFLOW  # doctest: +ELLIPSIS
            ColorPalette(colors=[Color(r=194, g=141, b=252), Color(r=163, g=81, b=251), ...])

            ```

        ![roboflow-color-palette](https://media.roboflow.com/
        supervision-annotator-examples/roboflow-color-palette.png)
        """  # noqa: E501 // docs
        return ColorPalette.from_hex(color_hex_list=ROBOFLOW_COLOR_PALETTE)

    @classproperty
    def LEGACY(cls) -> ColorPalette:
        return ColorPalette.from_hex(color_hex_list=LEGACY_COLOR_PALETTE)

    @classmethod
    def from_hex(cls, color_hex_list: list[str]) -> ColorPalette:
        """Create a ColorPalette instance from a list of hex strings.

        Args:
            color_hex_list: List of color hex strings.

        Returns:
            A ColorPalette instance.

        Raises:
            ValueError: If a string in `color_hex_list` is not a valid hex color, as
                for :meth:`~supervision.draw.color.Color.from_hex`.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> colors = ['#ff0000', '#00ff00', '#0000ff']
            >>> sv.ColorPalette.from_hex(colors)  # doctest: +ELLIPSIS
            ColorPalette(colors=[Color(r=255, g=0, b=0), Color(r=0, g=255, b=0), ...])

            ```
        """
        colors = [Color.from_hex(color_hex) for color_hex in color_hex_list]
        return cls(colors)

    @classmethod
    def from_matplotlib(cls, palette_name: str, color_count: int) -> ColorPalette:
        """Create a ColorPalette instance from a Matplotlib color palette.

        Args:
            palette_name: Name of the Matplotlib palette.
            color_count: Number of colors to sample from the palette.

        Returns:
            A ColorPalette instance.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> sv.ColorPalette.from_matplotlib('viridis', 5)  # doctest: +ELLIPSIS
            ColorPalette(colors=[Color(r=68, g=1, b=84), Color(r=59, g=82, b=139), ...])

            ```

        ![visualized_color_palette](https://media.roboflow.com/
        supervision-annotator-examples/visualized_color_palette.png)
        """
        if color_count < 1:
            raise ValueError("color_count must be greater than or equal to 1")

        # Keep pyplot lazy so importing color utilities does not import matplotlib.
        import matplotlib.pyplot as plt

        mpl_palette = plt.get_cmap(palette_name)
        if hasattr(mpl_palette, "resampled"):
            mpl_palette = mpl_palette.resampled(color_count)

        if hasattr(mpl_palette, "colors"):
            colors = mpl_palette.colors
        else:
            # A single color samples the palette start and avoids division by zero.
            positions = (
                [0.0]
                if color_count == 1
                else [i / (color_count - 1) for i in range(color_count)]
            )
            colors = [mpl_palette(position) for position in positions]

        # Round like `matplotlib.colors.to_hex`; truncating turns channels stored as
        # `n / 255` floats, such as 0.0902 for 23, into `n - 1`.
        return cls(
            [
                Color(round(r * 255), round(g * 255), round(b * 255))
                for r, g, b, _ in colors
            ]
        )

    def by_idx(self, idx: int) -> Color:
        """Return the color at a given index in the palette.

        Args:
            idx: Index of the color in the palette.

        Returns:
            Color at the given index.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> colors = ['#ff0000', '#00ff00', '#0000ff']
            >>> color_palette = sv.ColorPalette.from_hex(colors)
            >>> color_palette.by_idx(1)
            Color(r=0, g=255, b=0)

            ```
        """
        if not self.colors:
            raise ValueError("ColorPalette must contain at least one color")
        # Modulo preserves Python-like wrapping for negative and oversized indexes.
        idx = idx % len(self.colors)
        return self.colors[idx]

    def __len__(self) -> int:
        """Returns the number of colors in the palette.

        Returns:
            The number of colors.
        """
        return len(self.colors)


def unify_to_bgr(color: tuple[int, int, int] | Color) -> tuple[int, int, int]:
    """Converts a color input in multiple formats to a standardized BGR format.

    Args:
        color: The color input to be converted,
            which can be either a tuple of BGR values or an instance of a Color class.

    Returns:
        The color in BGR format as a tuple of three integers.

    Example:
        ```pycon
        >>> from supervision.draw.color import unify_to_bgr, Color
        >>> unify_to_bgr(Color.WHITE)
        (255, 255, 255)
        >>> unify_to_bgr((0, 255, 255))
        (0, 255, 255)

        ```
    """
    if issubclass(type(color), Color):
        color = cast(Color, color)
        return color.as_bgr()
    color = cast(tuple[int, int, int], color)
    return color
