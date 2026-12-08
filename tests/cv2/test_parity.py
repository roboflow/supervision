"""Compare image fallbacks against the installed OpenCV on seeded inputs."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from supervision._cv2._color import _cvt_color, _merge, _split
from supervision._cv2._drawing import _circle, _fill_poly, _line, _rectangle
from supervision._cv2._image import (
    _PNG_SIGNATURE,
    _add_weighted,
    _convert_scale_abs,
    _copy_make_border,
    _decode_png_16bit_color,
    _encode_png_16bit_color,
    _flip,
    _imdecode,
    _imread,
    _mean,
    _resize,
)
from supervision._cv2._transform import _blur
from supervision._cv2.constants import (
    _BORDER_CONSTANT,
    _COLOR_BGR2GRAY,
    _COLOR_BGR2RGB,
    _COLOR_GRAY2BGR,
    _COLOR_HSV2BGR,
    _COLOR_RGB2BGR,
    _IMREAD_COLOR,
    _IMREAD_UNCHANGED,
    _INTER_LINEAR,
    _INTER_NEAREST,
)
from tests.cv2.conftest import (
    PARITY_DTYPES,
    PARITY_IMAGES,
    PARITY_LAYOUTS,
    requires_opencv,
)

_Image = npt.NDArray[np.generic]
_Arguments = tuple[tuple[Any, ...], dict[str, Any]]


@dataclass(frozen=True)
class ParityCase:
    """Describe one fallback call and its comparable OpenCV inputs."""

    fallback: Callable[..., Any]
    reference_name: str
    arguments: Callable[[_Image], _Arguments]
    atol: float = 0
    dtypes: tuple[type[np.generic], ...] = PARITY_DTYPES
    layouts: tuple[str, ...] = PARITY_LAYOUTS


def _merge_args(image: _Image) -> _Arguments:
    """Pass single-channel views shared by both merge implementations."""
    return (tuple(np.moveaxis(image, -1, 0)),), {}


def _hsv_args(image: _Image) -> _Arguments:
    """Use valid HSV floats on a grid with exact sector fractions and products."""
    if image.dtype == np.float32:
        # These hues yield exact sector fractions in float32; S and V are dyadic.
        hue_levels = np.array([0, 30, 60, 120, 240, 270], dtype=np.float32)
        hue_bins = (image[..., 0] * np.float32(0.006)).astype(np.intp)
        image = np.floor(image * np.float32(0.016)) * np.float32(1 / 16)
        image[..., 0] = hue_levels[hue_bins]
    return (image, _COLOR_HSV2BGR), {}


def _nearest_args(image: _Image) -> _Arguments:
    """Exercise NumPy-integer destination sizes on the smallest uint8 input."""
    dsize = (
        (np.int64(9), np.int64(7))
        if image.shape == (1, 1) and image.dtype == np.uint8
        else (9, 7)
    )
    return (image, dsize), {"interpolation": _INTER_NEAREST}


def _linear_args(image: _Image) -> _Arguments:
    """Use the same non-integer resize ratios at each output depth."""
    return (image, (9, 7)), {"interpolation": _INTER_LINEAR}


def _blur_args(image: _Image) -> _Arguments:
    """Use a box large enough to exercise uint8's floating-point scaling path."""
    return (image, (40, 40)), {}


def _gray_args(image: _Image) -> _Arguments:
    """Convert BGR or BGRA using the same weighted grayscale conversion."""
    return (image, _COLOR_BGR2GRAY), {}


_COLOR_DEPTHS = (np.uint8, np.uint16, np.float32)
_INTEGER_DEPTHS = (np.uint8, np.uint16, np.int16)
_COLOR_LAYOUTS = ("bgr", "bgra")
# The fallback preserves (H, W, 1) while OpenCV collapses the last axis.
_NO_SINGLETON_CHANNEL = ("gray-2d", "bgr", "bgra")
_POLYGON = np.array([[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.int32)
_IN_PLACE_DRAWING = {"rectangle", "circle", "fillPoly", "line"}

PARITY_CASES = [
    pytest.param(
        ParityCase(
            _add_weighted,
            "addWeighted",
            lambda image: ((image, 0.5, np.full_like(image, 50), 0.5, 10), {}),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="add-weighted",
    ),
    pytest.param(
        ParityCase(
            _convert_scale_abs,
            "convertScaleAbs",
            lambda image: ((image,), {"alpha": 1.5, "beta": -20}),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="convert-scale-abs",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            lambda image: ((image, _COLOR_BGR2RGB), {}),
            dtypes=_COLOR_DEPTHS,
            layouts=("bgr",),
        ),
        id="bgr-to-rgb",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            lambda image: ((image, _COLOR_RGB2BGR), {}),
            dtypes=_COLOR_DEPTHS,
            layouts=("bgra",),
        ),
        id="rgba-to-bgr",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            _gray_args,
            dtypes=(np.uint8, np.uint16),
            layouts=_COLOR_LAYOUTS,
        ),
        id="bgr-to-gray",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            _gray_args,
            # Allow two float32 ULPs at the corpus upper bound (1000) for the
            # native and fallback weighted sums' different evaluation precision.
            atol=float(2 * np.spacing(np.float32(1000))),
            dtypes=(np.float32,),
            layouts=_COLOR_LAYOUTS,
        ),
        id="bgr-to-gray-float",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            lambda image: ((image, _COLOR_GRAY2BGR), {}),
            dtypes=_COLOR_DEPTHS,
            layouts=("gray-2d", "gray-3d"),
        ),
        id="gray-to-bgr",
    ),
    pytest.param(
        ParityCase(
            _cvt_color,
            "cvtColor",
            _hsv_args,
            atol=1,
            dtypes=(np.uint8,),
            layouts=("bgr",),
        ),
        id="hsv-to-bgr",
    ),
    pytest.param(
        ParityCase(
            _cvt_color, "cvtColor", _hsv_args, dtypes=(np.float32,), layouts=("bgr",)
        ),
        id="hsv-to-bgr-float",
    ),
    pytest.param(ParityCase(_split, "split", lambda image: ((image,), {})), id="split"),
    pytest.param(
        ParityCase(_merge, "merge", _merge_args, layouts=_COLOR_LAYOUTS), id="merge"
    ),
    pytest.param(
        ParityCase(
            _flip,
            "flip",
            lambda image: ((image, -1), {}),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="flip",
    ),
    pytest.param(
        ParityCase(
            _copy_make_border,
            "copyMakeBorder",
            lambda image: (
                (image, 1, 1, 2, 2, _BORDER_CONSTANT),
                {"value": (10, 20, 30)},
            ),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="copy-make-border",
    ),
    pytest.param(
        ParityCase(_resize, "resize", _nearest_args, layouts=_NO_SINGLETON_CHANNEL),
        id="resize-nearest",
    ),
    pytest.param(
        ParityCase(
            _resize,
            "resize",
            _linear_args,
            atol=1,
            dtypes=_INTEGER_DEPTHS,
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="resize-linear",
    ),
    pytest.param(
        ParityCase(
            _resize,
            "resize",
            _linear_args,
            atol=0.00250244140625,
            dtypes=(np.float32,),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="resize-linear-float",
    ),
    pytest.param(
        ParityCase(
            _blur,
            "blur",
            _blur_args,
            dtypes=(np.uint8, np.int16, np.float32),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="blur",
    ),
    pytest.param(
        ParityCase(
            _blur,
            "blur",
            _blur_args,
            atol=1,
            dtypes=(np.uint16,),
            layouts=_NO_SINGLETON_CHANNEL,
        ),
        id="blur-uint16",
    ),
    pytest.param(
        ParityCase(_mean, "mean", lambda image: ((image,), {}), dtypes=_INTEGER_DEPTHS),
        id="mean",
    ),
    pytest.param(
        ParityCase(
            _mean,
            "mean",
            lambda image: ((image,), {}),
            # OpenCV's float32 mean is not exact and its error differs by build:
            # allow 1e-9 of the 1000 pixel range, far below float32 precision.
            atol=1e-6,
            dtypes=(np.float32,),
        ),
        id="mean-float",
    ),
    pytest.param(
        ParityCase(
            _rectangle,
            "rectangle",
            lambda image: (
                (image.copy(), (2, 3), (7, 8), (1, 2, 3)),
                {"thickness": -1},
            ),
        ),
        id="rectangle",
    ),
    pytest.param(
        ParityCase(
            _circle,
            "circle",
            lambda image: ((image.copy(), (7, 7), 4, (1, 2, 3)), {"thickness": -1}),
        ),
        id="circle",
    ),
    pytest.param(
        ParityCase(
            _fill_poly,
            "fillPoly",
            lambda image: ((image.copy(), [_POLYGON]), {"color": (1,)}),
        ),
        id="fill-poly",
    ),
    pytest.param(
        ParityCase(
            _line,
            "line",
            lambda image: (
                (image.copy(), (2, 3), (15, 12), (10, 20, 30)),
                {"thickness": 2},
            ),
        ),
        id="line",
    ),
]


def _parity_cells() -> Iterator[Any]:
    """Collect only the dtype and layout pairs supported by both implementations."""
    for entry in PARITY_CASES:
        case = cast(ParityCase, entry.values[0])
        for image_id, layout, image in PARITY_IMAGES:
            # Native drawing cannot write into our column-strided fixture.
            if (
                case.reference_name in _IN_PLACE_DRAWING
                and not image.flags.c_contiguous
            ):
                continue
            if image.dtype.type in case.dtypes and layout in case.layouts:
                yield pytest.param(case, image, id=f"{entry.id}-{image_id}")


def _assert_matches(case: ParityCase, actual: Any, expected: Any) -> None:
    """Check shape and dtype before comparing values, including each split channel."""
    if case.fallback is _split:
        assert isinstance(actual, tuple)
    else:
        actual, expected = (actual,), (expected,)

    assert len(actual) == len(expected)
    for fallback_output, reference_output in zip(actual, expected):
        actual_array = np.asarray(fallback_output)
        expected_array = np.asarray(reference_output)
        assert actual_array.dtype == expected_array.dtype
        assert actual_array.shape == expected_array.shape
        np.testing.assert_allclose(actual_array, expected_array, atol=case.atol, rtol=0)


@requires_opencv
@pytest.mark.parametrize(("case", "image"), list(_parity_cells()))
def test_fallback_matches_opencv(
    case: ParityCase, image: _Image, reference_cv2: ModuleType
) -> None:
    """Match OpenCV's values, shape, and dtype for a supported image and call."""
    reference = getattr(reference_cv2, case.reference_name)
    fallback_args, fallback_kwargs = case.arguments(image)
    reference_args, reference_kwargs = case.arguments(image)

    actual = case.fallback(*fallback_args, **fallback_kwargs)
    expected = reference(*reference_args, **reference_kwargs)

    _assert_matches(case, actual, expected)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    """Frame fixture data as a PNG chunk with a valid CRC."""
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload))
    )


@pytest.fixture
def filtered_color_png(
    tmp_path: Path, channels: int
) -> tuple[Path, npt.NDArray[np.uint16]]:
    """Write seeded color pixels with every PNG filter and two IDAT chunks."""
    height, width = 10, 7
    rgb = np.random.default_rng(42).integers(
        0, 65536, size=(height, width, channels), dtype=np.uint16
    )
    pixel_size = 2 * channels
    raw_rows = rgb.astype(">u2").tobytes()
    row_size = width * pixel_size
    scanlines = bytearray()
    for row in range(height):
        filter_kind = row % 5
        scanlines.append(filter_kind)
        for column in range(row_size):
            index = row * row_size + column
            left = raw_rows[index - pixel_size] if column >= pixel_size else 0
            up = raw_rows[index - row_size] if row else 0
            corner = 0
            if row and column >= pixel_size:
                corner = raw_rows[index - row_size - pixel_size]
            estimate = left + up - corner
            nearest = min((left, up, corner), key=lambda value: abs(value - estimate))
            prediction = (0, left, up, (left + up) // 2, nearest)[filter_kind]
            scanlines.append((raw_rows[index] - prediction) % 256)

    color_type = 2 if channels == 3 else 6
    header = struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)
    compressed = zlib.compress(scanlines)
    middle = len(compressed) // 2
    path = tmp_path / "filtered-color.png"
    path.write_bytes(
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", compressed[:middle])
        + _png_chunk(b"IDAT", compressed[middle:])
        + _png_chunk(b"IEND", b"")
    )
    channel_order = [2, 1, 0] if channels == 3 else [2, 1, 0, 3]
    return path, rgb[..., channel_order]


class TestFallbackColorPngRead:
    def test_color_read_discards_low_bytes_and_reorders_channels(
        self, tmp_path: Path
    ) -> None:
        """Color reads return the high bytes in BGR order without alpha."""
        rgb = np.array([[[256, 32768, 65535, 129]]], dtype=np.uint16)
        path = tmp_path / "rgba16.png"
        path.write_bytes(_encode_png_16bit_color(rgb))

        actual = _imread(str(path), _IMREAD_COLOR)

        assert actual is not None
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, [[[255, 128, 1]]])

    @pytest.mark.parametrize("channels", [3, 4])
    def test_round_trips_sixteen_bit_samples(
        self, tmp_path: Path, channels: int
    ) -> None:
        """Preserve both bytes of RGB and RGBA samples in OpenCV channel order."""
        samples = np.array(
            [0, 127, 128, 129, 255, 256, 32767, 32768, 65280, 65535], dtype=np.uint16
        )
        rgb = np.resize(samples, (2, 5, channels))
        path = tmp_path / "color16.png"
        path.write_bytes(_encode_png_16bit_color(rgb))
        channel_order = [2, 1, 0] if channels == 3 else [2, 1, 0, 3]
        expected = rgb[..., channel_order]

        actual = _imread(str(path), _IMREAD_UNCHANGED)

        assert actual is not None
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("channels", [3, 4])
    def test_reconstructs_all_scanline_filters(
        self, filtered_color_png: tuple[Path, npt.NDArray[np.uint16]]
    ) -> None:
        """Restore the original samples from filtered, split-IDAT image bytes."""
        path, expected = filtered_color_png
        encoded = np.frombuffer(path.read_bytes(), np.uint8)

        actual = _imdecode(encoded, _IMREAD_UNCHANGED)

        assert actual is not None
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        ("region", "replacement"),
        [
            pytest.param(slice(0, 1), b"!", id="wrong-signature"),
            pytest.param(slice(-1, None), b"", id="truncated"),
            pytest.param(slice(24, 25), b"\x08", id="eight-bit"),
            pytest.param(slice(25, 26), b"\x00", id="grayscale"),
            pytest.param(slice(28, 29), b"\x01", id="interlaced"),
        ],
    )
    def test_declines_unsupported_or_malformed_png(
        self, region: slice, replacement: bytes
    ) -> None:
        """Decline files outside the supported PNG encoding or missing chunk data."""
        encoded = bytearray(_encode_png_16bit_color(np.zeros((1, 1, 3), np.uint16)))
        encoded[region] = replacement

        actual = _decode_png_16bit_color(bytes(encoded))

        assert actual is None

    def test_declines_nonconsecutive_idat_chunks(self) -> None:
        """Reject split image data when an ancillary chunk interrupts the stream."""
        header = struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0)
        payload = zlib.compress(b"\0" * 7)
        encoded = (
            _PNG_SIGNATURE
            + _png_chunk(b"IHDR", header)
            + _png_chunk(b"IDAT", payload[:4])
            + _png_chunk(b"tEXt", b"Title\0example")
            + _png_chunk(b"IDAT", payload[4:])
            + _png_chunk(b"IEND", b"")
        )

        actual = _decode_png_16bit_color(encoded)

        assert actual is None

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(b"invalid zlib stream", id="invalid-compression"),
            pytest.param(zlib.compress(b"\0" * 6), id="short-scanline"),
            pytest.param(zlib.compress(b"\0" * 8), id="long-scanline"),
            pytest.param(zlib.compress(b"\x05" + b"\0" * 6), id="invalid-filter"),
        ],
    )
    def test_declines_malformed_scanline_data(self, payload: bytes) -> None:
        """Reject invalid compressed data, scanline lengths, and filter bytes."""
        header = struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0)
        encoded = (
            _PNG_SIGNATURE
            + _png_chunk(b"IHDR", header)
            + _png_chunk(b"IDAT", payload)
            + _png_chunk(b"IEND", b"")
        )

        actual = _decode_png_16bit_color(encoded)

        assert actual is None

    def test_compares_transparent_color_at_full_precision(self, tmp_path: Path) -> None:
        """Make exact 16-bit matches to the PNG transparency key transparent."""
        rgb = np.array([[[129, 255, 32767], [128, 255, 32767]]], dtype=np.uint16)
        encoded = _encode_png_16bit_color(rgb)
        transparency = _png_chunk(b"tRNS", struct.pack(">3H", 129, 255, 32767))
        path = tmp_path / "keyed-color.png"
        path.write_bytes(encoded[:33] + transparency + encoded[33:])
        expected = np.array(
            [[[32767, 255, 129, 0], [32767, 255, 128, 65535]]], dtype=np.uint16
        )

        actual = _imread(str(path), _IMREAD_UNCHANGED)

        assert actual is not None
        assert actual.dtype == np.uint16
        np.testing.assert_array_equal(actual, expected)

    def test_retains_pillow_image_size_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject a 16-bit color PNG exceeding Pillow's image size limit."""
        path = tmp_path / "oversize.png"
        path.write_bytes(_encode_png_16bit_color(np.zeros((2, 2, 3), np.uint16)))
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)

        with pytest.raises(Image.DecompressionBombError, match="exceeds limit"):
            _imread(str(path), _IMREAD_UNCHANGED)

    @requires_opencv
    @pytest.mark.parametrize("channels", [3, 4])
    @pytest.mark.parametrize("flags", [_IMREAD_UNCHANGED, _IMREAD_COLOR])
    def test_matches_opencv_for_filtered_color_png(
        self,
        filtered_color_png: tuple[Path, npt.NDArray[np.uint16]],
        reference_cv2: ModuleType,
        flags: int,
    ) -> None:
        """Match OpenCV's unchanged and 8-bit reads of the same filtered PNG."""
        path, _ = filtered_color_png
        expected = reference_cv2.imread(str(path), flags)

        actual = _imread(str(path), flags)

        assert actual is not None
        assert expected is not None
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
