from __future__ import annotations

import base64
import io
import warnings
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

import supervision as sv
from supervision.config import (
    DEPTH_M_DATA_FIELD,
    DISPARITY_PX_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    RELATIVE_INVERSE_DATA_FIELD,
)
from supervision.depth.core import _DATA_FIELD_BY_KIND, _Conversion
from supervision.detection.shapes.compact_mask import CompactMask
from tests.helpers import _FakeTensor

#: A stereo rig whose `fx_px * baseline_m` is 100, so 100 px of disparity is 1 m.
CAMERA = sv.DepthCamera(fx_px=1000.0, baseline_m=0.1)


def _png_bytes(
    values: np.ndarray, image_format: str = "PNG", mode: str | None = None
) -> bytes:
    """Encode an array as an image file, converted to the PIL `mode` when given."""
    image = Image.fromarray(values)
    if mode is not None:
        image = image.convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _png_base64(
    values: np.ndarray, image_format: str = "PNG", mode: str | None = None
) -> str:
    """Encode a grayscale array as a base64 PNG, as the inference server does."""
    return base64.b64encode(_png_bytes(values, image_format, mode)).decode("ascii")


#: A valid 16-bit grayscale PNG, long enough to be cut inside its header or its data.
_DEPTH_PNG = _png_bytes((np.arange(1024) * 61).astype(np.uint16).reshape(32, 32))


class _FakeDtypeTensor(_FakeTensor):
    """Fake tensor that reports its `dtype`, as a torch tensor does."""

    @property
    def dtype(self) -> np.dtype:
        """Return the dtype of the wrapped array."""
        return self._arr.dtype


class _FakeUltralyticsDepth:
    """Ultralytics-like `DepthMap` exposing a tensor in `data`."""

    def __init__(self, depth: np.ndarray) -> None:
        """Wrap the depth array in a fake tensor that reports its dtype."""
        self.data = _FakeDtypeTensor(depth)


class _FakeUltralyticsResult:
    """Ultralytics-like `Results` with an optional `depth` attribute."""

    def __init__(self, depth: np.ndarray | None) -> None:
        """Attach a depth map, or none when `depth` is None."""
        self.depth = None if depth is None else _FakeUltralyticsDepth(depth)


class _FakeBfloat16GradTensor(_FakeTensor):
    """Torch-like bfloat16 tensor with grad: `numpy()` needs `detach` and `float`."""

    def __init__(self, arr: np.ndarray, pending: frozenset[str] | None = None) -> None:
        """Wrap the array with the calls still owed before `numpy()`."""
        super().__init__(arr)
        self._pending = frozenset({"detach", "float"}) if pending is None else pending

    def detach(self) -> _FakeBfloat16GradTensor:
        """Drop the grad, as `torch.Tensor.detach` does."""
        return _FakeBfloat16GradTensor(self._arr, self._pending - {"detach"})

    def float(self) -> _FakeBfloat16GradTensor:
        """Widen to float32, as `torch.Tensor.float` does."""
        return _FakeBfloat16GradTensor(self._arr, self._pending - {"float"})

    def numpy(self) -> np.ndarray:
        """Refuse like torch while the tensor still has grad or is bfloat16."""
        if self._pending:
            raise RuntimeError(f"call {sorted(self._pending)} before numpy()")
        return self._arr


class _FakeDepthEstimatorOutput:
    """Transformers-like model output exposing `predicted_depth`."""

    def __init__(self, predicted_depth: Any) -> None:
        """Store the prediction as `predicted_depth`."""
        self.predicted_depth = predicted_depth


def _dense_masks(masks: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Return full-frame boolean masks unchanged."""
    return masks


def _uint8_masks(masks: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Return the masks as 0/1 `uint8`, which `sv.Detections` still accepts."""
    return masks.astype(np.uint8)


def _compact_masks(masks: np.ndarray, xyxy: np.ndarray) -> CompactMask:
    """Return the masks as a `sv.CompactMask` cropped to their boxes."""
    return CompactMask.from_dense(masks, xyxy, image_shape=masks.shape[1:])


class TestDepthMapInit:
    @pytest.mark.parametrize(
        ("values", "match"),
        [
            pytest.param(
                np.ones((2, 2), np.uint16), "got uint16.*scale", id="uint16-codes"
            ),
            pytest.param(np.ones((2, 2), np.int32), "got int32", id="int32"),
            pytest.param(
                np.ones((2, 2, 1), np.float32), r"\(H, W\)", id="three-dimensional"
            ),
            pytest.param(
                np.ones(5, np.float32), r"non-empty \(H, W\)", id="one-dimensional"
            ),
            pytest.param(
                np.ones((0, 0), np.float32), r"non-empty \(H, W\)", id="empty"
            ),
            pytest.param(
                np.ones((0, 5), np.float32), r"non-empty \(H, W\)", id="zero-rows"
            ),
        ],
    )
    def test_rejects_values_are_not_float_map(
        self, values: np.ndarray, match: str
    ) -> None:
        """Only non-empty 2D float values are accepted; integer codes need dividing."""
        with pytest.raises(ValueError, match=match):
            sv.DepthMap(values, kind="depth_m")

    @pytest.mark.parametrize(
        "values",
        [
            pytest.param(np.ones((2, 2), np.float16), id="float16"),
            pytest.param(np.ones((2, 2), np.float64), id="float64"),
            pytest.param([[1.0, 1.0], [1.0, 1.0]], id="nested-list"),
        ],
    )
    def test_stores_any_float_input_as_float32(self, values: Any) -> None:
        """Float16, float64 and plain float lists are all stored as float32."""
        depth_map = sv.DepthMap(values, kind="depth_m")

        assert depth_map.values.dtype == np.float32
        np.testing.assert_array_equal(depth_map.values, np.ones((2, 2)))

    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param(sv.DepthKind.DEPTH_M, id="enum-member"),
            pytest.param("depth_m", id="lower-case-string"),
            pytest.param("DEPTH_M", id="upper-case-string"),
        ],
    )
    def test_accepts_kind_as_member_or_string(self, kind: Any) -> None:
        """The kind may be a `sv.DepthKind` or its case-insensitive string value."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind=kind)

        assert depth_map.kind is sv.DepthKind.DEPTH_M

    def test_resolution_wh_is_width_first(self) -> None:
        """A map of 2 rows and 3 columns is 3 pixels wide and 2 high."""
        depth_map = sv.DepthMap(np.ones((2, 3), np.float32), kind="depth_m")

        assert depth_map.resolution_wh == (3, 2)

    @pytest.mark.parametrize(
        ("arguments", "match"),
        [
            # The kind must be one of the three depth kinds.
            pytest.param({"kind": "height"}, "Invalid depth kind", id="unknown-kind"),
            # Camera parameters must come wrapped in a `sv.DepthCamera`.
            pytest.param(
                {"kind": "depth_m", "camera": (700, 0.1)},
                "camera must be",
                id="camera-as-tuple",
            ),
            # A relative map has no metric scale, so a camera would be silently unused.
            pytest.param(
                {"kind": "relative_inverse", "camera": CAMERA},
                "camera=None",
                id="camera-on-relative-map",
            ),
        ],
    )
    def test_rejects_invalid_kind_or_camera(
        self, arguments: dict[str, Any], match: str
    ) -> None:
        """An unknown kind or a camera that cannot apply is refused."""
        with pytest.raises(ValueError, match=match):
            sv.DepthMap(np.ones((2, 2), np.float32), **arguments)


class TestDepthCamera:
    @pytest.mark.parametrize(
        "parameters",
        [
            pytest.param({"fx_px": 0.0, "baseline_m": 0.1}, id="zero-focal"),
            pytest.param({"fx_px": 700.0, "baseline_m": -0.1}, id="negative-baseline"),
            pytest.param(
                {"fx_px": 700.0, "baseline_m": 0.1, "doffs_px": float("nan")},
                id="nan-doffs",
            ),
            pytest.param({"fx_px": "700", "baseline_m": 0.1}, id="string-focal"),
            pytest.param({"fx_px": None, "baseline_m": 0.1}, id="missing-focal"),
            pytest.param(
                {"fx_px": float("inf"), "baseline_m": 0.1}, id="infinite-focal"
            ),
            pytest.param({"fx_px": 700.0, "baseline_m": 0.0}, id="zero-baseline"),
            pytest.param(
                {"fx_px": 700.0, "baseline_m": float("inf")}, id="infinite-baseline"
            ),
            pytest.param(
                {"fx_px": 700.0, "baseline_m": 0.1, "doffs_px": float("inf")},
                id="infinite-doffs",
            ),
            pytest.param({"fx_px": True, "baseline_m": 0.1}, id="bool-focal"),
        ],
    )
    def test_rejects_invalid_parameters(self, parameters: dict[str, Any]) -> None:
        """Fields are numbers; focal length and baseline positive, offsets finite."""
        with pytest.raises(ValueError, match="DepthCamera"):
            sv.DepthCamera(**parameters)

    def test_doffs_defaults_to_zero(self) -> None:
        """A camera without `doffs_px` has aligned principal points."""
        camera = sv.DepthCamera(fx_px=700.0, baseline_m=0.1)

        assert camera.doffs_px == 0.0

    def test_stores_numpy_numbers_as_plain_floats(self) -> None:
        """NumPy scalars and integers are accepted and stored as Python floats."""
        camera = sv.DepthCamera(
            fx_px=np.float32(700), baseline_m=np.float64(0.5), doffs_px=3
        )

        assert [
            type(v) for v in (camera.fx_px, camera.baseline_m, camera.doffs_px)
        ] == [float, float, float]
        assert camera == sv.DepthCamera(fx_px=700.0, baseline_m=0.5, doffs_px=3.0)

    def test_accepts_negative_doffs(self) -> None:
        """A negative `doffs_px` is a valid calibration."""
        camera = sv.DepthCamera(fx_px=700.0, baseline_m=0.1, doffs_px=-12.5)

        assert camera.doffs_px == -12.5

    def test_is_immutable(self) -> None:
        """A camera is frozen, so a map and its resized copies can share it safely."""
        camera = sv.DepthCamera(fx_px=700.0, baseline_m=0.1)

        with pytest.raises(FrozenInstanceError):
            camera.fx_px = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        pytest.param(
            "disparity_px", [False, False, False, False, True], id="disparity"
        ),
        pytest.param("depth_m", [False, False, False, False, True], id="depth"),
        pytest.param(
            "relative_inverse",
            [False, False, False, True, True],
            id="relative-keeps-zero",
        ),
    ],
)
def test_depth_map_valid_mask_float_no_depth_rules_per_kind(
    kind: str, expected: list[bool]
) -> None:
    """Non-finite values never hold depth; zero is depth only for relative maps."""
    values = np.array([[np.nan, np.inf, -1.0, 0.0, 2.0]], dtype=np.float32)

    valid = sv.DepthMap(values, kind=kind).valid_mask

    assert valid.tolist() == [expected]


class TestDepthMapToFloat:
    def test_returns_copy(self) -> None:
        """Changing the result leaves the map untouched."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind="depth_m")

        depth_map.to_float()[0, 0] = 5.0

        assert depth_map.values[0, 0] == 1.0

    def test_marks_no_depth_as_nan_by_default(self) -> None:
        """Without `no_depth_value`, pixels without depth become NaN in float32."""
        values = np.array([[np.nan, np.inf, -1.0, 0.0, 2.0]], dtype=np.float32)

        result = sv.DepthMap(values, kind="disparity_px").to_float()

        assert result.dtype == np.float32
        assert np.isnan(result).tolist() == [[True, True, True, True, False]]

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            pytest.param("disparity_px", [9.0, 9.0, 9.0, 9.0, 2.0], id="disparity"),
            pytest.param(
                "relative_inverse", [9.0, 9.0, 9.0, 0.0, 2.0], id="relative-keeps-zero"
            ),
        ],
    )
    def test_writes_given_value_where_there_is_no_depth(
        self, kind: str, expected: list[float]
    ) -> None:
        """`no_depth_value` replaces exactly the pixels `valid_mask` rejects."""
        values = np.array([[np.nan, np.inf, -1.0, 0.0, 2.0]], dtype=np.float32)

        result = sv.DepthMap(values, kind=kind).to_float(no_depth_value=9.0)

        assert result.tolist() == [expected]


class _FakeLMMInferenceResponse:
    """Inference-like in-process response holding the depth in a `response` dict."""

    def __init__(self, normalized_depth: np.ndarray) -> None:
        """Hold the depth under `response`, as Inference's depth models return it."""
        self.response = {"normalized_depth": normalized_depth}


class TestDepthMapFromInference:
    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            pytest.param(
                {"normalized_depth": [[0.0, 0.5], [1.0, 0.25]]},
                [[0.0, 0.5], [1.0, 0.25]],
                id="json",
            ),
            pytest.param(
                {
                    "normalized_depth": _png_base64(
                        np.array([[0, 65535], [32768, 0]], dtype=np.uint16)
                    ),
                    "depth_map_format": "png16",
                },
                [[0.0, 1.0], [32768 / 65535, 0.0]],
                id="png16",
            ),
            pytest.param(
                {
                    "normalized_depth": _png_base64(
                        np.array([[0, 255], [51, 0]], dtype=np.uint8)
                    ),
                    "depth_map_format": "png8",
                },
                [[0.0, 1.0], [0.2, 0.0]],
                id="png8",
            ),
            pytest.param(
                SimpleNamespace(normalized_depth=[[0.0, 0.5]]),
                [[0.0, 0.5]],
                id="response-object",
            ),
            pytest.param(
                {"normalized_depth": [[[0.0, 0.5], [1.0, 0.25]]]},
                [[0.0, 0.5], [1.0, 0.25]],
                id="json-with-leading-unit-axis",
            ),
            pytest.param(
                {"normalized_depth": _FakeBfloat16GradTensor(np.array([[0.0, 0.5]]))},
                [[0.0, 0.5]],
                id="tensor",
            ),
        ],
    )
    def test_loads_every_depth_map_format(
        self, result: Any, expected: list[list[float]]
    ) -> None:
        """Json, png16, png8, response objects and tensors load as relative depth."""
        depth_map = sv.DepthMap.from_inference(result)

        assert depth_map.kind is sv.DepthKind.RELATIVE_INVERSE
        assert depth_map.valid_mask.all()
        np.testing.assert_allclose(depth_map.to_float(), expected, rtol=1e-6)

    def test_loads_json_null_as_pixel_without_depth(self) -> None:
        """A `null` in a json depth map, how JSON spells NaN, is no depth."""
        result = {"normalized_depth": [[None, 0.5]]}

        depth_map = sv.DepthMap.from_inference(result)

        assert depth_map.valid_mask.tolist() == [[False, True]]
        np.testing.assert_array_equal(depth_map.to_float(), [[np.nan, 0.5]])

    def test_unwraps_in_process_model_response(self) -> None:
        """`get_model(...).infer(image)[0]` keeps its depth in a `response` dict."""
        result = _FakeLMMInferenceResponse(np.array([[0.0, 1.0]], dtype=np.float32))

        depth_map = sv.DepthMap.from_inference(result)

        np.testing.assert_array_equal(depth_map.to_float(), [[0.0, 1.0]])

    @pytest.mark.parametrize(
        ("result", "match"),
        [
            pytest.param([{"normalized_depth": [[0.0]]}], "single result", id="list"),
            pytest.param({"predictions": []}, "normalized_depth", id="no-depth"),
            pytest.param(object(), "normalized_depth", id="not-depth-result"),
            pytest.param(
                {"normalized_depth": np.ones((2, 2), np.int32)},
                "int32",
                id="integer-dtype",
            ),
            pytest.param(
                {"normalized_depth": _png_base64(np.zeros((2, 2, 3), dtype=np.uint8))},
                "grayscale",
                id="rgb-png",
            ),
            pytest.param(
                {"normalized_depth": _png_base64(np.zeros((2, 2, 2), np.uint8))},
                "grayscale",
                id="gray-alpha-png",
            ),
            pytest.param(
                {"normalized_depth": _png_base64(np.zeros((2, 2), np.uint8), mode="P")},
                "grayscale",
                id="palette-png",
            ),
            pytest.param({"normalized_depth": "@@@@"}, "base64", id="invalid-base64"),
            pytest.param(
                {"normalized_depth": base64.b64encode(b"not a png").decode()},
                "decodable",
                id="undecodable-png",
            ),
            pytest.param(
                {"normalized_depth": _png_base64(np.zeros((2, 2), np.uint8), "JPEG")},
                "must be a PNG",
                id="jpeg",
            ),
        ],
    )
    def test_rejects_invalid_results(self, result: Any, match: str) -> None:
        """Lists, results without depth and non-grayscale or non-PNG images fail."""
        with pytest.raises(ValueError, match=match):
            sv.DepthMap.from_inference(result)


class TestDepthMapFromUltralytics:
    def test_loads_metric_depth(self) -> None:
        """YOLO26 depth is metric, and its 0 pixels are no depth."""
        result = _FakeUltralyticsResult(np.array([[0.0, 2.5]], dtype=np.float32))

        depth_map = sv.DepthMap.from_ultralytics(result)

        assert depth_map.kind is sv.DepthKind.DEPTH_M
        np.testing.assert_array_equal(depth_map.to_float(), [[np.nan, 2.5]])

    def test_loads_raw_array_without_data_attribute(self) -> None:
        """A `depth` holding the metres directly, not wrapped in `.data`, also loads."""
        result = SimpleNamespace(depth=np.array([[0.0, 2.5]], dtype=np.float32))

        depth_map = sv.DepthMap.from_ultralytics(result)

        np.testing.assert_array_equal(depth_map.to_float(), [[np.nan, 2.5]])

    @pytest.mark.parametrize(
        ("result", "match"),
        [
            pytest.param(_FakeUltralyticsResult(None), "no depth map", id="no-depth"),
            pytest.param(
                _FakeUltralyticsResult(np.ones((2, 1, 2, 2), np.float32)),
                "single",
                id="batch-of-maps",
            ),
            pytest.param(
                _FakeUltralyticsResult(np.ones((2, 2), np.int32)),
                "int32",
                id="integer-dtype",
            ),
            pytest.param(
                SimpleNamespace(depth=np.ones((2, 2), np.uint16)),
                "uint16",
                id="unwrapped-integer-array",
            ),
            pytest.param(
                [_FakeUltralyticsResult(np.ones((2, 2), np.float32))],
                r"single result.*results\[0\]",
                id="list-of-results",
            ),
        ],
    )
    def test_rejects_invalid_results(self, result: Any, match: str) -> None:
        """Results without depth, batches, integer maps and lists are refused."""
        with pytest.raises(ValueError, match=match):
            sv.DepthMap.from_ultralytics(result)


class TestDepthMapFromTransformers:
    @pytest.mark.parametrize(
        "result",
        [
            pytest.param(
                {"predicted_depth": _FakeTensor(np.ones((1, 2, 3)))}, id="pipeline"
            ),
            pytest.param(
                _FakeDepthEstimatorOutput(np.ones((1, 1, 2, 3))), id="model-output"
            ),
            pytest.param(
                _FakeDepthEstimatorOutput(_FakeBfloat16GradTensor(np.ones((1, 2, 3)))),
                id="bfloat16-output-with-grad",
            ),
        ],
    )
    def test_loads_predicted_depth_with_given_kind(self, result: Any) -> None:
        """predicted_depth is squeezed to (H, W) and takes the given kind."""
        depth_map = sv.DepthMap.from_transformers(result, kind="relative_inverse")

        assert depth_map.kind is sv.DepthKind.RELATIVE_INVERSE
        assert depth_map.resolution_wh == (3, 2)

    @pytest.mark.parametrize(
        ("result", "match"),
        [
            pytest.param(
                [{"predicted_depth": np.ones((2, 2))}], "single result", id="list"
            ),
            pytest.param({"depth": None}, "no 'predicted_depth'", id="no-depth"),
            pytest.param({"predicted_depth": np.ones((2, 2, 2))}, "single", id="batch"),
            pytest.param(
                {"predicted_depth": np.ones((2, 2), np.int32)},
                "int32",
                id="integer-dtype",
            ),
        ],
    )
    def test_rejects_invalid_results(self, result: Any, match: str) -> None:
        """Lists, batches and results without predicted_depth are refused."""
        with pytest.raises(ValueError, match=match):
            sv.DepthMap.from_transformers(result, kind="depth_m")


def _write_pfm(
    path: Any, values: np.ndarray, little_endian: bool, scale: float = 1.0
) -> None:
    """Write a grayscale PFM, rows bottom to top; the byte order is the scale sign."""
    height, width = values.shape
    signed_scale = -scale if little_endian else scale
    dtype = "<f4" if little_endian else ">f4"
    header = f"Pf\n{width} {height}\n{signed_scale}\n".encode()
    path.write_bytes(header + values[::-1].astype(dtype).tobytes())


class TestDepthMapFromFiles:
    def test_from_png16_divides_by_scale(self, tmp_path: Any) -> None:
        """A KITTI-style PNG loads as float32 code / scale, with NaN for code 0."""
        codes = np.array([[0, 256], [5120, 65535]], dtype=np.uint16)
        Image.fromarray(codes).save(tmp_path / "kitti.png")

        depth_map = sv.DepthMap.from_png16(
            tmp_path / "kitti.png", scale=256, kind="disparity_px"
        )

        assert depth_map.values.dtype == np.float32
        np.testing.assert_array_equal(
            depth_map.values, [[np.nan, 1.0], [20.0, 65535 / 256]]
        )

    @pytest.mark.parametrize(
        ("codes", "image_format", "match"),
        [
            pytest.param(np.zeros((2, 2), np.uint8), "PNG", "16-bit", id="8-bit-png"),
            pytest.param(
                np.zeros((2, 2), np.uint16), "TIFF", "16-bit", id="16-bit-tiff"
            ),
            pytest.param(np.zeros((2, 2), np.uint8), "JPEG", "16-bit", id="jpeg"),
            pytest.param(np.zeros((2, 2, 4), np.uint8), "PNG", "16-bit", id="rgba-png"),
        ],
    )
    def test_from_png16_rejects_files_are_not_16_bit_grayscale_pngs(
        self, tmp_path: Any, codes: np.ndarray, image_format: str, match: str
    ) -> None:
        """TIFF, JPEG, RGBA and 8-bit files are refused even when named `.png`."""
        (tmp_path / "depth.png").write_bytes(_png_bytes(codes, image_format))

        with pytest.raises(ValueError, match=match):
            sv.DepthMap.from_png16(tmp_path / "depth.png", scale=256, kind="depth_m")

    @pytest.mark.parametrize(
        "scale",
        [
            pytest.param(0, id="zero"),
            pytest.param(-256, id="negative"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
            pytest.param(1e-50, id="too-small-for-float32"),
            pytest.param(1e39, id="too-large-for-float32"),
            pytest.param("256", id="string"),
            pytest.param(True, id="bool"),
        ],
    )
    def test_from_png16_rejects_scale_is_not_float32_safe_positive_number(
        self, tmp_path: Any, scale: Any
    ) -> None:
        """The scale must be a positive, finite number that float32 can divide by."""
        Image.fromarray(np.ones((2, 2), np.uint16)).save(tmp_path / "depth.png")

        with pytest.raises(ValueError, match="scale"):
            sv.DepthMap.from_png16(tmp_path / "depth.png", scale=scale, kind="depth_m")

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"not a png", id="garbage"),
            pytest.param(b"", id="empty"),
            pytest.param(_DEPTH_PNG[:20], id="header-cut"),
            pytest.param(_DEPTH_PNG[: len(_DEPTH_PNG) // 2], id="data-cut"),
        ],
    )
    def test_from_png16_wraps_unreadable_files_in_value_error(
        self, tmp_path: Any, content: bytes
    ) -> None:
        """A corrupt or truncated PNG raises `ValueError`, not a Pillow error."""
        (tmp_path / "depth.png").write_bytes(content)

        with pytest.raises(ValueError, match="PNG"):
            sv.DepthMap.from_png16(tmp_path / "depth.png", scale=256, kind="depth_m")

    def test_from_png16_scale_and_kind_are_keyword_only(self, tmp_path: Any) -> None:
        """`scale` and `kind` are keyword-only, so they cannot be swapped."""
        path = tmp_path / "depth.png"
        Image.fromarray(np.ones((2, 2), np.uint16)).save(path)

        with pytest.raises(TypeError):
            sv.DepthMap.from_png16(path, 256, "depth_m")  # type: ignore[call-arg]

    def test_from_pfm_takes_kind_by_keyword_only(self, tmp_path: Any) -> None:
        """`kind` is keyword-only, so a stray second argument is not read as one."""
        path = tmp_path / "disp0.pfm"
        _write_pfm(path, np.ones((2, 2), np.float32), True)

        with pytest.raises(TypeError):
            sv.DepthMap.from_pfm(path, "depth_m")  # type: ignore[call-arg]

    def test_from_png16_raises_file_not_found_for_missing_file(
        self, tmp_path: Any
    ) -> None:
        """A path that does not exist stays a `FileNotFoundError`."""
        with pytest.raises(FileNotFoundError):
            sv.DepthMap.from_png16(tmp_path / "gone.png", scale=256, kind="depth_m")

    @pytest.mark.parametrize(
        ("little_endian", "scale"),
        [
            pytest.param(True, 1.0, id="little-endian"),
            pytest.param(False, 1.0, id="big-endian"),
            pytest.param(True, 0.25, id="little-endian-small-scale"),
            pytest.param(False, 100.0, id="big-endian-large-scale"),
        ],
    )
    def test_from_pfm_reads_rows_top_first_in_either_byte_order(
        self, tmp_path: Any, little_endian: bool, scale: float
    ) -> None:
        """Rows are flipped, the scale sign picks the byte order, +inf is no depth.

        The scale magnitude is not applied, and the kind defaults to disparity.
        """
        values = np.array([[1.0, 2.0, np.inf], [3.0, 4.0, 5.5]], dtype=np.float32)
        _write_pfm(tmp_path / "disp0.pfm", values, little_endian, scale)

        depth_map = sv.DepthMap.from_pfm(tmp_path / "disp0.pfm")

        np.testing.assert_array_equal(depth_map.values, values)
        assert depth_map.kind is sv.DepthKind.DISPARITY_PX
        assert depth_map.valid_mask.tolist() == [[True, True, False], [True] * 3]

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(
                b"Pf\n1 2\n1.0\n\x3f\x80\x00\x00\x40\x00\x00\x00", id="big-endian"
            ),
            pytest.param(
                b"Pf\n1 2\n-1.0\n\x00\x00\x80\x3f\x00\x00\x00\x40", id="little-endian"
            ),
        ],
    )
    def test_from_pfm_reads_literal_file_bytes_bottom_row_first(
        self, tmp_path: Any, content: bytes
    ) -> None:
        """A PFM written by hand stores 1.0 in its bottom row and 2.0 in its top row.

        The bytes are spelled out rather than written by `_write_pfm`, so a reader and a
        writer that misread the format the same way cannot cancel each other out.
        """
        (tmp_path / "file.pfm").write_bytes(content)

        depth_map = sv.DepthMap.from_pfm(tmp_path / "file.pfm")

        np.testing.assert_array_equal(depth_map.values, [[2.0], [1.0]])

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            pytest.param(b"PF\n1 1\n-1.0\n" + b"\0" * 12, "colour", id="colour"),
            pytest.param(b"P6\n1 1\n255\n\0\0\0", "not a PFM", id="ppm"),
            pytest.param(b"Pf\n2 2\n-1.0\n\0\0\0\0", "truncated", id="truncated"),
            pytest.param(b"Pf\n2 2", "incomplete", id="incomplete-header"),
            pytest.param(b"Pf\n1 1\n0\n\0\0\0\0", "scale", id="zero-scale"),
            pytest.param(b"Pf\n1 1\nnan\n\0\0\0\0", "scale", id="nan-scale"),
            pytest.param(
                b"Pf\n1 1\n-1.0", "incomplete|truncated", id="missing-scale-newline"
            ),
            pytest.param(b"Pf\n1 1\n", "incomplete|truncated", id="missing-scale-line"),
        ],
    )
    def test_from_pfm_rejects_other_files(
        self, tmp_path: Any, content: bytes, match: str
    ) -> None:
        """Only complete grayscale PFMs are depth maps."""
        (tmp_path / "file.pfm").write_bytes(content)

        with pytest.raises(ValueError, match=match):
            sv.DepthMap.from_pfm(tmp_path / "file.pfm")


class TestDepthMapConversion:
    def test_disparity_to_depth_uses_camera_and_doffs(self) -> None:
        """Depth is fx * B / (d + doffs); zero disparity is no depth."""
        camera = sv.DepthCamera(fx_px=1000.0, baseline_m=0.1, doffs_px=10.0)
        disparity = np.array([[0.0, 10.0, 40.0]], dtype=np.float32)

        depth = sv.DepthMap(disparity, kind="disparity_px", camera=camera).to_depth()

        assert depth.kind is sv.DepthKind.DEPTH_M
        np.testing.assert_allclose(depth.to_float(), [[np.nan, 5.0, 2.0]])

    @pytest.mark.parametrize(
        ("doffs_px", "disparity", "expected"),
        [
            pytest.param(0.0, 50.0, 2.0, id="plain"),
            pytest.param(-5.0, 10.0, 20.0, id="negative-doffs-positive-sum"),
            pytest.param(-5.0, 5.0, np.nan, id="sum-is-zero"),
            pytest.param(-5.0, 2.0, np.nan, id="sum-is-negative"),
            pytest.param(5.0, 0.0, np.nan, id="zero-disparity-is-no-depth"),
            pytest.param(0.0, -1.0, np.nan, id="negative-disparity"),
            pytest.param(0.0, np.inf, np.nan, id="infinite-disparity"),
            pytest.param(0.0, np.nan, np.nan, id="nan-disparity"),
        ],
    )
    def test_disparity_without_positive_distance_is_no_depth(
        self, doffs_px: float, disparity: float, expected: float
    ) -> None:
        """Depth is fx * B / (d + doffs), and only a positive distance is kept.

        The camera stays on the converted map, so it can still be resized.
        """
        camera = sv.DepthCamera(fx_px=1000.0, baseline_m=0.1, doffs_px=doffs_px)
        depth_map = sv.DepthMap(
            np.array([[disparity]], np.float32), kind="disparity_px", camera=camera
        )

        depth = depth_map.to_depth()

        np.testing.assert_array_equal(depth.to_float(), [[expected]])
        assert depth.camera == camera

    @pytest.mark.parametrize(
        ("kind", "camera"),
        [
            pytest.param("relative_inverse", None, id="relative"),
            pytest.param("disparity_px", None, id="disparity-without-camera"),
        ],
    )
    def test_raises_when_conversion_is_impossible(
        self, kind: str, camera: sv.DepthCamera | None
    ) -> None:
        """Metric depth needs disparity with a camera."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind=kind, camera=camera)

        with pytest.raises(ValueError, match="Cannot"):
            depth_map.to_depth()

    def test_same_kind_returns_map_itself(self) -> None:
        """Asking for the kind a map already has returns it unchanged."""
        depth_map = sv.DepthMap(np.full((2, 2), 7.0, np.float32), kind="depth_m")

        assert depth_map.to_depth() is depth_map


class TestDepthMapResize:
    @pytest.mark.parametrize(
        ("values", "resolution_wh", "expected"),
        [
            pytest.param(
                [[1, 2, 3, 4, 5, 6, 7, 8]],
                (4, 1),
                [[2, 4, 6, 8]],
                id="row-halved",
            ),
            pytest.param(
                [[1, 2, 3, 4, 5, 6, 7, 8]], (3, 1), [[2, 5, 7]], id="row-to-three"
            ),
            pytest.param(
                [[1, 2, 3, 4]], (8, 1), [[1, 1, 2, 2, 3, 3, 4, 4]], id="row-grown"
            ),
            pytest.param(
                [[1], [2], [3], [4], [5], [6], [7], [8]],
                (1, 4),
                [[2], [4], [6], [8]],
                id="column-halved",
            ),
            pytest.param([[1, 2, 3, 4, 5, 6, 7, 8]], (1, 1), [[5]], id="row-to-pixel"),
            pytest.param([[7]], (2, 2), [[7, 7], [7, 7]], id="pixel-grown"),
            pytest.param(
                [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
                (2, 2),
                [[6, 8], [14, 16]],
                id="grid-halved",
            ),
        ],
    )
    def test_nearest_takes_pixel_under_each_target_centre(
        self,
        values: list[list[float]],
        resolution_wh: tuple[int, int],
        expected: list[list[float]],
    ) -> None:
        """Each target pixel takes the source pixel under its centre, on both axes.

        The values count up, so sampling one pixel off, or along the wrong axis, would
        give other numbers than a constant map would.
        """
        depth_map = sv.DepthMap(np.array(values, dtype=np.float32), kind="depth_m")

        resized = depth_map.resize(resolution_wh)

        np.testing.assert_array_equal(resized.values, expected)

    @pytest.mark.parametrize(
        ("values", "resolution_wh", "expected"),
        [
            pytest.param(
                [[2, 4, 6, 8, 10, 12, 14, 16]],
                (4, 1),
                [[2, 4, 6, 8]],
                id="width-halved",
            ),
            pytest.param([[2, 4]], (4, 1), [[4, 4, 8, 8]], id="width-doubled"),
            pytest.param([[2], [4]], (1, 4), [[2], [2], [4], [4]], id="height-only"),
            pytest.param(
                [[10 * row + col for col in range(8)] for row in range(4)],
                (4, 8),
                np.repeat(
                    [
                        [0.5, 1.5, 2.5, 3.5],
                        [5.5, 6.5, 7.5, 8.5],
                        [10.5, 11.5, 12.5, 13.5],
                        [15.5, 16.5, 17.5, 18.5],
                    ],
                    2,
                    axis=0,
                ),
                id="width-halved-height-doubled",
            ),
        ],
    )
    def test_disparity_scales_with_width_ratio_only(
        self,
        values: list[list[float]],
        resolution_wh: tuple[int, int],
        expected: list[list[float]],
    ) -> None:
        """Disparity is in map pixels: it follows the width ratio, not the height."""
        depth_map = sv.DepthMap(np.array(values, dtype=np.float32), "disparity_px")

        resized = depth_map.resize(resolution_wh)

        np.testing.assert_array_equal(resized.values, expected)

    @pytest.mark.parametrize("method", ["nearest", "foreground"])
    @pytest.mark.parametrize("kind", ["depth_m", "disparity_px"])
    def test_camera_scales_with_width_ratio_only(self, kind: str, method: str) -> None:
        """Halving the width halves the camera's pixel parameters; height is moot."""
        camera = sv.DepthCamera(fx_px=800.0, baseline_m=0.1, doffs_px=2.0)
        depth_map = sv.DepthMap(np.ones((4, 8), np.float32), kind=kind, camera=camera)

        resized = depth_map.resize((4, 8), method=method)

        assert resized.resolution_wh == (4, 8)
        assert resized.camera == sv.DepthCamera(
            fx_px=400.0, baseline_m=0.1, doffs_px=1.0
        )

    @pytest.mark.parametrize(
        ("kind", "values", "resolution_wh", "expected"),
        [
            pytest.param(
                "disparity_px",
                [[np.nan, 4.0, 1.0, 1.0]],
                (2, 1),
                [[2.0, 0.5]],
                id="disparity-keeps-largest",
            ),
            pytest.param(
                "depth_m",
                [[0.0, 4.0, 3.0, 9.0]],
                (2, 1),
                [[4.0, 3.0]],
                id="depth-keeps-smallest",
            ),
            pytest.param(
                "relative_inverse",
                [[np.nan, np.nan, 0.0, 0.5]],
                (2, 1),
                [[np.nan, 0.5]],
                id="all-hole-block-stays-hole",
            ),
            pytest.param(
                "depth_m",
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] * 2,
                (2, 2),
                [[1.0, 3.0], [1.0, 3.0]],
                id="depth-grid-keeps-smallest",
            ),
            pytest.param(
                "relative_inverse",
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] * 2,
                (2, 2),
                [[6.0, 8.0], [6.0, 8.0]],
                id="relative-grid-keeps-largest",
            ),
            pytest.param(
                "relative_inverse",
                [[np.nan, np.inf], [3.0, 2.0]],
                (1, 1),
                [[3.0]],
                id="nan-and-inf-never-win",
            ),
            pytest.param(
                "relative_inverse",
                [[np.nan, np.inf], [np.inf, np.nan]],
                (1, 1),
                [[np.nan]],
                id="block-of-nan-and-inf-is-hole",
            ),
            pytest.param(
                "relative_inverse",
                [[1.0], [4.0], [2.0], [3.0]],
                (1, 2),
                [[4.0], [3.0]],
                id="column-pooled",
            ),
            pytest.param(
                "relative_inverse",
                [[1.0, 4.0, 2.0, 3.0]],
                (1, 1),
                [[4.0]],
                id="row-pooled-to-one-pixel",
            ),
            # An axis that grows has nothing to pool and repeats pixels.
            pytest.param(
                "depth_m",
                [[1.0, 2.0]],
                (4, 2),
                [[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]],
                id="growing-axis-repeats-pixels",
            ),
        ],
    )
    def test_foreground_keeps_nearest_valid_value(
        self,
        kind: str,
        values: list[list[float]],
        resolution_wh: tuple[int, int],
        expected: list[list[float]],
    ) -> None:
        """Foreground pooling picks the nearest valid value and never blends holes."""
        depth_map = sv.DepthMap(np.array(values, dtype=np.float32), kind=kind)

        resized = depth_map.resize(resolution_wh, method="foreground")

        np.testing.assert_array_equal(resized.to_float(), expected)

    @pytest.mark.parametrize(
        ("resolution_wh", "method", "match"),
        [
            pytest.param(
                (2.5, 2), "nearest", "positive integers", id="fractional-width"
            ),
            pytest.param(None, "nearest", "positive integers", id="none-resolution"),
            pytest.param((4,), "nearest", "positive integers", id="one-side"),
            pytest.param((2, 2), "bilinear", "Unknown resize method", id="bilinear"),
        ],
    )
    def test_rejects_invalid_arguments(
        self, resolution_wh: Any, method: str, match: str
    ) -> None:
        """Sizes must be positive and methods known."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind="depth_m")

        with pytest.raises(ValueError, match=match):
            depth_map.resize(resolution_wh, method=method)


class TestDepthMapCrop:
    def test_crops_values_and_keeps_camera(self) -> None:
        """The crop keeps the values inside the box and the same camera."""
        values = np.arange(20, dtype=np.float32).reshape(4, 5) + 1
        camera = sv.DepthCamera(fx_px=100.0, baseline_m=0.1)
        depth_map = sv.DepthMap(values, kind="depth_m", camera=camera)

        cropped = depth_map.crop((1, 1, 3, 4))

        np.testing.assert_array_equal(cropped.values, values[1:4, 1:3])
        assert cropped.camera == camera

    @pytest.mark.parametrize(
        ("xyxy", "rows", "columns"),
        [
            pytest.param((3, 2, 8, 9), (2, 4), (3, 5), id="past-right-and-bottom"),
            pytest.param((-2, -3, 2, 2), (0, 2), (0, 2), id="before-top-and-left"),
            pytest.param((-9, -9, 99, 99), (0, 4), (0, 5), id="covering-map"),
            pytest.param(
                (0.4, 0.6, 2.6, 3.4), (1, 3), (0, 3), id="rounded-not-floored"
            ),
        ],
    )
    def test_clips_and_rounds_box_to_map(
        self, xyxy: tuple[float, ...], rows: tuple[int, int], columns: tuple[int, int]
    ) -> None:
        """A box is rounded to whole pixels and clipped to the map, as in crop_image."""
        values = np.arange(20, dtype=np.float32).reshape(4, 5) + 1
        depth_map = sv.DepthMap(values, kind="depth_m")

        cropped = depth_map.crop(xyxy)

        np.testing.assert_array_equal(
            cropped.values, values[rows[0] : rows[1], columns[0] : columns[1]]
        )

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param((10, 10, 20, 20), id="past-bottom-right"),
            pytest.param((-5, -5, -1, -1), id="before-top-left"),
            pytest.param((2, 2, 2, 3), id="zero-width"),
            pytest.param((2, 2, 3, 2), id="zero-height"),
            pytest.param((3, 3, 1, 1), id="inverted"),
        ],
    )
    def test_raises_for_box_without_area_on_map(self, xyxy: tuple[float, ...]) -> None:
        """A box that misses the map or has no area has nothing to crop."""
        depth_map = sv.DepthMap(np.ones((4, 4), np.float32), kind="depth_m")

        with pytest.raises(ValueError, match="does not overlap"):
            depth_map.crop(xyxy)

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param((np.nan, 0, 10, 10), id="nan-x-min"),
            pytest.param((0, 0, np.inf, 2), id="infinite-x-max"),
        ],
    )
    def test_raises_for_box_is_not_finite(self, xyxy: tuple[float, ...]) -> None:
        """A non-finite coordinate is rejected instead of cast to an arbitrary pixel."""
        depth_map = sv.DepthMap(np.ones((4, 4), np.float32), kind="depth_m")

        with pytest.raises(ValueError, match="finite"):
            depth_map.crop(xyxy)


class TestDepthMapValueAt:
    @pytest.mark.parametrize(
        ("x", "y", "resolution_wh", "expected"),
        [
            pytest.param(2.99, 0.5, None, 10.0, id="inside-pixel"),
            pytest.param(1.0, 0.0, None, None, id="no-depth"),
            pytest.param(3.0, 0.0, None, None, id="right-edge"),
            pytest.param(-0.5, 0.0, None, None, id="left-of-map"),
            pytest.param(float("nan"), 0.0, None, None, id="nan-x"),
            pytest.param(float("inf"), 0.0, None, None, id="infinite-x"),
            pytest.param(-1e-9, 0.0, None, None, id="just-left-of-map"),
            pytest.param(-0.0, 0.0, None, 10.0, id="negative-zero"),
            pytest.param(0.5, 1.99, (6, 2), 10.0, id="scaled-hit-near-bottom"),
            pytest.param(
                np.array(np.float32(1.5), dtype=object),
                np.array(np.int64(1), dtype=object),
                (6, 2),
                10.0,
                id="scaled-object-array-coordinates",
            ),
            pytest.param(5.99, 0.0, (6, 2), 10.0, id="scaled-last-pixel"),
            pytest.param(2.0, 0.0, (6, 2), None, id="scaled-no-depth"),
            pytest.param(
                np.nextafter(np.longdouble(2), np.longdouble(0)),
                0.0,
                (6, 2),
                10.0,
                id="longdouble-before-pixel-boundary",
            ),
            pytest.param(6.0, 0.0, (6, 2), None, id="scaled-right-edge"),
            pytest.param(47.0, 0.0, (47, 1), None, id="scaled-right-edge-roundoff"),
            pytest.param(0.0, 2.0, (6, 2), None, id="scaled-bottom-edge"),
            pytest.param(
                3.6666666666666665, 0.0, (11, 1), 10.0, id="just-before-boundary"
            ),
        ],
    )
    def test_reads_value_under_point(
        self,
        x: float,
        y: float,
        resolution_wh: tuple[int, int] | None,
        expected: float | None,
    ) -> None:
        """The pixel under the point is read; holes and outside points give None."""
        disparity = np.array([[10.0, np.nan, 10.0]], dtype=np.float32)
        depth_map = sv.DepthMap(disparity, kind="disparity_px")

        value = depth_map.value_at(x, y, resolution_wh=resolution_wh)

        assert value == expected

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            pytest.param(24.5, 0.5, id="python-floats"),
            pytest.param(np.array(24.5), 0.5, id="zero-dimensional-x"),
            pytest.param(24.5, np.array(0.5), id="zero-dimensional-y"),
        ],
    )
    def test_pixel_centre_matches_nearest_resize(self, x: float, y: float) -> None:
        """A target pixel centred on a source boundary samples the next pixel."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0]], np.float32), kind="depth_m")
        expected = depth_map.resize((49, 1)).values[0, 24]

        value = depth_map.value_at(x, y, resolution_wh=(49, 1))

        assert value == expected

    @pytest.mark.parametrize(
        ("x", "expected"),
        [
            pytest.param(np.float64(2**53), 3.0, id="numpy-float-inside"),
            pytest.param(2**53 + 1, None, id="exact-right-edge"),
            pytest.param(np.array(2**53 + 1), None, id="zero-dimensional-right-edge"),
            pytest.param(
                np.array(np.int64(2**53 + 1), dtype=object),
                None,
                id="object-array-exact-right-edge",
            ),
        ],
    )
    def test_reads_value_near_large_resolution_edge(
        self, x: float, expected: float | None
    ) -> None:
        """A NumPy scalar immediately inside a large integer edge stays in bounds."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0, 3.0]], np.float32), kind="depth_m")

        value = depth_map.value_at(x, 0, resolution_wh=(2**53 + 1, 1))

        assert value == expected

    @pytest.mark.parametrize(
        "resolution_wh",
        [
            pytest.param((0, 1), id="zero-width"),
            pytest.param((-3, 1), id="negative-width"),
            pytest.param((3, 0), id="zero-height"),
            pytest.param((3, -1), id="negative-height"),
            pytest.param((3, None), id="none-height"),
            pytest.param((None, 2), id="none-width"),
            pytest.param((float("inf"), 2), id="infinite-width"),
            pytest.param((2.0, 2), id="float-width"),
            pytest.param((True, 2), id="bool-width"),
        ],
    )
    def test_rejects_resolution_is_not_positive_integers(
        self, resolution_wh: tuple[Any, Any]
    ) -> None:
        """Only positive integer sizes have pixels to map the point from."""
        depth_map = sv.DepthMap(np.ones((1, 3), np.float32), kind="disparity_px")

        with pytest.raises(ValueError, match="positive integers"):
            depth_map.value_at(0, 0, resolution_wh=resolution_wh)


class TestDepthMapValueAtReturn:
    def test_returns_python_float(self) -> None:
        """The value is a plain `float`, not a float32 scalar, for any caller to use."""
        depth_map = sv.DepthMap(np.array([[1.5]], np.float32), kind="depth_m")

        value = depth_map.value_at(0, 0)

        assert type(value) is float
        assert value == 1.5

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            pytest.param("relative_inverse", 0.0, id="relative-keeps-zero"),
            pytest.param("depth_m", None, id="metric-zero-is-no-depth"),
        ],
    )
    def test_zero_is_depth_only_on_relative_map(
        self, kind: str, expected: float | None
    ) -> None:
        """A zero pixel is read for a relative map and is `None` for a metric one."""
        depth_map = sv.DepthMap(np.array([[0.0]], np.float32), kind=kind)

        value = depth_map.value_at(0, 0)

        assert value == expected


class TestDepthMapMeasureDetections:
    @staticmethod
    def _depth_map() -> sv.DepthMap:
        """A 20x20 metric map at 10 m with a 2 m square and a hole."""
        depth = np.full((20, 20), 10.0, dtype=np.float32)
        depth[2:6, 2:6] = 2.0
        depth[12:18, 12:18] = 0.0
        return sv.DepthMap(depth, kind="depth_m", camera=CAMERA)

    @pytest.mark.parametrize("scale", [1, 2])
    def test_measures_crossing_oriented_boxes_separately(self, scale: int) -> None:
        """Two diagonal boxes with the same envelope have different depths."""
        rows, columns = np.indices((25, 35))
        depth = np.where(abs(columns - rows - 10) <= 2, 2.0, 20.0).astype(np.float32)
        depth_map = sv.DepthMap(depth, kind="depth_m")
        corners = np.array(
            [
                [[12, 4], [14, 2], [32, 20], [30, 22]],
                [[12, 20], [14, 22], [32, 4], [30, 2]],
            ],
            dtype=np.float32,
        )
        detections = sv.Detections(
            xyxy=np.array([[12, 2, 32, 22]] * 2, dtype=float) * scale,
            data={ORIENTED_BOX_COORDINATES: corners * scale},
        )
        resolution = (35 * scale, 25 * scale) if scale > 1 else None

        measured = depth_map.measure_detections(detections, resolution_wh=resolution)

        np.testing.assert_array_equal(measured.data[DEPTH_M_DATA_FIELD], [2.0, 20.0])

    @pytest.mark.parametrize(
        "layout", [pytest.param((4, 2), id="corners"), pytest.param((8,), id="flat")]
    )
    def test_depth_after_oriented_fusion(self, layout: tuple[int, ...]) -> None:
        """The fused polygon includes its far boundary and preserves x and y."""
        depth = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
        depth_map = sv.DepthMap(depth, kind="depth_m")
        corners = np.array(
            [
                [[3.5, 1], [5.5, 1], [5.5, 3], [3.5, 3]],
                [[4.5, 1], [6.5, 1], [6.5, 3], [4.5, 3]],
            ]
        )
        detections = sv.Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(corners),
            confidence=np.array([0.9, 0.9]),
            class_id=np.array([0, 0]),
            data={ORIENTED_BOX_COORDINATES: corners.reshape(2, *layout)},
        )
        fused = detections.with_fusion(threshold=0.3)

        measured = depth_map.measure_detections(fused)

        # The median of the nine pixels is at (x=5, y=2), where depth is 22 m.
        np.testing.assert_array_equal(measured.data[DEPTH_M_DATA_FIELD], [22.0])
        assert np.shape(measured.data[ORIENTED_BOX_COORDINATES]) == (1, *layout)

    def test_oriented_boxes_use_only_visible_pixels(self) -> None:
        """Clipped, off-screen and non-finite polygons keep their row positions."""
        corners = np.array(
            [
                [[-2, 2], [3.9, 2], [3.9, 5], [-2, 5]],
                [[-5, 2], [-3, 2], [-3, 5], [-5, 5]],
                [[2, 2], [2**31, 2], [5, np.nan], [2, 5]],
                [[7, 7], [8, 7], [8, 8], [7, 8]],
            ]
        )
        detections = sv.Detections(
            xyxy=np.array(
                [[-2, 2, 3.9, 5], [-5, 2, -3, 5], [2, 2, 5, 5], [7, 7, 8, 8]]
            ),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        measured = self._depth_map().measure_detections(detections)

        np.testing.assert_array_equal(
            measured.data[DEPTH_M_DATA_FIELD], [6.0, np.nan, np.nan, 10.0]
        )

    def test_finite_oriented_depth_median_at_float32_limit(self) -> None:
        """Averaging two middle pixels near the float32 limit stays finite."""
        maximum = np.finfo(np.float32).max
        depth = np.full((2, 2), maximum, dtype=np.float32)
        corners = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], dtype=float)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 1, 1]], dtype=float),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        measured = sv.DepthMap(depth, kind="depth_m").measure_detections(detections)

        result = measured.data[DEPTH_M_DATA_FIELD]
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, [maximum])

    def test_truncates_oriented_corners_before_narrowing(self) -> None:
        """A right edge just below column two leaves that column out."""
        right = np.nextafter(np.longdouble(2), np.longdouble(0))
        corners = np.array([[[0, 0], [right, 0], [right, 1], [0, 1]]])
        depth = np.array([[1, 5, 9], [1, 5, 9]], dtype=np.float32)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, right, 1]], dtype=float),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        measured = sv.DepthMap(depth, kind="depth_m").measure_detections(detections)

        np.testing.assert_array_equal(measured.data[DEPTH_M_DATA_FIELD], [3.0])

    @pytest.mark.parametrize(
        ("corners", "match"),
        [
            pytest.param(np.zeros((1, 3, 2)), "must have shape", id="three-corners"),
            pytest.param(
                np.array([[[2, 2], [2**31, 2], [2**31, 5], [2, 5]]]),
                "int32",
                id="out-of-range-before-cropping",
            ),
        ],
    )
    def test_rejects_malformed_oriented_boxes(
        self, corners: np.ndarray, match: str
    ) -> None:
        """Reject invalid corner counts or coordinates outside the rasterizer range."""
        detections = sv.Detections(
            xyxy=np.array([[2, 2, 5, 5]], dtype=float),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        with pytest.raises(ValueError, match=match):
            self._depth_map().measure_detections(detections)

    def test_excludes_hidden_foreground_from_depth_measurements(self) -> None:
        """Hidden segmentation pixels provide no depth, even when their data is True."""
        depth_map = sv.DepthMap(np.array([[2, 40, 80]], dtype=np.float32), "depth_m")
        masks = np.ma.array(
            np.ones((2, 1, 3), dtype=bool),
            mask=[[[False, True, True]], [[True, True, True]]],
        )
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 3, 1], [0, 0, 3, 1]], dtype=float), mask=masks
        )

        measured = depth_map.measure_detections(detections)

        np.testing.assert_array_equal(measured.data[DEPTH_M_DATA_FIELD], [2, np.nan])

    def test_plain_array_subclass_is_not_treated_as_masked(self) -> None:
        """A non-masked ndarray can use 'filled' for unrelated metadata."""

        class PlainMask(np.ndarray):
            """Plain boolean data with unrelated metadata."""

            filled = True

        depth_map = sv.DepthMap(np.array([[7, 42]], dtype=np.float32), "depth_m")
        mask = np.array([[[True, False]]]).view(PlainMask)
        detections = sv.Detections(xyxy=np.array([[0, 0, 2, 1]]), mask=mask)

        measured = depth_map.measure_detections(detections)

        np.testing.assert_array_equal(measured.data[DEPTH_M_DATA_FIELD], [7])

    def test_measures_median_inside_boxes(self) -> None:
        """Without masks, the median of each box is stored under depth_m."""
        detections = sv.Detections(
            xyxy=np.array([[2, 2, 6, 6], [0, 0, 20, 4], [12, 12, 18, 18]], float)
        )

        measured = self._depth_map().measure_detections(detections)

        np.testing.assert_array_equal(
            measured.data[DEPTH_M_DATA_FIELD], [2.0, 10.0, np.nan]
        )

    @pytest.mark.parametrize(
        ("xyxy", "expected"),
        [
            pytest.param((30, 30, 40, 40), np.nan, id="outside-map"),
            pytest.param((-10, 2, 4, 6), 6.0, id="past-left-edge"),
            pytest.param((16, 16, 40, 40), 10.0, id="past-bottom-right"),
            pytest.param((5, 5, 5, 9), np.nan, id="zero-width"),
            pytest.param((5, 5, 9, 5), np.nan, id="zero-height"),
            pytest.param((9, 9, 5, 5), np.nan, id="inverted"),
            pytest.param((1.6, 1.6, 3.6, 3.6), 2.0, id="rounded-up-not-floored"),
            pytest.param((2.4, 2.4, 6.4, 6.4), 2.0, id="rounded-down-not-ceiled"),
            # A box far past the map is clipped to it, not overflowed in the int cast.
            pytest.param((0, 0, 1e30, 5), 10.0, id="far-past-map-edge"),
        ],
    )
    def test_measures_boxes_rounded_and_clipped_to_map(
        self, xyxy: tuple[float, ...], expected: float
    ) -> None:
        """A box is rounded to whole pixels and clipped, as in `sv.crop_image`.

        One without area on the map has no depth under it, so it measures NaN.
        """
        detections = sv.Detections(xyxy=np.array([xyxy], dtype=float))

        measured = self._depth_map().measure_detections(detections)

        values = measured.data[DEPTH_M_DATA_FIELD]
        assert isinstance(values, np.ndarray)
        np.testing.assert_array_equal(values, [expected])

    @pytest.mark.parametrize(
        "fn_make_mask",
        [
            pytest.param(_dense_masks, id="dense"),
            pytest.param(
                _uint8_masks,
                id="uint8",
                marks=pytest.mark.filterwarnings("ignore:.*mask of type uint8"),
            ),
            pytest.param(_compact_masks, id="compact"),
        ],
    )
    @pytest.mark.parametrize("oriented", [True, False])
    def test_measures_inside_masks_not_boxes(
        self, fn_make_mask: Callable[[np.ndarray, np.ndarray], Any], oriented: bool
    ) -> None:
        """Dense, uint8 and compact masks take priority over either kind of box."""
        mask = np.zeros((2, 20, 20), dtype=bool)
        mask[0, 2:6, 2:4] = True
        mask[1, 4:6, 5:7] = True
        xyxy = np.array([[2, 2, 10, 6], [5, 4, 7, 6]], dtype=float)
        detections = sv.Detections(xyxy=xyxy, mask=fn_make_mask(mask, xyxy))
        if oriented:
            detections.data[ORIENTED_BOX_COORDINATES] = sv.xyxy_to_polygons(xyxy)

        measured = self._depth_map().measure_detections(detections)

        values = measured.data[DEPTH_M_DATA_FIELD]
        assert isinstance(values, np.ndarray)
        assert values.tolist() == [
            2.0,
            6.0,
        ]

    @pytest.mark.parametrize(
        "fn_make_mask",
        [
            pytest.param(_dense_masks, id="dense"),
            pytest.param(_compact_masks, id="compact"),
        ],
    )
    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param(slice(0, 0), id="all-false-mask"),
            pytest.param(slice(13, 16), id="mask-over-hole"),
        ],
    )
    def test_masks_without_depth_measure_nan(
        self, fn_make_mask: Callable[[np.ndarray, np.ndarray], Any], rows: slice
    ) -> None:
        """A mask selecting no pixel, or only pixels without depth, measures NaN."""
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, rows, 13:16] = True
        xyxy = np.array([[10, 10, 18, 18]], dtype=float)
        detections = sv.Detections(xyxy=xyxy, mask=fn_make_mask(mask, xyxy))

        measured = self._depth_map().measure_detections(detections)

        assert np.isnan(measured.data[DEPTH_M_DATA_FIELD]).tolist() == [True]

    def test_measures_no_detections_as_empty_column(self) -> None:
        """Empty detections get an empty float32 column rather than an error."""
        measured = self._depth_map().measure_detections(sv.Detections.empty())

        values = measured.data[DEPTH_M_DATA_FIELD]
        assert isinstance(values, np.ndarray)
        assert values.shape == (0,)
        assert values.dtype == np.float32

    @pytest.mark.parametrize(
        ("depth_map", "box", "resolution_wh", "field", "expected"),
        [
            # A disparity map measures metres with a camera and pixels without one.
            pytest.param(
                sv.DepthMap(
                    np.full((10, 10), 50.0, np.float32),
                    kind="disparity_px",
                    camera=CAMERA,
                ),
                (0, 0, 5, 5),
                None,
                DEPTH_M_DATA_FIELD,
                2.0,
                id="disparity-with-camera-in-metres",
            ),
            pytest.param(
                sv.DepthMap(np.full((10, 10), 50.0, np.float32), kind="disparity_px"),
                (0, 0, 5, 5),
                None,
                DISPARITY_PX_DATA_FIELD,
                50.0,
                id="disparity-without-camera-in-pixels",
            ),
            # Unlike resize, stretching a disparity map does not rescale its values.
            pytest.param(
                sv.DepthMap(np.full((10, 10), 50.0, np.float32), kind="disparity_px"),
                (0, 0, 10, 10),
                (20, 20),
                DISPARITY_PX_DATA_FIELD,
                50.0,
                id="stretched-disparity-keeps-map-pixels",
            ),
            # A relative map has no metres and measures relative inverse depth.
            pytest.param(
                sv.DepthMap(np.full((4, 4), 0.25, np.float32), kind="relative_inverse"),
                (0, 0, 2, 2),
                None,
                RELATIVE_INVERSE_DATA_FIELD,
                0.25,
                id="relative-map-in-own-kind",
            ),
        ],
    )
    def test_measures_under_field_matching_map_kind(
        self,
        depth_map: sv.DepthMap,
        box: tuple[int, int, int, int],
        resolution_wh: tuple[int, int] | None,
        field: str,
        expected: float,
    ) -> None:
        """The data column and unit follow the map's kind and camera."""
        detections = sv.Detections(xyxy=np.array([box], float))

        measured = depth_map.measure_detections(detections, resolution_wh=resolution_wh)

        values = measured.data[field]
        assert isinstance(values, np.ndarray)
        assert values.tolist() == [expected]

    def test_converts_disparity_like_to_depth(self) -> None:
        """Measuring a disparity map with a camera equals measuring its `to_depth()`.

        Only the gathered pixels are converted, so a hole and disparities with
        `disparity + doffs_px <= 0` must be dropped as converting the whole frame drops
        them, and every kept pixel converted alike.
        """
        disparity = np.array(
            [[np.nan, 1.0, 2.0, 3.0], [7.0, 11.0, 13.0, 50.0]], dtype=np.float32
        )
        camera = sv.DepthCamera(fx_px=700.0, baseline_m=0.3, doffs_px=-2.0)
        depth_map = sv.DepthMap(disparity, kind="disparity_px", camera=camera)
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 4, 2], [0, 0, 3, 1], [1, 1, 4, 2]], float)
        )
        expected = depth_map.to_depth().measure_detections(detections)

        measured = depth_map.measure_detections(detections)

        np.testing.assert_array_equal(
            measured.data[DEPTH_M_DATA_FIELD], expected.data[DEPTH_M_DATA_FIELD]
        )
        assert np.isnan(measured.data[DEPTH_M_DATA_FIELD][1])

    def test_stretches_map_over_larger_image(self) -> None:
        """Boxes in a 2x larger image measure what the map resized to it gives.

        The 1-pixel second box covers half a map pixel, so scaling boxes down to the map
        instead of sampling would round it to an empty region.
        """
        detections = sv.Detections(
            xyxy=np.array([[4, 4, 12, 12], [5, 5, 6, 6], [24, 24, 36, 36]], float)
        )
        resized = self._depth_map().resize((40, 40)).measure_detections(detections)

        measured = self._depth_map().measure_detections(
            detections, resolution_wh=(40, 40)
        )

        np.testing.assert_array_equal(
            measured.data[DEPTH_M_DATA_FIELD], resized.data[DEPTH_M_DATA_FIELD]
        )
        np.testing.assert_array_equal(
            measured.data[DEPTH_M_DATA_FIELD], [2.0, 2.0, np.nan]
        )

    def test_keeps_detections_and_existing_data(self) -> None:
        """The input is not modified and existing data columns stay."""
        detections = sv.Detections(
            xyxy=np.array([[2, 2, 6, 6]], float),
            data={"class_name": np.array(["car"])},
        )

        measured = self._depth_map().measure_detections(detections)

        assert DEPTH_M_DATA_FIELD not in detections.data
        class_names = measured.data["class_name"]
        assert isinstance(class_names, np.ndarray)
        assert class_names.tolist() == ["car"]

    @pytest.mark.parametrize(
        "fn_make_mask",
        [
            pytest.param(_dense_masks, id="dense"),
            pytest.param(_compact_masks, id="compact"),
        ],
    )
    def test_raises_when_masks_do_not_match_map(
        self, fn_make_mask: Callable[[np.ndarray, np.ndarray], Any]
    ) -> None:
        """Masks of another size cannot be measured on this map."""
        xyxy = np.array([[0, 0, 5, 5]], dtype=float)
        mask = np.ones((1, 10, 10), dtype=bool)
        detections = sv.Detections(xyxy=xyxy, mask=fn_make_mask(mask, xyxy))

        with pytest.raises(ValueError, match="resize the map"):
            self._depth_map().measure_detections(detections)


class TestDepthMapEquality:
    def test_float_maps_with_nan_compare_equal(self) -> None:
        """NaN holes compare equal, so maps with missing pixels compare equal."""
        values = np.array([[np.nan, 1.0]], dtype=np.float32)

        assert sv.DepthMap(values, kind="depth_m") == sv.DepthMap(
            values.copy(), kind="depth_m"
        )

    @pytest.mark.parametrize(
        ("values", "kind"),
        [
            pytest.param([[1.0, 2.0]], "disparity_px", id="different-kind"),
            pytest.param([[1.0, 3.0]], "depth_m", id="different-values"),
            pytest.param([[1.0, 2.0, 3.0]], "depth_m", id="different-shape"),
        ],
    )
    def test_maps_differ_compare_unequal(
        self, values: list[list[float]], kind: str
    ) -> None:
        """A map differs from another in its kind, its values or its size."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0]], np.float32), kind="depth_m")
        other = sv.DepthMap(np.array(values, np.float32), kind=kind)

        assert (depth_map == other) is False

    @pytest.mark.parametrize("other", [None, 5, "depth_m"])
    def test_map_is_not_equal_to_non_map(self, other: Any) -> None:
        """Comparing a map with something that is not a map gives False, not an
        error."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0]], np.float32), kind="depth_m")

        assert (depth_map == other) is False


def test_names_kind_and_resolution_without_values() -> None:
    """The repr summarises a map by kind and (width, height), not by its pixels."""
    depth_map = sv.DepthMap(np.full((2, 3), 1234.5, np.float32), kind="depth_m")

    text = repr(depth_map)

    assert "depth_m" in text
    assert "(3, 2)" in text
    assert "1234" not in text


class TestDepthKind:
    def test_list_holds_every_kind_value(self) -> None:
        """`list` returns the string value of each of the three kinds."""
        assert sorted(sv.DepthKind.list()) == [
            "depth_m",
            "disparity_px",
            "relative_inverse",
        ]

    def test_from_value_returns_member_unchanged(self) -> None:
        """Passing a `sv.DepthKind` back in resolves to that same member."""
        assert sv.DepthKind.from_value(sv.DepthKind.DEPTH_M) is sv.DepthKind.DEPTH_M

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("depth_m", sv.DepthKind.DEPTH_M, id="lower-case"),
            pytest.param("DISPARITY_PX", sv.DepthKind.DISPARITY_PX, id="upper-case"),
            pytest.param(
                "Relative_Inverse", sv.DepthKind.RELATIVE_INVERSE, id="mixed-case"
            ),
        ],
    )
    def test_from_value_ignores_case(self, text: str, expected: sv.DepthKind) -> None:
        """A kind name resolves whatever its letter case."""
        assert sv.DepthKind.from_value(text) is expected

    @pytest.mark.parametrize("value", [None, 3, "height"])
    def test_from_value_rejects_what_names_no_kind(self, value: Any) -> None:
        """Anything other than a member or a kind name raises and lists the kinds."""
        with pytest.raises(ValueError, match="Invalid depth kind"):
            sv.DepthKind.from_value(value)

    def test_each_kind_has_data_field_equal_to_its_value(self) -> None:
        """Every kind maps to the config data key spelled like its value.

        A new kind without a key, or a config constant that drifts from the kind's
        value, would make `measure_detections` write an unexpected column.
        """
        expected = {kind: kind.value for kind in sv.DepthKind}

        assert _DATA_FIELD_BY_KIND == expected


class TestDepthScale:
    def test_list_holds_every_scale_value(self) -> None:
        """`list` returns the string value of both scales."""
        assert sorted(sv.DepthScale.list()) == ["inverse", "metric"]

    def test_from_value_returns_member_unchanged(self) -> None:
        """Passing a `sv.DepthScale` back in resolves to that same member."""
        assert sv.DepthScale.from_value(sv.DepthScale.METRIC) is sv.DepthScale.METRIC

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("inverse", sv.DepthScale.INVERSE, id="lower-case"),
            pytest.param("METRIC", sv.DepthScale.METRIC, id="upper-case"),
            pytest.param("Inverse", sv.DepthScale.INVERSE, id="mixed-case"),
        ],
    )
    def test_from_value_ignores_case(self, text: str, expected: sv.DepthScale) -> None:
        """A scale name resolves whatever its letter case."""
        assert sv.DepthScale.from_value(text) is expected

    @pytest.mark.parametrize("value", [None, 3, "metres"])
    def test_from_value_rejects_what_names_no_scale(self, value: Any) -> None:
        """Anything other than a member or a scale name raises and lists the scales."""
        with pytest.raises(ValueError, match="Invalid depth scale"):
            sv.DepthScale.from_value(value)


def test_reciprocal_overflow_is_silent_and_infinite() -> None:
    """A float32 depth near zero inverts to infinity without a warning.

    1e-45 m is the smallest float32 above zero; its inverse does not fit, and the
    annotator clamps an infinite coordinate to the near end rather than failing.
    """
    values = np.array([1e-45, 2.0], dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        converted = _Conversion(reciprocal=True).apply(values)

    assert converted.tolist() == [np.inf, 0.5]
