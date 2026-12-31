from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from supervision.detection.core import Detections
from supervision.detection.shapes.converters import mask_to_rle
from supervision.utils.internal import SupervisionWarnings

SERVERLESS_SAM3_DICT = {
    "prompt_results": [
        {
            "prompt_index": 0,
            "echo": {
                "prompt_index": 0,
                "type": "text",
                "text": "person",
                "num_boxes": 0,
            },
            "predictions": [
                {
                    "masks": [[[295, 675], [294, 676]], [[496, 617], [495, 618]]],
                    "confidence": 0.94921875,
                    "format": "polygon",
                }
            ],
        },
        {
            "prompt_index": 1,
            "echo": {"prompt_index": 1, "type": "text", "text": "dog", "num_boxes": 0},
            "predictions": [
                {
                    "masks": [[[316, 561], [316, 562]], [[345, 251], [344, 252]]],
                    "confidence": 0.89453125,
                    "format": "polygon",
                }
            ],
        },
    ],
    "time": 0.14756996370851994,
}
HOSTED_SAM3_DICT = {
    "prompt_results": [
        {
            "prompt_index": 0,
            "echo": {
                "prompt_index": 0,
                "type": "text",
                "text": "bottle",
                "num_boxes": 0,
            },
            "predictions": [
                {
                    "masks": [[[1364, 200], [1365, 201]]],
                    "confidence": 0.8984375,
                    "format": "polygon",
                },
                {
                    "masks": [[[1140, 171], [1139, 170]]],
                    "confidence": 0.94140625,
                    "format": "polygon",
                },
            ],
        }
    ],
    "time": 0.7277156260097399,
}
SERVERLESS_SAM3_PVS_DICT = {
    "predictions": [
        {
            "masks": [
                [[713, 1276], [713, 1279], [714, 1279], [714, 1277]],
                [[711, 1273]],
                [[671, 1231], [671, 1234]],
                [[523, 1222], [522, 1223]],
            ],
            "confidence": 0.0025782063603401184,
            "format": "polygon",
        }
    ],
    "time": 0.07825545498053543,
}


@pytest.mark.parametrize(
    ("sam_result", "expected_xyxy", "expected_mask_shape"),
    [
        (
            [
                {
                    "segmentation": np.ones((10, 10), dtype=bool),
                    "bbox": [0, 0, 10, 10],
                    "area": 100,
                }
            ],
            np.array([[0, 0, 10, 10]], dtype=np.float32),
            (1, 10, 10),
        ),
        ([], np.empty((0, 4), dtype=np.float32), None),
    ],
)
def test_from_sam(
    sam_result: list[dict[str, Any]],
    expected_xyxy: np.ndarray,
    expected_mask_shape: tuple[int, ...] | None,
) -> None:
    """SAM results become boxes and, when present, masks of the expected shape."""
    detections = Detections.from_sam(sam_result=sam_result)

    assert np.array_equal(detections.xyxy, expected_xyxy)
    if expected_mask_shape is not None:
        assert detections.mask is not None
        assert detections.mask.shape == expected_mask_shape
    else:
        assert detections.mask is None


@pytest.mark.parametrize("compressed", [True, False])
def test_from_sam_decodes_coco_rle_masks(compressed: bool) -> None:
    """SAM RLE masks keep their shape and stay aligned with the sorted boxes."""
    small_mask = np.zeros((4, 6), dtype=bool)
    small_mask[3, 5] = True
    large_mask = np.zeros_like(small_mask)
    large_mask[:2, :2] = True
    sam_result = [
        {
            "segmentation": {
                "size": [4, 6],
                "counts": mask_to_rle(small_mask, compressed=compressed),
            },
            "bbox": [5, 3, 1, 1],
            "area": 1,
        },
        {
            "segmentation": {
                "size": [4, 6],
                "counts": mask_to_rle(large_mask, compressed=compressed),
            },
            "bbox": [0, 0, 2, 2],
            "area": 4,
        },
    ]

    detections = Detections.from_sam(sam_result=sam_result)

    assert len(detections) == 2
    assert isinstance(detections.mask, np.ndarray)
    assert detections.mask.dtype == bool
    assert detections.mask.shape == (2, 4, 6)
    np.testing.assert_array_equal(detections.mask, np.stack([large_mask, small_mask]))
    np.testing.assert_array_equal(
        detections.xyxy,
        np.array([[0, 0, 2, 2], [5, 3, 6, 4]], dtype=np.float32),
    )


@pytest.mark.parametrize(
    (
        "sam3_result",
        "resolution_wh",
        "expected_xyxy",
        "expected_confidence",
        "expected_class_id",
    ),
    [
        (
            {
                "prompt_results": [
                    {
                        "predictions": [
                            {
                                "format": "polygon",
                                "masks": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                                "confidence": 0.9,
                            }
                        ],
                        "prompt_index": 0,
                    }
                ]
            },
            (100, 100),
            np.array([[0, 0, 10, 10]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([0], dtype=int),
        ),
        (
            {"prompt_results": []},
            (100, 100),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=int),
        ),
        (
            SERVERLESS_SAM3_DICT,
            (1000, 1000),
            np.array(
                [[294.0, 617.0, 496.0, 676.0], [316.0, 251.0, 345.0, 562.0]],
                dtype=np.float32,
            ),
            np.array([0.94921875, 0.89453125], dtype=np.float32),
            np.array([0, 1], dtype=int),
        ),
        (
            HOSTED_SAM3_DICT,
            (2000, 2000),
            np.array(
                [[1364.0, 200.0, 1365.0, 201.0], [1139.0, 170.0, 1140.0, 171.0]],
                dtype=np.float32,
            ),
            np.array([0.898438, 0.941406], dtype=np.float32),
            np.array([0, 0], dtype=int),
        ),
        (
            SERVERLESS_SAM3_PVS_DICT,
            (2000, 2000),
            np.array([[522.0, 1222.0, 714.0, 1279.0]], dtype=np.float32),
            np.array([0.00257821], dtype=np.float32),
            np.array([0], dtype=int),
        ),
    ],
)
def test_from_sam3(
    sam3_result: dict[str, Any],
    resolution_wh: tuple[int, int],
    expected_xyxy: np.ndarray,
    expected_confidence: np.ndarray,
    expected_class_id: np.ndarray,
) -> None:
    detections = Detections.from_sam3(
        sam3_result=sam3_result, resolution_wh=resolution_wh
    )

    np.testing.assert_allclose(detections.xyxy, expected_xyxy, atol=1e-5)
    assert detections.confidence is not None
    np.testing.assert_allclose(detections.confidence, expected_confidence, atol=1e-5)
    np.testing.assert_array_equal(detections.class_id, expected_class_id)


def test_from_sam3_keeps_degenerate_polygon_fragments() -> None:
    """Preserve single-point pixels and complete two-point edges in SAM3 masks.

    SAM3's PVS polygon format can emit a fragment with only one or two vertices
    alongside regular fillable polygons. A single vertex must be written directly, while
    a two-vertex contour must retain the line pixels produced by `fillPoly` so neither
    mask pixels nor the resulting box shrink.
    """
    sam3_result = {
        "prompt_results": [
            {
                "prompt_index": 0,
                "predictions": [
                    {
                        "format": "polygon",
                        "masks": [[[5, 5]], [[8, 2], [8, 6]]],
                        "confidence": 0.5,
                    }
                ],
            }
        ]
    }

    detections = Detections.from_sam3(sam3_result=sam3_result, resolution_wh=(10, 10))

    np.testing.assert_allclose(
        detections.xyxy, np.array([[5.0, 2.0, 8.0, 6.0]], dtype=np.float32), atol=1e-5
    )
    assert isinstance(detections.mask, np.ndarray)
    assert detections.mask[0, 5, 5]
    np.testing.assert_array_equal(detections.mask[0, 2:7, 8], np.ones(5, dtype=bool))


@pytest.mark.parametrize(
    ("right", "top"),
    [
        pytest.param(10**10, 1, id="beyond-int32"),
        pytest.param(2**40, 1, id="large-integer"),
        pytest.param(2**80, 1, id="beyond-uint64"),
        pytest.param(10**400, 1, id="beyond-float64"),
        pytest.param(2**40, -(2**40), id="far-above-and-right"),
    ],
)
def test_from_sam3_clips_polygon_vertices(right: int, top: int) -> None:
    """Oversized integer vertices cover the frame edge without wrapping."""
    polygon = [[1, top], [right, top], [right, 5], [1, 5]]
    result = {
        "prompt_results": [{"predictions": [{"format": "polygon", "masks": [polygon]}]}]
    }
    expected = np.zeros((1, 10, 10), dtype=bool)
    expected[0, max(0, top) : 6, 1:] = True

    detections = Detections.from_sam3(result, resolution_wh=(10, 10))

    np.testing.assert_array_equal(detections.mask, expected)


class TestFromSam3Rle:
    """Check RLE masks in :meth:`~supervision.detection.core.Detections.from_sam3`."""

    @staticmethod
    def _prediction(mask: np.ndarray, **fields: Any) -> dict[str, Any]:
        """Build one prediction that holds ``mask`` as a compressed COCO RLE."""
        height, width = mask.shape
        rle = {"size": [height, width], "counts": mask_to_rle(mask, compressed=True)}
        return {"masks": rle, "confidence": 0.9, "format": "rle", **fields}

    @pytest.mark.parametrize("as_objects", [False, True])
    def test_decodes_rle_next_to_polygons(self, as_objects: bool) -> None:
        """An RLE keeps its hole, prompt index and place among polygon predictions."""
        ring = np.zeros((8, 12), dtype=bool)
        ring[1:7, 2:9] = True
        ring[3:5, 4:6] = False
        square = np.zeros((8, 12), dtype=bool)
        square[2:5, 3:6] = True
        polygon = {
            "masks": [[[3, 2], [5, 2], [5, 4], [3, 4]]],
            "confidence": 0.8,
            "format": "polygon",
        }
        prompts: list[Any] = [
            {"prompt_index": 7, "predictions": [polygon, self._prediction(ring)]},
            {"prompt_index": 3, "predictions": [self._prediction(square)]},
        ]
        result: Any = {"prompt_results": prompts}
        if as_objects:
            for prompt in prompts:
                prompt["predictions"] = [
                    SimpleNamespace(**item) for item in prompt["predictions"]
                ]
            result = SimpleNamespace(
                prompt_results=[SimpleNamespace(**prompt) for prompt in prompts]
            )

        detections = Detections.from_sam3(result, resolution_wh=(12, 8))

        np.testing.assert_array_equal(detections.mask, [square, ring, square])
        np.testing.assert_array_equal(
            detections.xyxy, [[3, 2, 5, 4], [2, 1, 8, 6], [3, 2, 5, 4]]
        )
        np.testing.assert_array_equal(detections.class_id, [7, 7, 3])
        assert detections.confidence is not None
        np.testing.assert_allclose(detections.confidence, [0.8, 0.9, 0.9])

    def test_skips_mask_without_foreground(self) -> None:
        """An empty RLE gives no detection, like a prediction without polygons."""
        empty = self._prediction(np.zeros((8, 12), dtype=bool))
        full = self._prediction(np.ones((8, 12), dtype=bool), confidence=0.7)

        detections = Detections.from_sam3(
            {"predictions": [empty, full]}, resolution_wh=(12, 8)
        )

        np.testing.assert_array_equal(detections.xyxy, [[0, 0, 11, 7]])
        assert detections.confidence is not None
        np.testing.assert_allclose(detections.confidence, [0.7])

    @pytest.mark.parametrize(
        "undecodable",
        [
            pytest.param({"size": [8, 12], "counts": [5]}, id="wrong-pixel-count"),
            pytest.param({"size": [0, 12], "counts": [0]}, id="zero-height"),
            pytest.param({"size": [8, 0], "counts": [0]}, id="zero-width"),
            pytest.param({"size": [8, 12]}, id="no-counts"),
            pytest.param([[[1, 1], [4, 1], [4, 4]]], id="polygons"),
        ],
    )
    def test_warns_and_skips_undecodable_mask(self, undecodable: Any) -> None:
        """A malformed RLE is reported and leaves the other predictions alone."""
        full = self._prediction(np.ones((8, 12), dtype=bool))
        result = {"predictions": [{"masks": undecodable, "format": "rle"}, full]}

        with pytest.warns(SupervisionWarnings, match="RLE mask could not be decoded"):
            detections = Detections.from_sam3(result, resolution_wh=(12, 8))

        np.testing.assert_array_equal(detections.xyxy, [[0, 0, 11, 7]])

    def test_skips_prediction_of_unknown_format(self) -> None:
        """A format that is neither `polygon` nor `rle` is left out."""
        full = self._prediction(np.ones((8, 12), dtype=bool))
        result = {"predictions": [{"masks": "...", "format": "png"}, full]}

        detections = Detections.from_sam3(result, resolution_wh=(12, 8))

        np.testing.assert_array_equal(detections.xyxy, [[0, 0, 11, 7]])

    @pytest.mark.parametrize("scale", [1, 4])
    def test_resizes_mask_of_another_resolution(self, scale: int) -> None:
        """An RLE on a smaller or larger grid is scaled to `resolution_wh`."""
        mask = np.zeros((4, 6), dtype=bool)
        mask[1:3, 2:5] = True
        grid = np.kron(mask, np.ones((scale, scale), dtype=bool))
        result = {"predictions": [self._prediction(grid)]}

        detections = Detections.from_sam3(result, resolution_wh=(12, 8))

        expected = np.kron(mask, np.ones((2, 2), dtype=bool))
        np.testing.assert_array_equal(detections.mask, [expected])


def test_from_sam3_invalid_resolution() -> None:
    sam3_result: dict[str, Any] = {"prompt_results": []}
    with pytest.raises(
        ValueError, match=r"Both dimensions in resolution must be positive\."
    ):
        Detections.from_sam3(sam3_result=sam3_result, resolution_wh=(-100, 100))
