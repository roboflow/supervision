from __future__ import annotations

import copy
import datetime
import itertools
from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict, cast

import numpy as np
import numpy.typing as npt

from supervision.config import (
    AREA_DATA_FIELD,
    ISCROWD_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import (
    _compact_mask_intersections,
    _oriented_box_pair_intersections,
    _polygon_areas,
    box_iou_batch_with_jaccard,
    oriented_box_iou_batch,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import mask_to_xyxy
from supervision.draw.color import LEGACY_COLOR_PALETTE
from supervision.metrics.core import (
    Metric,
    MetricResult,
    MetricTarget,
    PlotDetails,
    _append_object_size_plot_details,
    _mean_valid_score,
    _scores_to_pandas,
    _show_bar_plot,
)
from supervision.utils.internal import warn_deprecated
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

if TYPE_CHECKING:
    import pandas as pd


class _TypeCocoDict(TypedDict, total=False):
    id: int
    image_id: int
    category_id: int
    bbox: list[float]
    area: float
    iscrowd: int
    ignore: int
    _ignore: int
    score: float
    segmentation: list[list[float]]
    name: str
    supercategory: str
    caption: str
    keypoints: list[float]
    # Evaluator-specific content, read only by the owning evaluator's
    # `_compute_iou`. Invariant, per evaluator: shape and dtype are what that
    # evaluator's `_compute_iou` expects. For `COCOEvaluator` it is a boolean
    # mask of shape (H, W) for `MetricTarget.MASKS`, an oriented box of shape
    # (4, 2) for `MetricTarget.ORIENTED_BOUNDING_BOXES`, and absent for
    # `MetricTarget.BOXES`; for the keypoint evaluator it is `(K, 3)` rows of
    # `(x, y, visible)`.
    content: npt.NDArray[Any]
    # Reference the collection and row so preparing annotations never decodes it.
    compact_mask: tuple[CompactMask, int]


_TypeCocoDataset: TypeAlias = dict[str, list[_TypeCocoDict]]


class _TypeEvaluationImageResult(TypedDict):
    image_id: int
    category_id: int
    area_range: list[float] | tuple[float, float]
    max_det: int
    dt_ids: list[int]
    gt_ids: list[int]
    dtMatches: npt.NDArray[np.int64]
    gtMatches: npt.NDArray[np.int64]
    dtScores: list[float]
    gtIgnore: npt.NDArray[np.int64]
    dtIgnore: npt.NDArray[np.bool_]


@dataclass
class MeanAveragePrecisionResult(MetricResult):
    """The result of the Mean Average Precision calculation.

    Returns `-1` sentinel scores when no detections or targets are present.

    Attributes:
        metric_target: the type of data used for the metric -
            boxes, masks or oriented bounding boxes.
        is_class_agnostic: When computing class-agnostic results, the class ID of
            every labeled detection is set to `-1`. Detections without class IDs
            join that class when any input has class IDs, and otherwise keep the
            default class `0`.
        mAP_scores: the mAP scores at each IoU threshold.
            Shape: `(num_iou_thresholds,)`
        ap_per_class: the average precision scores per
            class and IoU threshold. Shape: `(num_target_classes, num_iou_thresholds)`
        iou_thresholds: the IoU thresholds used in the calculations.
        matched_classes: the class IDs of all matched classes.
            Corresponds to the rows of `ap_per_class`.
        small_objects: the mAP results
            for small objects (area ≤ 32²).
        medium_objects: the mAP results
            for medium objects (32² ≤ area ≤ 96²).
        large_objects: the mAP results
            for large objects (area ≥ 96²). Like `pycocotools`, the size limits
            are inclusive, so an object whose area is exactly 32² or 96² counts
            in both neighboring buckets.
        max_detection_thresholds: The three evaluation limits. AP uses the last
            limit, per image and category after any class mapping.
    """

    metric_target: MetricTarget
    is_class_agnostic: bool

    @property
    def map50_95(self) -> float:
        """The mAP score at IoU thresholds from `0.5` to `0.95`."""
        return _mean_valid_score(self.mAP_scores)

    @property
    def map50(self) -> float:
        """The mAP score at IoU threshold of `0.5`."""
        return float(self.mAP_scores[0])

    @property
    def map75(self) -> float:
        """The mAP score at IoU threshold of `0.75`."""
        return float(self.mAP_scores[5])

    mAP_scores: npt.NDArray[np.float64]
    ap_per_class: npt.NDArray[np.float64]
    iou_thresholds: npt.NDArray[np.float64]
    matched_classes: npt.NDArray[np.int32]
    small_objects: MeanAveragePrecisionResult | None = None
    medium_objects: MeanAveragePrecisionResult | None = None
    large_objects: MeanAveragePrecisionResult | None = None
    max_detection_thresholds: tuple[int, ...] = (1, 10, 100)

    def __str__(self) -> str:
        """Formats the evaluation output metrics to match the structure used by
        pycocotools.

        Example:
           ```pycon
           >>> import numpy as np
           >>> import supervision as sv
           >>> from supervision.metrics import MeanAveragePrecision
           >>> predictions = sv.Detections(
           ...     xyxy=np.array([[0, 0, 10, 10]]),
           ...     class_id=np.array([0]),
           ...     confidence=np.array([0.9])
           ... )
           >>> targets = sv.Detections(
           ...     xyxy=np.array([[0, 0, 10, 10]]),
           ...     class_id=np.array([0])
           ... )
           >>> map_metric = MeanAveragePrecision()
           >>> map_result = map_metric.update(predictions, targets).compute()
           >>> print(map_result)  # doctest: +ELLIPSIS
           Average Precision (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = ...
           Average Precision (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = ...
           Average Precision (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = ...
           Average Precision (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = ...
           Average Precision (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = ...
           Average Precision (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = ...

           ```
        """
        max_dets = self.max_detection_thresholds[-1]
        # Print only the three `all` rows unless every object-size bucket exists.
        if (
            # Any size bucket missing, because the full table below reads all three.
            self.small_objects is None
            or self.medium_objects is None
            or self.large_objects is None
        ):
            return (
                f"Average Precision (AP) @[ IoU=0.50:0.95 | area=   all | "
                f"maxDets={max_dets} ] = {self.map50_95:.3f}\n"
                f"Average Precision (AP) @[ IoU=0.50      | area=   all | "
                f"maxDets={max_dets} ] = {self.map50:.3f}\n"
                f"Average Precision (AP) @[ IoU=0.75      | area=   all | "
                f"maxDets={max_dets} ] = {self.map75:.3f}"
            )

        return (
            f"Average Precision (AP) @[ IoU=0.50:0.95 | area=   all | "
            f"maxDets={max_dets} ] = {self.map50_95:.3f}\n"
            f"Average Precision (AP) @[ IoU=0.50      | area=   all | "
            f"maxDets={max_dets} ] = {self.map50:.3f}\n"
            f"Average Precision (AP) @[ IoU=0.75      | area=   all | "
            f"maxDets={max_dets} ] = {self.map75:.3f}\n"
            f"Average Precision (AP) @[ IoU=0.50:0.95 | area= small | "
            f"maxDets={max_dets} ] = {self.small_objects.map50_95:.3f}\n"
            f"Average Precision (AP) @[ IoU=0.50:0.95 | area=medium | "
            f"maxDets={max_dets} ] = {self.medium_objects.map50_95:.3f}\n"
            f"Average Precision (AP) @[ IoU=0.50:0.95 | area= large | "
            f"maxDets={max_dets} ] = {self.large_objects.map50_95:.3f}"
        )

    def to_pandas(self) -> pd.DataFrame:
        """Convert the result to a pandas DataFrame.

        Returns:
            The result as a DataFrame. Its `attrs["max_detection_thresholds"]`
            records the limits without changing the score columns. DataFrame
            attributes are not preserved by CSV export.
        """
        # Average precisions are currently not included in the DataFrame.
        dataframe = _scores_to_pandas(
            {"mAP@50:95": self.map50_95, "mAP@50": self.map50, "mAP@75": self.map75},
            [
                ("small_objects", self.small_objects),
                ("medium_objects", self.medium_objects),
                ("large_objects", self.large_objects),
            ],
        )

        dataframe.attrs["max_detection_thresholds"] = self.max_detection_thresholds
        return dataframe

    def _get_plot_details(self, include_object_sizes: bool = True) -> PlotDetails:
        """Return bar-chart data for mAP scores.

        Args:
            include_object_sizes: When ``True``, include bars for
                small / medium / large object-size categories.
        """
        labels = ["mAP@50:95", "mAP@50", "mAP@75"]
        values = [self.map50_95, self.map50, self.map75]
        colors = [LEGACY_COLOR_PALETTE[0]] * 3
        _append_object_size_plot_details(
            labels,
            values,
            colors,
            include_object_sizes=include_object_sizes,
            metric_labels=["mAP@50:95", "mAP@50", "mAP@75"],
            small_objects=self.small_objects,
            medium_objects=self.medium_objects,
            large_objects=self.large_objects,
            value_getter=lambda result: [
                result.map50_95,
                result.map50,
                result.map75,
            ],
        )

        title = (
            "Mean Average Precision\n"
            f"(target: {self.metric_target.value}, "
            f"class agnostic: {self.is_class_agnostic})"
        )
        if self.max_detection_thresholds[-1] != 100:
            title += f"\nmaxDets={self.max_detection_thresholds[-1]}"
        return PlotDetails(labels=labels, values=values, colors=colors, title=title)

    def plot(self) -> None:
        """Plot the mAP results.

        ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/mAP_plot_example.png
        ){ align=center width="800" }
        """
        _show_bar_plot(self._get_plot_details())


class EvaluationDataset:
    """Class used representing a dataset in the right format needed by the
    :class:`~supervision.metrics.mean_average_precision.COCOEvaluator` class."""

    def __init__(self, targets: _TypeCocoDataset | None = None) -> None:
        """Constructor of EvaluationDataset object used to evaluate models with Mean
        Average Precision.

        Args:
            targets: The targets (ground truth) of the dataset in a the
                COCO format.
        """
        # Initialize members
        # Initialize members
        self.dataset: _TypeCocoDataset = {}
        self.anns: dict[int, _TypeCocoDict] = {}
        self.cats: dict[int, _TypeCocoDict] = {}
        self.imgs: dict[int, _TypeCocoDict] = {}
        self.img_to_anns: dict[int, list[_TypeCocoDict]] = defaultdict(list)
        self.cat_to_imgs: dict[int, list[int]] = defaultdict(list)

        if targets is None:
            return

        # Load dataset
        self.dataset = targets
        self.create_class_members()

    @classmethod
    def empty(cls) -> EvaluationDataset:
        return cls(targets=None)

    def create_class_members(self) -> None:
        """Create index elements for the dataset."""
        anns: dict[int, _TypeCocoDict] = {}
        cats: dict[int, _TypeCocoDict] = {}
        imgs: dict[int, _TypeCocoDict] = {}
        img_to_anns: dict[int, list[_TypeCocoDict]] = defaultdict(list)
        cat_to_imgs: dict[int, list[int]] = defaultdict(list)
        if "annotations" in self.dataset:
            for ann in self.dataset["annotations"]:
                img_to_anns[ann["image_id"]].append(ann)
                anns[ann["id"]] = ann

        if "images" in self.dataset:
            for img in self.dataset["images"]:
                imgs[img["id"]] = img

        if "categories" in self.dataset:
            for cat in self.dataset["categories"]:
                cats[cat["id"]] = cat

        if "annotations" in self.dataset and "categories" in self.dataset:
            for ann in self.dataset["annotations"]:
                cat_to_imgs[ann["category_id"]].append(ann["image_id"])

        # Populate class members
        self.anns = anns
        self.img_to_anns = img_to_anns
        self.cat_to_imgs = cat_to_imgs
        self.imgs = imgs
        self.cats = cats

    def get_annotation_ids(
        self,
        img_ids: list[int] | None = None,
        cat_ids: list[int] | None = None,
        area_range: tuple[float, float] | None = None,
        iscrowd: bool = False,
    ) -> list[int]:
        """Get annotation ids that satisfy given filter conditions.

        Args:
            img_ids: ids of the images that we want to retrieve.
            cat_ids: ids of the categories that we want to retrieve.
            area_range: area range of the annotations that we want to retrieve
                in the format [min_area, max_area].
            iscrowd: if annotations to retrieve are `iscrowded=1`.
        """
        # If there are no filters, we use all annotations
        if not img_ids and not cat_ids and not area_range:
            anns = self.dataset["annotations"]
        else:
            if img_ids:
                lists = [
                    self.img_to_anns[img_id]
                    for img_id in img_ids
                    if img_id in self.img_to_anns
                ]
                anns = list(itertools.chain.from_iterable(lists))
            else:
                anns = self.dataset["annotations"]

            # Filter by category
            anns = (
                anns
                if not cat_ids
                else [ann for ann in anns if ann["category_id"] in cat_ids]
            )

            # Filter by area
            anns = (
                anns
                if not area_range
                else [
                    ann for ann in anns if area_range[0] < ann["area"] < area_range[1]
                ]
            )

        # Filter by iscrowd
        if iscrowd is True:
            ids = [ann["id"] for ann in anns if ann["iscrowd"] == 1]
        else:
            ids = [ann["id"] for ann in anns]
        return ids

    def get_category_ids(
        self,
        cat_names: list[str] | None = None,
        supercategory_names: list[str] | None = None,
        cat_ids: list[int] | None = None,
    ) -> list[int]:
        """Get category ids that satisfy given filter conditions.

        Args:
            cat_names: names of the categories to retrieve.
            supercategory_names: names of the supercategories to retrieve.
            cat_ids: ids of the categories to retrieve.

        Returns:
            ids: integer array of category ids.
        """
        # If there are no filters, we use all categories
        if not cat_names and not supercategory_names and not cat_ids:
            cats = self.dataset["categories"]
        else:
            cats = self.dataset["categories"]

            # Filter by name
            cats = (
                cats
                if not cat_names
                else [cat for cat in cats if cat["name"] in cat_names]
            )

            # Filter by supercategory
            cats = (
                cats
                if not supercategory_names
                else [
                    cat for cat in cats if cat["supercategory"] in supercategory_names
                ]
            )

            # Filter by id
            cats = (
                cats if not cat_ids else [cat for cat in cats if cat["id"] in cat_ids]
            )
        ids = [cat["id"] for cat in cats]
        return ids

    def get_image_ids(
        self,
        img_ids: list[int] | None = None,
        cat_ids: list[int] | None = None,
    ) -> list[int]:
        """Get image ids that satisfy given filter conditions.

        Args:
            img_ids: ids of the images to retrieve.
            cat_ids: ids of the categories to retrieve.

        Returns:
            ids: integer array of image ids.
        """
        # If there are no filters, we use all images
        if not img_ids and not cat_ids:
            ids = self.imgs.keys()
            return list(ids)

        ids_set = set(img_ids) if img_ids else set()

        if cat_ids:
            for i, cat_id in enumerate(cat_ids):
                if i == 0 and not ids_set:
                    ids_set = set(self.cat_to_imgs[cat_id])
                else:
                    ids_set &= set(self.cat_to_imgs[cat_id])

        return list(ids_set)

    def get_annotations(self, ids: list[int] | None = None) -> list[_TypeCocoDict]:
        """Get annotations with the specified ids.

        Args:
            ids: integer ids specifying annotations.

        Returns:
            anns: loaded annotations.
        """
        if ids is None:
            return []
        return [self.anns[idx] for idx in ids]

    def load_predictions(self, predictions: list[_TypeCocoDict]) -> EvaluationDataset:
        """Load prediction result into an EvaluationDataset object.

        Args:
            predictions: prediction result.

        Returns:
            EvaluationDataset object representing the predictions.
        """
        # Create an empty EvaluationDataset object for the predictions
        predictions_dataset = EvaluationDataset.empty()
        predictions_dataset.dataset["images"] = list(self.dataset["images"])

        if not isinstance(predictions, list):
            raise ValueError("results must be a list")

        # Handle empty predictions
        if len(predictions) == 0:
            predictions_dataset.dataset["annotations"] = []
            return predictions_dataset

        ids = [pred["image_id"] for pred in predictions]

        # Make sure the image ids from predictions exist in the current dataset.
        # A plain ``assert`` would be stripped under ``python -O``, so validate
        # this public-input contract with an explicit exception instead.
        if not set(ids) <= set(self.get_image_ids()):
            raise ValueError("Results do not correspond to current coco set")

        # Check if the predictions contain any unsupported keys
        if "caption" in predictions[0]:
            raise NotImplementedError(
                "Evaluating predictions with caption is not supported."
            )
        elif "segmentation" in predictions[0]:
            raise NotImplementedError(
                "Evaluating predictions with segmentation is not supported."
            )
        elif "keypoints" in predictions[0]:
            raise NotImplementedError(
                "Evaluating predictions with keypoints is not supported."
            )

        elif "bbox" in predictions[0] and not predictions[0]["bbox"] == []:
            predictions_dataset.dataset["categories"] = copy.deepcopy(
                self.dataset["categories"]
            )

            # Prepare fields for every prediction of the given image
            for idx, pred in enumerate(predictions):
                x, y, w, h = pred["bbox"]
                x1, x2, y1, y2 = [x, x + w, y, y + h]

                # Make segmentation from bounding box coordinates
                if "segmentation" not in pred:
                    pred["segmentation"] = [[x1, y1, x1, y2, x2, y2, x2, y1]]
                # Use provided area if available
                if "area" not in pred:
                    pred["area"] = w * h
                pred["id"] = idx + 1
                # For predictions we set iscrowd to 0
                pred["iscrowd"] = 0
        predictions_dataset.dataset["annotations"] = predictions
        predictions_dataset.create_class_members()
        return predictions_dataset


# Area ranges for object size in pixels
SMALL_OBJECT_AREA = 32**2
MEDIUM_OBJECT_AREA = 96**2
MAX_ALL_OBJECT_AREA = 1e5**2

# Avoids division by zero in precision. np.spacing(1), as in pycocotools, removes
# the float32-epsilon-sized bias, so a perfect precision stored as float32 is 1.0
EPS = np.spacing(1)

# Match the 5 GiB dense-mask working-memory convention in `mask_iou_batch`.
_MASK_IOU_GT_BUFFER_BYTES = 1024 * 5 * 1024 * 1024


def _target_flags(targets: Detections, key: str) -> npt.NDArray[np.int64] | None:
    """Read a per-target flag from a vector or a single column.

    Args:
        targets: Ground-truth detections for one image.
        key: Name of the crowd or ignore field.

    Returns:
        The integer flags, or `None` when the field is absent.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.core import Detections
        >>> targets = Detections(
        ...     xyxy=np.zeros((2, 4)), data={"ignore": np.array([[0], [1]])}
        ... )
        >>> _target_flags(targets, "ignore").tolist()
        [0, 1]

        ```
    """
    if targets.data is None or key not in targets.data:
        return None
    flags = np.asarray(targets.data[key], dtype=np.int64)
    if flags.ndim == 2 and flags.shape[1] == 1:
        return flags[:, 0]
    return flags


def _agnostic_class_ids(length: int) -> npt.NDArray[np.int_]:
    """Build the class IDs that class-agnostic evaluation gives every detection.

    Args:
        length: Number of detections to label.

    Returns:
        A signed integer array filled with `-1`. The dtype is fixed so that unsigned
        class ID dtypes on caller data can neither overflow nor wrap around.
    """
    return np.full(length, -1, dtype=int)


def _with_agnostic_class_id(detections: Detections) -> Detections:
    """Return detections that carry the class-agnostic class ID.

    Args:
        detections: Stored detections of a metric.

    Returns:
        `detections` itself when it already has class IDs, otherwise a shallow copy
        labeled with the class-agnostic class ID. The input is never modified, so
        repeated calls to
        :meth:`~supervision.metrics.mean_average_precision.MeanAveragePrecision.compute`
        leave stored state untouched.
    """
    if detections.class_id is not None:
        return detections
    labeled = copy.copy(detections)
    labeled.class_id = _agnostic_class_ids(len(detections))
    return labeled


def _oriented_box_iou_with_jaccard(
    boxes_true: npt.NDArray[np.number],
    boxes_detection: npt.NDArray[np.number],
    is_crowd: list[bool],
) -> npt.NDArray[np.float64]:
    """Calculate the IoU between detection oriented boxes (dt) and ground-truth oriented
    boxes (gt), following the COCO convention: a detection may match any subregion of a
    crowd ground truth, so for crowd rows the union collapses to the detection area
    (oriented box counterpart of
    :func:`~supervision.detection.overlap.iou.box_iou_batch_with_jaccard`).

    Args:
        boxes_true: Ground-truth oriented boxes of shape `(N, 4, 2)`.
        boxes_detection: Detection oriented boxes of shape `(M, 4, 2)`.
        is_crowd: List indicating if each ground-truth box is a crowd region.

    Returns:
        Array of IoU values of shape `(len(boxes_detection), len(boxes_true))`.
    """
    if len(boxes_detection) == 0 or len(boxes_true) == 0:
        return np.empty((len(boxes_detection), len(boxes_true)), dtype=np.float64)

    # oriented_box_iou_batch returns (gt, dt); the evaluator expects (dt, gt).
    iou: npt.NDArray[np.float64] = oriented_box_iou_batch(
        boxes_true, boxes_detection
    ).T.astype(np.float64)
    crowd = np.asarray(is_crowd, dtype=bool)
    if not np.any(crowd):
        return iou

    crowd_true = boxes_true[crowd]
    rows, cols, intersections = _oriented_box_pair_intersections(
        crowd_true, boxes_detection
    )
    areas_detection = _polygon_areas(boxes_detection)
    crowd_iou = np.zeros((len(boxes_detection), len(crowd_true)), dtype=np.float64)
    # A fixed epsilon changes exact threshold matches and dominates tiny areas.
    detection_areas = areas_detection[cols]
    crowd_iou[cols, rows] = np.divide(
        intersections,
        detection_areas,
        out=np.zeros_like(intersections),
        where=detection_areas > 0,
    )
    # Intersections use float32-rounded polygons and can exceed the detection
    # area by about 1e-7, so clip as oriented_box_iou_batch does.
    iou[:, crowd] = np.clip(crowd_iou, 0.0, 1.0)
    return iou


_MaskRow: TypeAlias = npt.NDArray[np.bool_] | tuple[CompactMask, int]


def _mask_row_shape(mask: _MaskRow) -> tuple[int, ...]:
    """Return a mask row's canvas shape without decoding a compact mask."""
    return mask[0].image_shape if isinstance(mask, tuple) else mask.shape


def _compact_mask_rows(masks: Sequence[_MaskRow]) -> CompactMask:
    """Gather compact rows in evaluator order, encoding any dense rows losslessly."""
    rows = []
    for mask in masks:
        if isinstance(mask, tuple):
            source, index = mask
            rows.append(source[index : index + 1])
        else:
            dense = mask[np.newaxis, ...]
            height, width = mask.shape
            rows.append(
                CompactMask.from_dense(dense, mask_to_xyxy(dense), (height, width))
            )
    return CompactMask.merge(rows)


def _compact_mask_iou_with_jaccard(
    masks_true: CompactMask,
    masks_detection: CompactMask,
    is_crowd: list[bool],
) -> npt.NDArray[np.float64]:
    """Compute exact COCO overlap ratios from crop intersections and pixel areas."""
    area_gt = masks_true.area
    area_dt = masks_detection.area
    iou = np.zeros((len(masks_detection), len(masks_true)), dtype=np.float64)
    for gt_index, dt_index, intersection in _compact_mask_intersections(
        masks_true, masks_detection
    ):
        if intersection == 0:
            continue
        detection_area = int(area_dt[dt_index])
        union = (
            detection_area
            if is_crowd[gt_index]
            else detection_area + int(area_gt[gt_index]) - intersection
        )
        iou[dt_index, gt_index] = intersection / union
    return iou


def _mask_iou_with_jaccard(
    masks_true: Sequence[_MaskRow],
    masks_detection: Sequence[_MaskRow],
    is_crowd: list[bool],
) -> npt.NDArray[np.float64]:
    """Compute mask IoU with the COCO crowd convention.

    Crowd regions use the prediction area as the denominator. A fully covered
    nonempty prediction scores 1.0 and an empty prediction scores zero, as in
    :func:`~supervision.detection.overlap.iou.box_iou_batch_with_jaccard`.

    Args:
        masks_true: Ground-truth masks as dense `(H, W)` arrays or compact row
            references.
        masks_detection: Detection masks as dense arrays or compact row references.
        is_crowd: List indicating if each ground-truth mask is a crowd region.

    Returns:
        Array of IoU values of shape `(len(masks_detection), len(masks_true))`.

    Raises:
        ValueError: If the masks do not share the same spatial dimensions.
    """
    if len(masks_detection) == 0 or len(masks_true) == 0:
        return np.empty((len(masks_detection), len(masks_true)), dtype=np.float64)

    mask_shape = _mask_row_shape(masks_true[0])
    if any(
        _mask_row_shape(mask) != mask_shape
        for mask in itertools.chain(masks_true[1:], masks_detection)
    ):
        raise ValueError(
            "Ground-truth and detection masks must share the same spatial "
            f"dimensions; got {mask_shape} and a different shape."
        )
    if 0 in mask_shape:
        return np.zeros((len(masks_detection), len(masks_true)), dtype=np.float64)

    if any(
        isinstance(mask, tuple) for mask in itertools.chain(masks_true, masks_detection)
    ):
        return _compact_mask_iou_with_jaccard(
            _compact_mask_rows(masks_true),
            _compact_mask_rows(masks_detection),
            is_crowd,
        )

    crowd = np.asarray(is_crowd, dtype=bool)

    # pycocotools divides the pixel counts in float64 and compares the IoUs with
    # float64 thresholds. `mask_iou_batch` divides float32 counts, which rounds an
    # exact IoU such as 65/100 just below the 0.65 threshold, so count the pixels
    # here and divide in float64. float32 counts pixels exactly up to 2**24.
    pixels = int(np.prod(mask_shape))
    count_dtype = np.float32 if pixels <= 2**24 else np.float64

    # Predictions are capped at max_dets by the evaluator. Ground truths are not,
    # so only materialize GT chunks whose mask and pairwise buffers fit the budget.
    dt_flat = np.asarray(masks_detection, dtype=count_dtype).reshape(
        len(masks_detection), pixels
    )
    detection_buffer_bytes = dt_flat.nbytes
    if detection_buffer_bytes > _MASK_IOU_GT_BUFFER_BYTES:
        logger.warning(
            "Detection masks require %d bytes, exceeding the %d-byte mask IoU "
            "buffer budget; ground-truth chunking cannot reduce this floor.",
            detection_buffer_bytes,
            _MASK_IOU_GT_BUFFER_BYTES,
        )
    area_dt = dt_flat.sum(axis=1, dtype=np.float64)  # (dt,)
    iou = np.empty((len(masks_detection), len(masks_true)), dtype=np.float64)

    count_itemsize = np.dtype(count_dtype).itemsize
    per_gt_buffer_bytes = pixels * count_itemsize + 3 * len(dt_flat) * 8
    available_gt_buffer_bytes = max(
        _MASK_IOU_GT_BUFFER_BYTES - detection_buffer_bytes, 0
    )
    gt_chunk_size = max(available_gt_buffer_bytes // per_gt_buffer_bytes, 1)
    for gt_chunk_start in range(0, len(masks_true), gt_chunk_size):
        gt_chunk_stop = gt_chunk_start + gt_chunk_size
        gt_masks = np.asarray(
            masks_true[gt_chunk_start:gt_chunk_stop], dtype=count_dtype
        ).reshape(-1, pixels)
        area_inter = (dt_flat @ gt_masks.T).astype(np.float64)
        area_gt = gt_masks.sum(axis=1, dtype=np.float64)
        union = area_dt[:, None] + area_gt - area_inter
        # Use the same zero guard for both denominators without shifting exact ties.
        crowd_chunk = crowd[gt_chunk_start:gt_chunk_stop]
        if np.any(crowd_chunk):
            union[:, crowd_chunk] = area_dt[:, None]
        iou[:, gt_chunk_start:gt_chunk_stop] = np.divide(
            area_inter,
            union,
            out=np.zeros_like(area_inter),
            where=union != 0,
        )

    return iou


class ObjectSize(Enum):
    """Enum for object size."""

    ALL = "all"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


#: COCO area range `(min, max)` of each object size, in square pixels.
_OBJECT_SIZE_AREA_RANGES: dict[ObjectSize, tuple[float, float]] = {
    ObjectSize.ALL: (0, MAX_ALL_OBJECT_AREA),
    ObjectSize.SMALL: (0, SMALL_OBJECT_AREA),
    ObjectSize.MEDIUM: (SMALL_OBJECT_AREA, MEDIUM_OBJECT_AREA),
    ObjectSize.LARGE: (MEDIUM_OBJECT_AREA, MAX_ALL_OBJECT_AREA),
}

#: Suffix of the `COCOEvaluator.results` keys holding each object size's scores.
_OBJECT_SIZE_RESULT_KEYS: dict[ObjectSize, str] = {
    ObjectSize.ALL: "all_sizes",
    ObjectSize.SMALL: "small",
    ObjectSize.MEDIUM: "medium",
    ObjectSize.LARGE: "large",
}


class COCOEvaluatorParameters:
    """Parameters for COCOEvaluator."""

    def __init__(self) -> None:
        """Initialize all parameters for evaluation."""
        self.img_ids: list[int] = []
        self.cat_ids: list[int] = []

        # Thresholds are float64 as in pycocotools. IoUs and recalls are compared
        # against them, and float32 rounds some of them (e.g. 0.7) to the other side
        # of the float64 value pycocotools compares, which moves the precision
        # sampled at that recall, or the match made at that IoU, by one detection.
        # IoU thresholds [0.5, 0.55, 0.6, 0.65, ..., 0.95]
        self.iou_thrs = np.linspace(
            0.5,
            0.95,
            int(np.round((0.95 - 0.5) / 0.05)) + 1,
            endpoint=True,
            dtype=np.float64,
        )
        # 101 recall thresholds [0.0, 0.01, 0.02, ..., 1.00]
        self.rec_thrs = np.linspace(
            0.0,
            1.00,
            int(np.round((1.00 - 0.0) / 0.01)) + 1,
            endpoint=True,
            dtype=np.float64,
        )
        # 3 maximum detection thresholds [1, 10, 100]
        self.max_dets = [1, 10, 100]
        # Area ranges [0, 1e5²], [0, 32²], [32², 96²], [96², 1e5²] of all, small,
        # medium and large objects. An evaluator may keep only some of them; the
        # results of each size are found by its range, not by its position.
        self.area_range: list[list[float]] = [
            list(_OBJECT_SIZE_AREA_RANGES[size]) for size in ObjectSize
        ]


class COCOEvaluator:
    """Evaluator class to compute COCO metrics.

    Matching, accumulation and the 101-point interpolation are shared by every
    evaluator. The similarity between targets and predictions is the subclass
    hook: override `_compute_iou` to match by another similarity in `[0, 1]`,
    as the keypoint evaluator does with OKS. The override reads each
    annotation's `content` and returns a `(predictions, targets)` matrix whose
    rows are the predictions sorted by descending score (stable) and cut to
    `params.max_dets[-1]`, and whose columns keep the order of the targets, as
    `_evaluate_image` indexes it that way.
    """

    def __init__(
        self,
        coco_targets: EvaluationDataset,
        coco_predictions: EvaluationDataset,
        metric_target: MetricTarget = MetricTarget.BOXES,
    ) -> None:
        """Constructor of COCOEvaluator object.

        Args:
            coco_targets: The dataset with the ground truths.
            coco_predictions: The dataset with the predictions.
            metric_target: The type of detection data used to compute the IoU -
                boxes, masks or oriented bounding boxes.
        """
        if coco_targets is None:
            raise ValueError("coco_targets must be provided")
        if coco_predictions is None:
            raise ValueError("coco_predictions must be provided")

        self.coco_targets = coco_targets
        self.coco_predictions = coco_predictions
        self.metric_target = metric_target
        # List of dictionaries containing the evaluation results
        # len(eval_imgs) = (categories) * (area_ranges) * (images)
        # For COCO 2017: len(eval_images) = 80 * 4 * 5000 = 1600000
        self.eval_imgs: list[_TypeEvaluationImageResult | None] = []
        # Dictionary of accumulated results
        self.results: dict[str, object] = {}
        # Dictionary of targets for evaluation
        self._targets: defaultdict[tuple[int, int], list[_TypeCocoDict]] = defaultdict(
            list
        )
        self._predictions: defaultdict[tuple[int, int], list[_TypeCocoDict]] = (
            defaultdict(list)
        )
        # Parameters for evaluation
        self.params = COCOEvaluatorParameters()
        # List of results summarization
        self.stats: list[object] = []
        # Dictionary of IOUs between all targets and predictions
        self.ious: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        # Set image and category ids
        self.params.img_ids = sorted(self.coco_targets.get_image_ids())
        self.params.cat_ids = sorted(self.coco_targets.get_category_ids())

    def _prepare_targets_and_predictions(self) -> None:
        """Prepare targets and predictions for evaluation."""
        # Get the target samples for the evaluation
        annotation_ids = self.coco_targets.get_annotation_ids(
            img_ids=self.params.img_ids, cat_ids=self.params.cat_ids
        )
        targets = self.coco_targets.get_annotations(annotation_ids)
        # Get the prediction samples for the evaluation
        prediction_ids = self.coco_predictions.get_annotation_ids(
            img_ids=self.params.img_ids, cat_ids=self.params.cat_ids
        )
        predictions = self.coco_predictions.get_annotations(prediction_ids)

        # Set ignore flag
        for gt in targets:
            ignore = int(gt.get("ignore", 0))
            iscrowd = int(gt.get("iscrowd", 0))
            gt["ignore"] = int(bool(ignore or iscrowd))

        # Select targets
        self._targets = defaultdict(list)
        for gt in targets:
            self._targets[gt["image_id"], gt["category_id"]].append(gt)

        # Select predictions
        self._predictions = defaultdict(list)
        for dt in predictions:
            self._predictions[dt["image_id"], dt["category_id"]].append(dt)

        # Initialize evaluation results
        self.eval_imgs = []
        self.results = {}

    def _compute_iou(self, img_id: int, cat_id: int) -> npt.NDArray[np.float64]:
        """Compute the IoU between the targets and predictions for a given image and
        category, using boxes, masks or oriented bounding boxes depending on the
        configured metric target.

        Args:
            img_id: The image id.
            cat_id: The category id.

        Returns:
            The IoU between the targets and predictions.
        """
        gt = self._targets[img_id, cat_id]
        dt = self._predictions[img_id, cat_id]

        # If there is nothing to evaluate
        if len(gt) == 0 and len(dt) == 0:
            empty_result: npt.NDArray[np.float64] = np.array([], dtype=np.float64)
            return empty_result

        # Sort predictions by highest score first
        inds = np.argsort([-d["score"] for d in dt], kind="stable")
        dt = [dt[i] for i in inds]

        # Truncate the predictions if there are more predictions than the max detections
        # to evaluate
        if len(dt) > self.params.max_dets[-1]:
            dt = dt[0 : self.params.max_dets[-1]]

        # Get the iscrowd flag for each gt
        is_crowd = [bool(o["iscrowd"]) for o in gt]

        # Compute iou between each prediction and gt region
        if self.metric_target == MetricTarget.MASKS:
            iou = _mask_iou_with_jaccard(
                [
                    g["compact_mask"] if "compact_mask" in g else g["content"]
                    for g in gt
                ],
                [
                    d["compact_mask"] if "compact_mask" in d else d["content"]
                    for d in dt
                ],
                is_crowd,
            )
        elif self.metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
            if len(gt) == 0 or len(dt) == 0:
                iou = np.empty((len(dt), len(gt)), dtype=np.float64)
            else:
                iou = _oriented_box_iou_with_jaccard(
                    np.stack([g["content"] for g in gt]),
                    np.stack([d["content"] for d in dt]),
                    is_crowd,
                )
        else:
            gt_boxes = [g["bbox"] for g in gt]
            dt_boxes = [d["bbox"] for d in dt]
            iou = box_iou_batch_with_jaccard(gt_boxes, dt_boxes, is_crowd)
        return iou.astype(np.float64)

    def _evaluate_image(
        self,
        img_id: int,
        cat_id: int,
        area_range: list[float] | tuple[float, float],
        max_det: int,
    ) -> _TypeEvaluationImageResult | None:
        """
        Perform evaluation for single category and image.
        Args:
            img_id: The image id.
            cat_id: The category id.
            area_range: The area range.
            max_det: The maximum number of detections.

        Returns:
            The evaluation results.
        """
        # Get targets (gt) and predictions (dt) for the given image and category
        gt: list[_TypeCocoDict] = self._targets[img_id, cat_id]
        dt: list[_TypeCocoDict] = self._predictions[img_id, cat_id]

        # If there is nothing to evaluate
        if len(gt) == 0 and len(dt) == 0:
            return None

        min_area, max_area = area_range

        # Create an `_ignore` flag for targets if they are set as ignore or their area
        # is not in the range [min_area, max_area]
        for g in gt:
            if g["ignore"] or not (min_area <= g["area"] <= max_area):
                g["_ignore"] = 1
            else:
                g["_ignore"] = 0

        # Sort ground-truths by ignore flag (0: non ignored, 1: ignored)
        gt_sorted = np.argsort([g["_ignore"] for g in gt], kind="stable")
        gt = [gt[i] for i in gt_sorted]

        # Sort predictions by scores in descending order
        dt_sorted = np.argsort([-d["score"] for d in dt], kind="stable")
        dt = [dt[i] for i in dt_sorted[0:max_det]]

        # Load computed ious for the given image and category
        ious = (
            self.ious[img_id, cat_id][:, gt_sorted]
            if len(self.ious[img_id, cat_id]) > 0
            else self.ious[img_id, cat_id]
        )

        # Get the number of thresholds, ground truths and detections
        num_thresholds = len(self.params.iou_thrs)
        num_ground_truths = len(gt)
        num_detections = len(dt)

        # Initialize matches: 0 means no match
        gt_matches = np.zeros((num_thresholds, num_ground_truths), dtype=np.int64)
        dt_matches = np.zeros((num_thresholds, num_detections), dtype=np.int64)
        # Initialize ignore flags: 0 means no ignore
        gt_ignore = np.array([g["_ignore"] for g in gt], dtype=np.int64)
        dt_ignore = np.zeros((num_thresholds, num_detections), dtype=np.bool_)
        if len(ious) != 0:
            is_crowd = np.array(
                [bool(int(g.get("iscrowd", 0))) for g in gt], dtype=np.bool_
            )
            gt_ids = np.array([g["id"] for g in gt], dtype=np.int64)
            is_kept = gt_ignore == 0
            thresholds = np.minimum(self.params.iou_thrs, 1 - 1e-10)[:, np.newaxis]
            available = (gt_matches <= 0) | is_crowd
            reachable = (ious[:num_detections] >= thresholds.min()).any(axis=1)
            for det_idx in np.flatnonzero(reachable):
                candidates = (ious[det_idx] >= thresholds) & available
                # COCO stops at ignored targets once a kept target matched.
                has_kept = (candidates & is_kept).any(axis=1, keepdims=True)
                candidates &= is_kept | ~has_kept
                matched = np.flatnonzero(candidates.any(axis=1))
                if matched.size == 0:
                    continue
                scores = np.where(candidates[matched], ious[det_idx], -np.inf)
                best = num_ground_truths - 1 - np.argmax(scores[:, ::-1], axis=1)
                dt_ignore[matched, det_idx] = gt_ignore[best]
                dt_matches[matched, det_idx] = gt_ids[best]
                gt_matches[matched, best] = dt[det_idx]["id"]
                available[matched, best] = (gt_matches[matched, best] <= 0) | (
                    is_crowd[best]
                )

        # Set unmatched detections outside of area range to ignore
        area_range_mask = np.array(
            [d["area"] < min_area or d["area"] > max_area for d in dt]
        ).reshape((1, len(dt)))

        # Update the ignore flags for detections
        dt_ignore = np.logical_or(
            dt_ignore,
            np.logical_and(
                dt_matches == 0, np.repeat(area_range_mask, num_thresholds, 0)
            ),
        )

        return {
            "image_id": img_id,
            "category_id": cat_id,
            "area_range": area_range,
            "max_det": max_det,
            "dt_ids": [d["id"] for d in dt],
            "gt_ids": [g["id"] for g in gt],
            "dtMatches": dt_matches,
            "gtMatches": gt_matches,
            "dtScores": [d["score"] for d in dt],
            "gtIgnore": gt_ignore,
            "dtIgnore": dt_ignore,
        }

    def _accumulate(self) -> None:
        """Accumulate per image evaluation results and store the result in
        self.results."""
        # Get the number of thresholds, categories, area ranges, and max detections
        num_iou_thresholds = len(self.params.iou_thrs)
        num_recall_thresholds = len(self.params.rec_thrs)
        num_categories = len(self.params.cat_ids)
        num_area_ranges = len(self.params.area_range)
        num_max_detections = len(self.params.max_dets)
        num_imgs = len(self.params.img_ids)

        # Initialize precision, recall, and scores arrays
        # -1 means absent categories
        precision = -np.ones(
            (
                num_iou_thresholds,
                num_recall_thresholds,
                num_categories,
                num_area_ranges,
                num_max_detections,
            ),
            dtype=np.float32,
        )
        recall = -np.ones(
            (num_iou_thresholds, num_categories, num_area_ranges, num_max_detections),
            dtype=np.float32,
        )
        scores = -np.ones(
            (
                num_iou_thresholds,
                num_recall_thresholds,
                num_categories,
                num_area_ranges,
                num_max_detections,
            ),
            dtype=np.float32,
        )

        # Create sets for indexing
        set_categories = set(self.params.cat_ids)
        set_area_ranges: set[tuple[float, ...]] = {
            tuple(a) for a in self.params.area_range
        }
        set_max_detections = set(self.params.max_dets)
        set_image_ids = set(self.params.img_ids)

        # Select category indexes to evaluate
        selected_category_ids = [
            n for n, k in enumerate(self.params.cat_ids) if k in set_categories
        ]
        # Select max detections to evaluate
        selected_max_detections = [
            m for m in self.params.max_dets if m in set_max_detections
        ]
        # Select area ranges to evaluate
        selected_area_ranges_ids = [
            idx
            for idx, area in enumerate(self.params.area_range)
            if tuple(area) in set_area_ranges
        ]
        # Select image indexes to evaluate
        image_inds = [
            n for n, i in enumerate(self.params.img_ids) if i in set_image_ids
        ]

        # Evaluating at all categories, area ranges, max number of detections, and
        # IoU thresholds

        # Loop through categories
        for cat_idx, cat_eval_idx in enumerate(selected_category_ids):
            cat_offset = cat_eval_idx * num_area_ranges * num_imgs

            # Loop through area ranges
            for area_idx, area_eval_idx in enumerate(selected_area_ranges_ids):
                area_offset = area_eval_idx * num_imgs

                # Loop through max detections
                for max_det_idx, max_det in enumerate(selected_max_detections):
                    eval_img_data_raw = [
                        self.eval_imgs[cat_offset + area_offset + i] for i in image_inds
                    ]
                    eval_img_data: list[_TypeEvaluationImageResult] = [
                        e for e in eval_img_data_raw if e is not None
                    ]

                    # No image to evaluate
                    if len(eval_img_data) == 0:
                        continue

                    # Sort detected scores in descending order
                    dt_scores = np.concatenate(
                        [e["dtScores"][0:max_det] for e in eval_img_data]
                    )
                    inds = np.argsort(-dt_scores, kind="stable")
                    dt_scores_sorted = dt_scores[inds]

                    # Get matches and ignored matches
                    dt_matches = np.concatenate(
                        [e["dtMatches"][:, 0:max_det] for e in eval_img_data], axis=1
                    )[:, inds]
                    dt_ignored = np.concatenate(
                        [e["dtIgnore"][:, 0:max_det] for e in eval_img_data], axis=1
                    )[:, inds]

                    # Get ignored ground truth objects
                    gt_ignored = np.concatenate([e["gtIgnore"] for e in eval_img_data])
                    num_non_ignored_gt = np.count_nonzero(gt_ignored == 0)

                    # No ground truth objects to evaluate
                    if num_non_ignored_gt == 0:
                        continue

                    # Compute true positives and false positives
                    true_positives = np.logical_and(
                        dt_matches, np.logical_not(dt_ignored)
                    )
                    false_positives = np.logical_and(
                        np.logical_not(dt_matches), np.logical_not(dt_ignored)
                    )

                    tp_sum = np.cumsum(true_positives, axis=1).astype(dtype=np.float64)
                    fp_sum = np.cumsum(false_positives, axis=1).astype(dtype=np.float64)

                    # Loop through thresholds
                    for iou_thresh_idx, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                        tp = np.array(tp)
                        fp = np.array(fp)
                        num_tps = len(tp)
                        # Recall: TP / Total number of ground truth objects
                        rc = tp / num_non_ignored_gt
                        # Precision: TP / (FP + TP)
                        pr = (tp / (fp + tp + EPS)).tolist()
                        # List to compute the precision at each recall threshold
                        precision_at_recall = [0.0] * num_recall_thresholds
                        # List to compute the score at each recall threshold
                        score_at_recall = [0.0] * num_recall_thresholds

                        # Set recall to either the final recall value or 0 (when there
                        # is no TP)
                        recall[iou_thresh_idx, cat_idx, area_idx, max_det_idx] = (
                            rc[-1] if num_tps else 0
                        )

                        # Loop through precision values
                        for i in range(num_tps - 1, 0, -1):
                            if pr[i] > pr[i - 1]:
                                pr[i - 1] = pr[i]

                        recall_inds: npt.NDArray[np.int_] = np.searchsorted(
                            rc, self.params.rec_thrs, side="left"
                        )
                        recall_inds_list: list[int] = recall_inds.tolist()
                        for ri, pos_idx_value in enumerate(recall_inds_list):
                            # Ensure pi is within the range of both arrays
                            pos_idx_int: int = int(pos_idx_value)
                            # Skip a threshold above the final recall: `searchsorted`
                            # returns `len(rc)` there; the 2nd check bounds the scores.
                            if 0 <= pos_idx_int < len(pr) and pos_idx_int < len(
                                dt_scores_sorted
                            ):
                                precision_at_recall[ri] = pr[pos_idx_int]
                                score_at_recall[ri] = dt_scores_sorted[pos_idx_int]

                        # Convert precision to numpy array
                        precision[iou_thresh_idx, :, cat_idx, area_idx, max_det_idx] = (
                            np.array(precision_at_recall, dtype=np.float32)
                        )
                        # Convert scores to numpy array
                        scores[iou_thresh_idx, :, cat_idx, area_idx, max_det_idx] = (
                            np.array(score_at_recall, dtype=np.float32)
                        )

        self.results = {
            "params": self.params,
            "counts": [
                num_iou_thresholds,
                num_recall_thresholds,
                num_categories,
                num_area_ranges,
                num_max_detections,
            ],
            "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "precision": precision,
            "recall": recall,
            "scores": scores,
        }

        # Helper function to compute average precision while handling -1 sentinel values
        def compute_average_precision(
            precision_slice: npt.NDArray[np.float32],
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """Compute average precision while handling -1 sentinel values."""
            valid_mask = precision_slice != -1
            valid_precision = np.where(valid_mask, precision_slice, np.float32(0.0))

            def mean_with_mask(
                axis: int | tuple[int, ...],
            ) -> npt.NDArray[np.float64]:
                sums = valid_precision.sum(axis=axis, dtype=np.float64)
                counts = valid_mask.sum(axis=axis)
                means: npt.NDArray[np.float64] = np.divide(
                    sums,
                    counts,
                    out=np.full(sums.shape, -1.0, dtype=np.float64),
                    where=counts > 0,
                )
                return means

            mAP_scores = mean_with_mask((1, 2))
            ap_per_class = mean_with_mask(1).transpose(1, 0)
            return mAP_scores, ap_per_class

        # Average precision per object size at the largest max detections (100 for
        # boxes, masks and oriented boxes; `max_dets` is sorted in `evaluate`).
        # Each size is looked up by its area range, because an evaluator may keep
        # only some sizes (keypoints have no small one); a size that was not
        # evaluated gets `-1` sentinel scores, so every results key exists.
        largest_max_dets_idx = len(self.params.max_dets) - 1
        evaluated_area_ranges = [tuple(area) for area in self.params.area_range]
        size_scores: dict[str, npt.NDArray[np.float64]] = {}
        for size, key in _OBJECT_SIZE_RESULT_KEYS.items():
            area_range = _OBJECT_SIZE_AREA_RANGES[size]
            if area_range in evaluated_area_ranges:
                # Average precision [threshold, recall, classes]; the means skip
                # the -1 sentinel of absent classes.
                area_range_idx = evaluated_area_ranges.index(area_range)
                mAP_scores, ap_per_class = compute_average_precision(
                    precision[:, :, :, area_range_idx, largest_max_dets_idx]
                )
            else:
                mAP_scores = np.full(num_iou_thresholds, -1.0)
                ap_per_class = np.full((num_categories, num_iou_thresholds), -1.0)
            size_scores[f"mAP_scores_{key}"] = mAP_scores
            size_scores[f"ap_per_class_{key}"] = ap_per_class

        self.results = {
            "params": self.params,
            "counts": [
                num_iou_thresholds,
                num_recall_thresholds,
                num_categories,
                num_area_ranges,
                num_max_detections,
            ],
            "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "precision": precision,
            "recall": recall,
            "scores": scores,
            **size_scores,
        }

    def _pycocotools_summarize(self) -> None:
        """Compute and display summary metrics for evaluation results."""

        def _summarize(
            use_ap: bool = True,
            iou_thr: float | None = None,
            area_range: ObjectSize = ObjectSize.ALL,
            max_dets: int = 100,
        ) -> float:
            iStr = " {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.10f}"
            titleStr = "Average Precision" if use_ap else "Average Recall"
            typeStr = "(AP)" if use_ap else "(AR)"
            iou_str = (
                f"{self.params.iou_thrs[0]:0.2f}:{self.params.iou_thrs[-1]:0.2f}"
                if iou_thr is None
                else f"{iou_thr:0.2f}"
            )
            # Look the size up by its area range, not its enum position, since
            # an evaluator may keep only some sizes (keypoints have no small one).
            evaluated_area_ranges = [tuple(area) for area in self.params.area_range]
            area_range_idx = evaluated_area_ranges.index(
                _OBJECT_SIZE_AREA_RANGES[area_range]
            )
            max_detections_idx = self.params.max_dets.index(max_dets)
            if use_ap:
                # Dimension of precision:
                # threshold x recall x classes x areas x max detections
                s: npt.NDArray[np.float32] = np.asarray(
                    self.results["precision"], dtype=np.float32
                )
                # IOU
                if iou_thr is not None:
                    t = np.where(iou_thr == self.params.iou_thrs)[0]
                    s = s[t]
                s = s[:, :, :, area_range_idx, max_detections_idx]
            else:
                # Dimension of recall:
                # threshold x classes x areas x max detections
                s = np.asarray(self.results["recall"], dtype=np.float32)
                if iou_thr is not None:
                    t = np.where(iou_thr == self.params.iou_thrs)[0]
                    s = s[t]
                s = s[:, :, area_range_idx, max_detections_idx]
            if len(s[s > -1]) == 0:
                mean_s = -1.0
            else:
                mean_s = float(np.mean(s[s > -1]))
            logger.info(
                iStr.format(titleStr, typeStr, iou_str, area_range, max_dets, mean_s)
            )
            return mean_s

        def _summarize_predictions() -> npt.NDArray[np.float32]:
            stats: npt.NDArray[np.float32] = np.zeros((12,), dtype=np.float32)
            stats[0] = _summarize(use_ap=True, max_dets=self.params.max_dets[2])
            stats[1] = _summarize(
                use_ap=True, iou_thr=0.5, max_dets=self.params.max_dets[2]
            )
            stats[2] = _summarize(
                use_ap=True, iou_thr=0.75, max_dets=self.params.max_dets[2]
            )
            stats[3] = _summarize(
                use_ap=True,
                area_range=ObjectSize.SMALL,
                max_dets=self.params.max_dets[2],
            )
            stats[4] = _summarize(
                use_ap=True,
                area_range=ObjectSize.MEDIUM,
                max_dets=self.params.max_dets[2],
            )
            stats[5] = _summarize(
                use_ap=True,
                area_range=ObjectSize.LARGE,
                max_dets=self.params.max_dets[2],
            )
            stats[6] = _summarize(use_ap=False, max_dets=self.params.max_dets[0])
            stats[7] = _summarize(use_ap=False, max_dets=self.params.max_dets[1])
            stats[8] = _summarize(use_ap=False, max_dets=self.params.max_dets[2])
            stats[9] = _summarize(
                use_ap=False,
                area_range=ObjectSize.SMALL,
                max_dets=self.params.max_dets[2],
            )
            stats[10] = _summarize(
                use_ap=False,
                area_range=ObjectSize.MEDIUM,
                max_dets=self.params.max_dets[2],
            )
            stats[11] = _summarize(
                use_ap=False,
                area_range=ObjectSize.LARGE,
                max_dets=self.params.max_dets[2],
            )
            return stats

        if len(self.results) != 0:
            self.stats = _summarize_predictions().tolist()

    def evaluate(self) -> None:
        """Evaluate all images and retain the per-image results."""
        # Keep integer keys exact when NumPy would promote mixed ranges to float.
        self.params.img_ids = sorted(set(self.params.img_ids))
        self.params.cat_ids = list(np.unique(self.params.cat_ids))
        self.params.max_dets = sorted(self.params.max_dets)

        self._prepare_targets_and_predictions()

        # Compute IOUs between all targets and predictions for all images and categories
        self.ious = {
            (img_id, cat_id): self._compute_iou(img_id, cat_id)
            for img_id in self.params.img_ids
            for cat_id in self.params.cat_ids
        }

        # Evaluate at the largest configured prediction limit.
        max_det = self.params.max_dets[-1]

        # Evaluate each image with all categories, area range and max detections
        self.eval_imgs = [
            self._evaluate_image(img_id, cat_id, area_range, max_det)
            for cat_id in self.params.cat_ids
            for area_range in self.params.area_range
            for img_id in self.params.img_ids
        ]

        # Accumulate results
        self._accumulate()


class MeanAveragePrecision(Metric[MeanAveragePrecisionResult]):
    """Mean Average Precision (mAP) is a metric used to evaluate object detection
    models. It is the average of the precision-recall curves at different IoU
    thresholds.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> from supervision.metrics import MeanAveragePrecision
        >>> predictions = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0]),
        ...     confidence=np.array([0.9])
        ... )
        >>> targets = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0])
        ... )
        >>> map_metric = MeanAveragePrecision()
        >>> map_result = map_metric.update(predictions, targets).compute()
        >>> round(float(map_result.map50), 2)
        1.0
        >>> print(map_result)
        Average Precision (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 1.000
        Average Precision (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 1.000
        Average Precision (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 1.000
        Average Precision (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 1.000
        Average Precision (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = -1.000
        Average Precision (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000

        ```

    ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/mAP_plot_example.png
    ){ align=center width="800" }
    """

    def __init__(
        self,
        metric_target: MetricTarget = MetricTarget.BOXES,
        class_agnostic: bool = False,
        class_mapping: dict[int, int] | None = None,
        image_indices: list[int] | None = None,
        *,
        max_detection_thresholds: Sequence[int] = (1, 10, 100),
    ) -> None:
        """Initialize the Mean Average Precision metric.

        Args:
            metric_target: The type of detection data to use.
            class_agnostic: Whether to treat all data as a single class with ID `-1`.
                Detections without class IDs join that class when any input has
                class IDs, and otherwise keep the default class `0`.
            class_mapping: A dictionary to map class IDs to new IDs. With
                `class_agnostic=True` and any input that has class IDs, it must
                contain key `-1`, which maps the single merged class. It is not
                used when no input has class IDs.
            image_indices: One unique ID per image, in update order. Only IDs
                for images accumulated since the last reset are used. Omit this
                argument to assign sequential IDs automatically. Repeated IDs are
                deprecated in `0.34.4` and raise `ValueError` from `0.37.0`; until
                then predictions can match targets of other images with the same
                ID.
            max_detection_thresholds: Exactly three strictly increasing positive
                integer limits, defaulting to COCO's `(1, 10, 100)`. AP uses the
                largest limit: the highest-confidence predictions per image and
                category after class mapping or class-agnostic merging. Ground
                truths are not capped. For dense scenes, use `(1, 10, 1000)`.
                Results using different limits are different metrics and should
                not be compared as standard COCO AP@100.

        Raises:
            ValueError: If `max_detection_thresholds` is not a sequence of three
                strictly increasing positive integers.

        Example:
            ```pycon
            >>> metric = MeanAveragePrecision(max_detection_thresholds=(1, 10, 1000))

            ```
        """
        thresholds = tuple(max_detection_thresholds)
        # Accept only three strictly increasing positive integer limits.
        if (
            # Not exactly three limits, so the ordering check below can index them.
            len(thresholds) != 3
            # Not a plain `int` (`bool` and NumPy ints fail) or not positive; this
            # runs before the ordering check, which compares the limits as integers.
            or any(type(limit) is not int or limit <= 0 for limit in thresholds)
            # Limits that do not strictly increase from first to last.
            or not thresholds[0] < thresholds[1] < thresholds[2]
        ):
            raise ValueError(
                "max_detection_thresholds must contain exactly three strictly "
                "increasing positive integers."
            )
        self._max_detection_thresholds = thresholds
        self._metric_target = metric_target
        self._class_agnostic = class_agnostic

        self._predictions_list: list[Detections] = []
        self._targets_list: list[Detections] = []
        self._class_mapping = class_mapping
        self._image_indices = image_indices

    def reset(self) -> None:
        """Reset the metric to its initial state, clearing all stored data."""
        self._predictions_list = []
        self._targets_list = []

    def update(
        self,
        predictions: Detections | list[Detections],
        targets: Detections | list[Detections],
    ) -> MeanAveragePrecision:
        """Add new predictions and targets to the metric, but do not compute the result.

        Args:
            predictions: The predicted detections.
            targets: The ground-truth detections.

        Returns:
            The updated metric instance.
        """
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]

        if len(predictions) != len(targets):
            raise ValueError(
                f"The number of predictions ({len(predictions)}) and"
                f" targets ({len(targets)}) during the update must be the same."
            )

        if self._class_agnostic:
            # Relabel private copies so caller-owned detections stay as passed in.
            predictions = deepcopy(predictions)
            targets = deepcopy(targets)

            for prediction in predictions:
                if prediction.class_id is not None:
                    prediction.class_id = _agnostic_class_ids(len(prediction))
            for target in targets:
                if target.class_id is not None:
                    target.class_id = _agnostic_class_ids(len(target))

        self._predictions_list.extend(predictions)
        self._targets_list.extend(targets)

        return self

    def _detections_content(
        self, detections: Detections
    ) -> npt.NDArray[Any] | CompactMask | None:
        """Return per-detection masks or oriented boxes for the metric target, or `None`
        for the box target and for empty detections.

        Preserve oriented-box precision so IoU can translate large coordinates before
        converting them to its local float32 geometry.
        """
        if self._metric_target == MetricTarget.BOXES or len(detections) == 0:
            return None
        if self._metric_target == MetricTarget.MASKS:
            if detections.mask is None:
                raise ValueError(
                    "MeanAveragePrecision with `MetricTarget.MASKS` requires"
                    " masks on both predictions and targets."
                )
            if isinstance(detections.mask, CompactMask):
                return detections.mask
            if np.ma.isMaskedArray(detections.mask):
                # Filling can preserve the backing subclass and its cast override.
                return np.asarray(np.ma.filled(detections.mask, False), dtype=bool)
            return detections.mask.astype(bool)
        if self._metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
            obb = detections.data.get(ORIENTED_BOX_COORDINATES)
            if obb is None:
                raise ValueError(
                    "MeanAveragePrecision with"
                    " `MetricTarget.ORIENTED_BOUNDING_BOXES` requires"
                    f" `{ORIENTED_BOX_COORDINATES}` in `data` on both"
                    " predictions and targets."
                )
            return np.asarray(obb).reshape(-1, 4, 2)
        raise ValueError(f"Invalid metric target: {self._metric_target}")

    def _content_area(
        self, xywh: list[float], content: npt.NDArray[Any] | None, idx: int
    ) -> float:
        """Compute the default annotation area for the metric target: bbox area for
        boxes, pixel count for masks, polygon area for oriented boxes."""
        if content is None:
            return float(xywh[2] * xywh[3])
        if self._metric_target == MetricTarget.MASKS:
            return float(np.count_nonzero(content[idx]))
        return float(_polygon_areas(content[idx : idx + 1])[0])

    def _prepare_targets(
        self, targets: list[Detections]
    ) -> dict[str, list[_TypeCocoDict]]:
        """Transform targets into a dictionary that can be used by the COCO
        evaluator."""
        images: list[_TypeCocoDict] = [{"id": img_id} for img_id in range(len(targets))]
        if self._image_indices is not None:
            try:
                images = [{"id": self._image_indices[img["id"]]} for img in images]
            except IndexError as exc:
                raise ValueError(
                    "Not enough image_indices: provide one per image."
                ) from exc
            # COCO groups detections by image ID. A repeated ID would let a
            # prediction match a target from a different image.
            if len({img["id"] for img in images}) != len(images):
                warn_deprecated(
                    "Repeating an ID in `image_indices` is deprecated in `0.34.4` and "
                    "raises `ValueError` from `0.37.0`. Predictions can match targets "
                    "of other images with the same ID, so the score can be wrong. "
                    "Pass one unique ID per image."
                )
        # Annotations list
        annotations: list[_TypeCocoDict] = []
        for image_id, image_targets in enumerate(targets):
            if self._image_indices is not None:
                image_id = self._image_indices[image_id]

            if image_targets.xyxy is None or len(image_targets) == 0:
                continue

            crowd_flags = _target_flags(image_targets, ISCROWD_DATA_FIELD)
            ignore_flags = _target_flags(image_targets, "ignore")
            content = self._detections_content(image_targets)
            compact_areas = content.area if isinstance(content, CompactMask) else None
            # Native Python scalars avoid overflowing narrow NumPy dtypes when
            # subtracting corners or multiplying the resulting box extents.
            for target_idx, xyxy in enumerate(image_targets.xyxy.tolist()):
                xywh = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]

                # Default values
                category_id = 0

                if image_targets.class_id is not None:
                    cls_id = image_targets.class_id[target_idx]
                    if self._class_mapping is not None:
                        category_id = self._class_mapping[int(cls_id)]
                    else:
                        category_id = int(cls_id)

                # Use area from data if available, otherwise calculate from the
                # metric target content (bbox, mask or oriented box)
                area = None
                # Take the stored area of each target when `data` carries one.
                if (
                    # The key lookup needs a mapping, so `None` is ruled out first.
                    image_targets.data is not None
                    and AREA_DATA_FIELD in image_targets.data
                ):
                    # float64, as in pycocotools: float32 rounds areas near 32² or
                    # 96² onto the limit, which puts the target in two buckets.
                    area_data: npt.NDArray[np.float64] = np.asarray(
                        image_targets.data[AREA_DATA_FIELD], dtype=np.float64
                    )
                    area = float(area_data[target_idx])

                if area is None:
                    if compact_areas is not None:
                        area = float(compact_areas[target_idx])
                    else:
                        area = self._content_area(
                            xywh, cast(npt.NDArray[Any] | None, content), target_idx
                        )

                iscrowd = 0 if crowd_flags is None else int(crowd_flags[target_idx])
                ignore = 0 if ignore_flags is None else int(ignore_flags[target_idx])

                dict_annotation: _TypeCocoDict = {
                    "area": area,
                    "iscrowd": iscrowd,
                    "image_id": image_id,
                    "bbox": xywh,
                    "category_id": category_id,
                    "id": len(annotations) + 1,  # Start IDs from 1 (0 means no match)
                    "ignore": ignore,
                }
                if isinstance(content, CompactMask):
                    dict_annotation["compact_mask"] = (content, target_idx)
                elif content is not None:
                    dict_annotation["content"] = content[target_idx]
                annotations.append(dict_annotation)
        # Category list
        all_cat_ids = {annotation["category_id"] for annotation in annotations}
        categories: list[_TypeCocoDict] = [{"id": cat_id} for cat_id in all_cat_ids]
        # Create coco dictionary
        return {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

    def _prepare_predictions(
        self, predictions: list[Detections]
    ) -> list[_TypeCocoDict]:
        """Transform predictions into a list of predictions that can be used by the COCO
        evaluator."""
        coco_predictions: list[_TypeCocoDict] = []
        for image_id, image_predictions in enumerate(predictions):
            if self._image_indices is not None:
                image_id = self._image_indices[image_id]

            if image_predictions.xyxy is None:
                continue

            content = self._detections_content(image_predictions)
            compact_areas = content.area if isinstance(content, CompactMask) else None
            # Match target preparation: overflow would also change whether an
            # unmatched prediction is ignored in each area bucket.
            for pred_idx, xyxy in enumerate(image_predictions.xyxy.tolist()):
                xywh = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]

                category_id = 0
                score = 0.0

                if image_predictions.class_id is not None:
                    cls_id = image_predictions.class_id[pred_idx]
                    if self._class_mapping is not None:
                        category_id = self._class_mapping[int(cls_id)]
                    else:
                        category_id = int(cls_id)

                if image_predictions.confidence is not None:
                    score = float(image_predictions.confidence[pred_idx])

                # pycocotools `loadRes` sizes every result by its own bbox or
                # mask, so area metadata on predictions must not change the
                # size bucket of an unmatched prediction.
                if compact_areas is not None:
                    area = float(compact_areas[pred_idx])
                else:
                    area = self._content_area(
                        xywh, cast(npt.NDArray[Any] | None, content), pred_idx
                    )

                dict_prediction: _TypeCocoDict = {
                    "image_id": image_id,
                    "bbox": xywh,
                    "score": score,
                    "category_id": category_id,
                    "area": area,
                    "id": len(coco_predictions) + 1,
                }
                if isinstance(content, CompactMask):
                    dict_prediction["compact_mask"] = (content, pred_idx)
                elif content is not None:
                    dict_prediction["content"] = content[pred_idx]
                coco_predictions.append(dict_prediction)
        return coco_predictions

    def compute(self) -> MeanAveragePrecisionResult:
        """
        Calculate Mean Average Precision based on predicted and ground-truth
        detections at different thresholds using the COCO evaluation metrics.
        Source: https://github.com/rafaelpadilla/review_object_detection_metrics

        Returns:
            The Mean Average Precision result.

        Raises:
            ValueError: If the accumulated prediction and target counts differ,
                or if `image_indices` is too short for the accumulated images.
        """
        total_images_predictions = len(self._predictions_list)
        total_images_targets = len(self._targets_list)

        if total_images_predictions != total_images_targets:
            raise ValueError(
                f"The number of predictions ({total_images_predictions}) and"
                f" targets ({total_images_targets}) during the evaluation must be"
                " the same."
            )

        predictions_list = self._predictions_list
        targets_list = self._targets_list
        if self._class_agnostic:
            detections = predictions_list + targets_list
            # All-unlabeled inputs keep their default category; mixed inputs
            # must join the class assigned to labeled detections in update.
            # Relabeled shallow copies keep the stored detections unmodified.
            if any(d.class_id is not None and len(d) > 0 for d in detections):
                predictions_list = [
                    _with_agnostic_class_id(d) for d in predictions_list
                ]
                targets_list = [_with_agnostic_class_id(d) for d in targets_list]

        dict_targets = self._prepare_targets(targets_list)
        lst_predictions = self._prepare_predictions(predictions_list)
        # Create a coco object with the targets
        coco_gt = EvaluationDataset(targets=dict_targets)
        # Include the predictions to coco object
        coco_det = coco_gt.load_predictions(lst_predictions)
        # Create a coco evaluator with the predictions
        cocoEval = COCOEvaluator(coco_gt, coco_det, metric_target=self._metric_target)

        cocoEval.params.max_dets = list(self._max_detection_thresholds)

        # Evaluate on all images
        cocoEval.evaluate()

        # Create MeanAveragePrecisionResult object for small objects
        mAP_small = MeanAveragePrecisionResult(
            metric_target=self._metric_target,
            is_class_agnostic=self._class_agnostic,
            max_detection_thresholds=self._max_detection_thresholds,
            mAP_scores=np.asarray(
                cocoEval.results["mAP_scores_small"], dtype=np.float64
            ),
            ap_per_class=np.asarray(
                cocoEval.results["ap_per_class_small"], dtype=np.float64
            ),
            iou_thresholds=np.asarray(cocoEval.params.iou_thrs, dtype=np.float64),
            matched_classes=np.asarray(cocoEval.params.cat_ids, dtype=np.int32),
        )
        # Create MeanAveragePrecisionResult object for medium objects
        mAP_medium = MeanAveragePrecisionResult(
            metric_target=self._metric_target,
            is_class_agnostic=self._class_agnostic,
            max_detection_thresholds=self._max_detection_thresholds,
            mAP_scores=np.asarray(
                cocoEval.results["mAP_scores_medium"], dtype=np.float64
            ),
            ap_per_class=np.asarray(
                cocoEval.results["ap_per_class_medium"], dtype=np.float64
            ),
            iou_thresholds=np.asarray(cocoEval.params.iou_thrs, dtype=np.float64),
            matched_classes=np.asarray(cocoEval.params.cat_ids, dtype=np.int32),
        )
        # Create MeanAveragePrecisionResult object for large objects
        mAP_large = MeanAveragePrecisionResult(
            metric_target=self._metric_target,
            is_class_agnostic=self._class_agnostic,
            max_detection_thresholds=self._max_detection_thresholds,
            mAP_scores=np.asarray(
                cocoEval.results["mAP_scores_large"], dtype=np.float64
            ),
            ap_per_class=np.asarray(
                cocoEval.results["ap_per_class_large"], dtype=np.float64
            ),
            iou_thresholds=np.asarray(cocoEval.params.iou_thrs, dtype=np.float64),
            matched_classes=np.asarray(cocoEval.params.cat_ids, dtype=np.int32),
        )

        # Create the final MeanAveragePrecisionResult object
        mAP_result = MeanAveragePrecisionResult(
            metric_target=self._metric_target,
            is_class_agnostic=self._class_agnostic,
            max_detection_thresholds=self._max_detection_thresholds,
            mAP_scores=np.asarray(
                cocoEval.results["mAP_scores_all_sizes"], dtype=np.float64
            ),
            ap_per_class=np.asarray(
                cocoEval.results["ap_per_class_all_sizes"], dtype=np.float64
            ),
            iou_thresholds=np.asarray(cocoEval.params.iou_thrs, dtype=np.float64),
            matched_classes=np.asarray(cocoEval.params.cat_ids, dtype=np.int32),
            small_objects=mAP_small,
            medium_objects=mAP_medium,
            large_objects=mAP_large,
        )
        return mAP_result
