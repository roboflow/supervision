"""Measure compact NMM with fixed mask crops and varying canvas/fragmentation.

Run with:
    uv run python examples/compact_mask/benchmark_nmm.py

``--canvas``, ``--crop-size``, ``--pattern``, ``--duplicates`` and ``--repeats`` select
the scenario. For example, ``uv run python examples/compact_mask/benchmark_nmm.py
--canvas 512 --crop-size 200 --pattern checkerboard``. Add ``--dense`` to run the same
inputs as dense ``(N, H, W)`` masks for comparison.

No GPU or real model is required — everything is synthesized with NumPy. Input
construction is excluded from measurements. Python and NumPy allocations are measured
by tracemalloc; this is peak traced allocation during NMM, not process RSS or GPU
memory. Each table row reports the bytes the masks occupy, median uninstrumented wall
time and maximum traced peak from separate calls over the requested repeats, so tracing
overhead is excluded from the timing.

The 200-pixel checkerboard case is intentionally fragmented and exposes RLE-union
regressions that the default 64-pixel canvas sweep can hide. The matching solid case
measures a large, clean mask with the same crop and canvas dimensions.
"""

import argparse
import gc
import shutil
import statistics
import time
import tracemalloc

import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table

import supervision as sv
from supervision.detection.shapes.compact_mask import CompactMask

# Width of the results table; the table and console share it so they line up.
REPORT_WIDTH = 110
console = Console(
    width=min(REPORT_WIDTH, shutil.get_terminal_size((REPORT_WIDTH, 24)).columns),
    force_terminal=True,
)

GROUP_COUNT = 4


def make_detections(
    canvas: int,
    crop_size: int,
    pattern: str,
    duplicates: int,
    groups: int = GROUP_COUNT,
) -> sv.Detections:
    """Place disjoint groups of overlapping crops onto a logical square canvas."""
    rng = np.random.default_rng(20260919)
    crop = np.ones((crop_size, crop_size), dtype=bool)
    if pattern in ("checkerboard", "mixed"):
        crop = np.indices(crop.shape).sum(axis=0) % 2 == 0
    elif pattern == "random":
        crop = rng.random(crop.shape) > 0.5
    local = CompactMask.from_dense(
        crop[None],
        np.array([[0, 0, crop_size - 1, crop_size - 1]]),
        (crop_size, crop_size),
    )
    local_masks = [local] * duplicates
    if pattern == "mixed":
        solid = CompactMask.from_dense(
            np.ones((1, crop_size, crop_size), dtype=bool),
            np.array([[0, 0, crop_size - 1, crop_size - 1]]),
            (crop_size, crop_size),
        )
        local_masks = [solid] * duplicates
        if duplicates > 1:
            local_masks[1] = local
    masks = []
    crop_stride = crop_size + 8
    for group in range(groups):
        row, column = divmod(group, 2)
        masks.extend(
            mask.with_offset(column * crop_stride, row * crop_stride, (canvas, canvas))
            for mask in local_masks
        )
    compact = CompactMask.merge(masks)
    return sv.Detections(
        xyxy=compact.bbox_xyxy.astype(float),
        confidence=np.linspace(0.99, 0.5, len(compact)),
        class_id=np.zeros(len(compact), dtype=int),
        mask=compact,
    )


def measure(
    detections: sv.Detections,
    repeats: int,
    expected_output_area: int,
    expected_output_count: int = GROUP_COUNT,
) -> dict[str, int | float]:
    """Time public NMM and track temporary allocation without measuring ingestion."""
    durations = []
    peaks = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        result = detections.with_nmm(threshold=0.5)
        durations.append(time.perf_counter() - start)
    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        result = detections.with_nmm(threshold=0.5)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    # Fail unless NMM returned the expected number of groups, with masks of the same
    # type as the input.
    if (
        # The output masks are of the input's mask type.
        not isinstance(result.mask, type(detections.mask))
        # One output detection per duplicate group.
        or len(result) != expected_output_count
    ):
        raise RuntimeError(
            f"NMM must return {expected_output_count} mask groups of the input type"
        )
    if isinstance(result.mask, CompactMask):
        output_area = int(result.mask.area.sum())
    else:
        output_area = int(np.asarray(result.mask).sum())
    if output_area != expected_output_area:
        raise RuntimeError(
            "NMM output area does not equal the area of one crop per duplicate group"
        )
    return {
        "seconds_median": statistics.median(durations),
        "peak_traced_mib": max(peaks) / 1024**2,
        "output_count": len(result),
        "output_area": output_area,
    }


def stored_mib(mask: CompactMask | np.ndarray) -> float:
    """Return the logical bytes of a mask collection in MiB, excluding Python objects.

    Compact RLE buffers are counted once per mask, even when masks share one.
    """
    if isinstance(mask, CompactMask):
        nbytes = (
            sum(rle.nbytes for rle in mask._rles)
            + mask._crop_shapes.nbytes
            + mask._offsets.nbytes
        )
    else:
        nbytes = mask.nbytes
    return nbytes / 1024**2


def build_table(rows: list[dict[str, int | float | str]], dense: bool = False) -> Table:
    """Format benchmark rows as a rich table matching the sibling scripts' style."""
    table = Table(
        title="Dense NMM benchmark" if dense else "Compact NMM union benchmark",
        box=box.ROUNDED,
        header_style="bold",
        width=console.width,
    )
    table.add_column("Canvas", justify="right")
    table.add_column("Crop", justify="right")
    table.add_column("Pattern")
    table.add_column("Dup.", justify="right")
    table.add_column("Instances", justify="right")
    table.add_column("Input\nRLE runs", justify="right")
    table.add_column("Stored\n(MiB)", justify="right")
    table.add_column("Output\ncount", justify="right", style="green")
    table.add_column("Output\narea", justify="right", style="green")
    table.add_column("Time\n(median, ms)", justify="right", style="yellow")
    table.add_column("Peak traced\n(MiB)", justify="right", style="cyan")
    for row in rows:
        table.add_row(
            str(row["canvas"]),
            str(row["crop_size"]),
            str(row["pattern"]),
            str(row["duplicates"]),
            str(row["instances"]),
            str(row["input_rle_counts"]),
            f"{row['stored_mib']:.3f}",
            str(row["output_count"]),
            str(row["output_area"]),
            f"{row['seconds_median'] * 1e3:.3f}",
            f"{row['peak_traced_mib']:.3f}",
        )
    return table


def main() -> None:
    """Print a reproducible rich table row for each canvas and mask complexity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canvas", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="use one group covering the entire canvas; overrides crop-size",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--duplicates",
        type=int,
        default=3,
        help=(
            "detections per NMM group; mixed uses one checkerboard among solids "
            "or a solid control when duplicates=1 (default: 3)"
        ),
    )
    parser.add_argument(
        "--pattern",
        nargs="+",
        choices=["solid", "checkerboard", "random", "mixed"],
        default=["solid", "checkerboard", "random"],
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        help="run the same inputs as dense (N, H, W) masks to give the baseline",
    )
    args = parser.parse_args()
    if args.crop_size < 1 or args.repeats < 1 or args.duplicates < 1:
        parser.error("crop-size, repeats, and duplicates must be positive")
    if min(args.canvas) < 1:
        parser.error("canvas must be positive")
    if not args.full_frame and min(args.canvas) < 2 * args.crop_size + 8:
        parser.error("each canvas must fit four disjoint crops in a 2x2 grid")
    rows = []
    for canvas in args.canvas:
        crop_size = canvas if args.full_frame else args.crop_size
        groups = 1 if args.full_frame else GROUP_COUNT
        for pattern in args.pattern:
            detections = make_detections(
                canvas, crop_size, pattern, args.duplicates, groups
            )
            if not isinstance(detections.mask, CompactMask):
                raise RuntimeError("Benchmark inputs must have compact masks")
            expected_output_area = int(detections.mask.area.sum() // args.duplicates)
            if pattern == "mixed":
                expected_output_area = groups * crop_size**2
            input_rle_counts = sum(len(rle) for rle in detections.mask._rles)
            if args.dense:
                detections.mask = detections.mask.to_dense()
            stored = stored_mib(detections.mask)
            rows.append(
                {
                    "canvas": canvas,
                    "crop_size": crop_size,
                    "pattern": pattern,
                    "duplicates": args.duplicates,
                    "instances": len(detections),
                    "input_rle_counts": input_rle_counts,
                    "stored_mib": stored,
                    "expected_output_area": expected_output_area,
                    **measure(detections, args.repeats, expected_output_area, groups),
                }
            )
    console.print(build_table(rows, args.dense))


if __name__ == "__main__":
    main()
