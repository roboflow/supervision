"""Run an example in a disposable process with local inputs and external fakes."""

from __future__ import annotations

import ast
import importlib
import json
import linecache
import os
import re
import sys
import traceback
from collections.abc import Callable
from contextlib import nullcontext, suppress
from hashlib import md5
from pathlib import Path
from types import CodeType, ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import requests
from PIL import Image

import supervision as sv
from supervision import _cv2 as cv2
from supervision.assets import VideoAssets
from supervision.assets.list import MEDIA_ASSETS
from supervision.config import CLASS_NAME_DATA_FIELD, KEYPOINT_COVARIANCE_DATA_FIELD
from tests._doc_example_dataset_pages import (
    DATASET_LOAD_PATHS,
    DATASET_PATHS,
    DATASET_SAVE_PATHS,
    prepare_dataset_page,
    prepare_dataset_placeholders,
)
from tests._doc_example_map_pages import MAP_PATHS, write_map_inputs
from tests._doc_example_models import metric_model_globals, model_modules, vlm_globals
from tests.helpers import _FakeRasterDataset, _write_video, create_yolo_dataset

_IMAGE_PATHS = (
    "example.png",
    "images/example.jpg",
    "roboflow.png",
    "lenny.png",
    "dog.jpeg",
)
_PATHS = {
    **DATASET_PATHS,
    **MAP_PATHS,
    "<SOURCE_IMAGE_PATH>": "example.png",
    "<SOURCE_VIDEO_PATH>": "video.mp4",
    "<SOURCE_VIDEO_FILE>": "video.mp4",
    "<SOURCE_FILE_PATH>": "video.mp4",
    "<TARGET_VIDEO_PATH>": "output.mp4",
    "<TARGET_FILE_PATH>": "output.mp4",
    "<RESULT_JSON_FILE_PATH>": "output.json",
    "<RESULT_CSV_FILE_PATH>": "output.csv",
    "<ICON_PATH>": "roboflow.png",
    "<DOG_PNG_PATH>": "roboflow.png",
    "<CAT_PNG_PATH>": "lenny.png",
    "<TTF_FONT_PATH>": "example.ttf",
    "TTF_FONT_PATH": "example.ttf",
    "<IMAGES_DIRECTORY_PATH>": "sample/images",
    "<ANNOTATIONS_DIRECTORY_PATH>": "sample/labels",
    "<DATA_YAML_PATH>": "sample/data.yaml",
    "/tmp/images": "local_tmp/images",  # noqa: S108
    "/tmp/annotations.json": "local_tmp/annotations.json",  # noqa: S108
    "/content/dataset/train/images": "dataset-input/images",
    "/content/dataset/train/labels": "dataset-input/labels",
    "/content/dataset/data.yaml": "dataset-input/data.yaml",
}
_PATH_ARGUMENTS = {
    "video_path": "video.mp4",
    "source_path": "video.mp4",
    "target_path": "output.mp4",
}
_ELIDED_CALL_FIXTURES = {
    "sv.DetectionDataset": "_example_dataset",
    "sv.DetectionDataset.from_yolo": "_example_dataset",
    "sv.DepthMap": "_example_depth_map",
}
_BLOCKED_NETWORK = {
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.sendto",
    "socket.sendmsg",
}


def _block_network(event: str, args: tuple[object, ...]) -> None:
    """Reject network access before an example reaches the operating system."""
    if event in _BLOCKED_NETWORK:
        raise RuntimeError(f"Network access in documentation example: {event}")


def _module(name: str, **attributes: object) -> ModuleType:
    """Create an external module with only its supported fixture attributes."""
    module = ModuleType(name)
    vars(module).update(attributes)
    return module


def _write_image(path: str, image: Image.Image) -> None:
    """Save an image fixture at the path used by a documentation example."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


def _dataset_files(code: str, image: Image.Image, dataset: sv.DetectionDataset) -> None:
    """Generate the local dataset formats referenced by the example."""
    if "Roboflow" in code or '"train/images"' in code:
        create_yolo_dataset(
            "train",
            num_images=1,
            image_size=(24, 32, 3),
            classes=["dog", "person"],
            objects_per_image_range=(1, 1),
        )
        Path("data.yaml").write_bytes(Path("train/data.yaml").read_bytes())
        _write_image("train/dog/example.jpg", image)
        if 'download("voc")' in code:
            dataset.as_pascal_voc("train/images", "train/labels")
        if 'download("createml")' in code:
            dataset.as_createml("train", "train/_annotations.createml.json")
        if 'download("coco")' in code:
            dataset.as_coco("train", "train/_annotations.coco.json")
    if "load_yolo_annotations(" in code:
        create_yolo_dataset(
            "dataset",
            num_images=1,
            image_size=(24, 32, 3),
            objects_per_image_range=(1, 1),
        )
    if "<IMAGES_DIRECTORY_PATH>" in code:
        if "KeyPointsDataset.from_yolo" in code:
            _write_image("sample/images/example.png", image)
            label = Path("sample/labels/example.txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("0 0.5 0.5 0.5 0.5 0.5 0.5 2\n", encoding="utf-8")
            Path("sample/data.yaml").write_text(
                "names: [person]\nkpt_shape: [1, 3]\n", encoding="utf-8"
            )
        elif "from_labelme(" in code or "load_labelme_annotations(" in code:
            dataset.as_labelme("sample/images", "sample/labels")
        elif "DetectionDataset.from_yolo" in code:
            create_yolo_dataset(
                "sample",
                num_images=1,
                image_size=(24, 32, 3),
                classes=["dog"],
                objects_per_image_range=(1, 1),
            )


class _RoboflowDataset:
    """Supply the local root for Roboflow's workspace/project/version workflow."""

    def __init__(self, api_key: str | None = None) -> None:
        """Accept optional credentials for local fixture access."""
        self.api_key = api_key

    def workspace(self, workspace_id: str) -> _RoboflowDataset:
        """Select the workspace containing the fixture data."""
        return self

    def project(self, project_id: str) -> _RoboflowDataset:
        """Select the project containing the fixture data."""
        return self

    def version(self, version: int | str) -> _RoboflowDataset:
        """Select the version containing the fixture data."""
        return self

    def download(self, export_format: str) -> SimpleNamespace:
        """Return the directory populated by the local dataset setup."""
        return SimpleNamespace(location=".")


class _TkWidget:
    """Track the handful of GUI operations needed by ImageWindow off-screen."""

    def __init__(self, master: object = None, **options: object) -> None:
        """Create an open widget with an empty callback queue."""
        self.open = True
        self.callbacks: list[Callable[[], None]] = []

    def configure(self, **options: object) -> None:
        """Retain the options that the widget would display."""
        self.options = options

    def title(self, title: str) -> None:
        """Set the preview title."""
        self.configure(title=title)

    def geometry(self, geometry: str) -> None:
        """Set the preview dimensions."""
        self.configure(geometry=geometry)

    def pack(self, **options: object) -> None:
        """Accept label layout options."""
        self.configure(**options)

    def pack_propagate(self, enabled: bool) -> None:
        """Accept the widget's resize policy."""
        self.configure(propagate=enabled)

    def bind(self, event: str, callback: Callable[..., None]) -> None:
        """Record a callback without opening a GUI event loop."""
        self.configure(**{event: callback})

    protocol = bind

    def winfo_exists(self) -> bool:
        """Report whether the widget has been destroyed."""
        return self.open

    def winfo_screenwidth(self) -> int:
        """Return a screen width large enough for the fixture."""
        return 800

    def winfo_screenheight(self) -> int:
        """Return a screen height large enough for the fixture."""
        return 600

    def update(self) -> None:
        """Run scheduled callbacks without entering an external event loop."""
        while self.callbacks:
            self.callbacks.pop(0)()

    update_idletasks = update

    def after(self, delay: int, callback: Callable[[], None]) -> Callable[[], None]:
        """Schedule the example's timeout and return its handle."""
        self.callbacks.append(callback)
        return callback

    def after_cancel(self, callback: Callable[[], None]) -> None:
        """Remove a timeout that has not fired."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)

    def wait_variable(self, variable: _TkVariable) -> None:
        """Deliver the scheduled timeout instead of waiting for keyboard input."""
        self.update()

    def destroy(self) -> None:
        """Close the simulated widget."""
        self.open = False


class _TkVariable:
    """Provide the integer synchronization variable used by ImageWindow."""

    def __init__(self, master: _TkWidget, value: int) -> None:
        """Set the initial value."""
        self.value = value

    def get(self) -> int:
        """Read the current value."""
        return self.value

    def set(self, value: int) -> None:
        """Store the updated value."""
        self.value = value


def _local_http(method: str, url: str, **kwargs: Any) -> requests.Response:
    """Serve the example's image and Azure detection from local fixtures."""
    response = requests.Response()
    response.status_code = 200
    if (
        method.lower() == "get"
        and url == "https://media.roboflow.com/quickstart/dog.jpeg"
    ):
        response._content = Path("example.png").read_bytes()
    elif method.lower() == "post" and "cognitiveservices.azure.com" in url:
        response._content = json.dumps(
            {
                "objectsResult": {
                    "values": [
                        {
                            "boundingBox": {"x": 4, "y": 4, "w": 12, "h": 10},
                            "tags": [{"name": "dog", "confidence": 0.9}],
                        }
                    ]
                }
            }
        ).encode()
    else:
        raise RuntimeError(f"No HTTP example fixture for {method} {url}")
    return response


def _install_fakes(code: str, image: np.ndarray) -> None:
    """Replace only external packages and I/O in this disposable process."""
    sys.modules.update(model_modules())
    sys.modules["roboflow"] = _module(
        "roboflow", Roboflow=_RoboflowDataset, login=nullcontext
    )
    requests.sessions.Session.request = lambda self, method, url, **kwargs: _local_http(  # type: ignore[method-assign]
        method, url, **kwargs
    )
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = cv2
    if "rasterio" in code:
        sys.modules["rasterio"] = _module(
            "rasterio", open=lambda path: nullcontext(_FakeRasterDataset(image))
        )
    if "ImageWindow" in code:
        sys.modules["tkinter"] = _module(
            "tkinter", Tk=_TkWidget, Label=_TkWidget, IntVar=_TkVariable
        )
        image_tk = importlib.import_module("PIL.ImageTk")
        vars(image_tk)["PhotoImage"] = lambda image: image


class _ExampleInputs(ast.NodeTransformer):
    """Substitute documented placeholders without changing calls under test."""

    def __init__(self, page: str, reference: bool) -> None:
        """Select tutorial-specific input substitutions."""
        self.page = page
        self.reference = reference

    def visit_Constant(self, node: ast.Constant) -> ast.Constant | ast.Name:
        """Map example-only placeholder paths to portable local paths."""
        if isinstance(node.value, str) and node.value in _PATHS:
            return ast.copy_location(ast.Constant(_PATHS[node.value]), node)
        if (
            node.value == "YOUR_RLE_COUNTS_STRING_HERE"
            and self.page == "use_compact_masks"
        ):
            return ast.copy_location(ast.Name("_example_rle_counts", ast.Load()), node)
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.keyword:
        """Supply filenames for named video paths shown as ellipses."""
        if (
            node.arg in _PATH_ARGUMENTS
            and isinstance(node.value, ast.Constant)
            and node.value.value == "..."
        ):
            node.value.value = _PATH_ARGUMENTS[node.arg]
        self.generic_visit(node)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        """Supply named image and label data omitted by the example."""
        if (
            isinstance(node.value, ast.Constant)
            and node.value.value is Ellipsis
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            replacements = {
                "image": "_example_image",
                "label_map": "_example_label_map",
                "annotated": "frame",
            }
            if self.reference:
                replacements.update(
                    normal_map="_example_normals", gradient_map="_example_gradient"
                )
            if name in replacements:
                node.value = ast.copy_location(
                    ast.Name(replacements[name], ast.Load()), node.value
                )
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Seed elided inputs and route a webcam example to a local clip."""
        if (
            self.reference
            and isinstance(node.func, ast.Name)
            and node.func.id == "YOLO"
        ):
            if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
                if node.args[0].value is Ellipsis:
                    node.args[0].value = "weights.pt"
        if self.reference and isinstance(node.func, ast.Attribute):
            node = self._reference_call(node, node.func.attr)
            if isinstance(node.func, ast.Name):
                return node
        if isinstance(node.func, ast.Attribute) and len(node.args) == 1:
            (arg,) = node.args
            if isinstance(arg, ast.Constant):
                if arg.value is Ellipsis and not node.keywords:
                    if node.func.attr == "Detections":
                        node.args[0] = ast.copy_location(
                            ast.Name("_example_boxes", ast.Load()), arg
                        )
                        if self.page == "filter_detections":
                            node.keywords.extend(
                                ast.keyword(
                                    arg=field,
                                    value=ast.Attribute(
                                        ast.Name("_example_detections", ast.Load()),
                                        field,
                                        ast.Load(),
                                    ),
                                )
                                for field in ("confidence", "class_id")
                            )
                    if (
                        node.func.attr == "PolygonZone"
                        and self.page == "filter_detections"
                    ):
                        node.args[0] = ast.copy_location(
                            ast.Name("_example_polygon", ast.Load()), arg
                        )
                    fixture = _ELIDED_CALL_FIXTURES.get(ast.unparse(node.func))
                    if fixture is not None:
                        return ast.copy_location(ast.Name(fixture, ast.Load()), node)
                elif node.func.attr == "VideoCapture" and arg.value == 0:
                    arg.value = "video.mp4"
        self.generic_visit(node)
        return node

    def _reference_call(self, node: ast.Call, method: str) -> ast.Call:
        """Provide concrete reference inputs while retaining calls under test."""
        if method.startswith(("from_", "as_")):
            paths = (
                DATASET_LOAD_PATHS if method.startswith("from_") else DATASET_SAVE_PATHS
            )
            for keyword in node.keywords:
                if (
                    keyword.arg in paths
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value in (Ellipsis, "...")
                ):
                    keyword.value.value = paths[keyword.arg]
        if len(node.args) != 1 or node.keywords:
            return node
        (argument,) = node.args
        if not isinstance(argument, ast.Constant) or argument.value is not Ellipsis:
            return node
        if method == "DetectionDataset":
            node.func = ast.copy_location(
                ast.Name("_next_example_dataset", ast.Load()), node.func
            )
            node.args.clear()
        elif method == "Detections":
            node.args[0] = ast.copy_location(
                ast.Name("_example_reference_boxes", ast.Load()), argument
            )
            node.keywords.extend(
                ast.keyword(
                    arg=field,
                    value=ast.Attribute(
                        ast.Name("_example_reference_detections", ast.Load()),
                        field,
                        ast.Load(),
                    ),
                )
                for field in ("confidence", "class_id", "mask", "data")
            )
        elif method == "KeyPoints":
            node.args[0] = ast.copy_location(
                ast.Name("_example_keypoints", ast.Load()), argument
            )
            node.keywords.append(
                ast.keyword(
                    arg="data", value=ast.Name("_example_keypoint_data", ast.Load())
                )
            )
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """Supply results for callbacks whose entire body is a placeholder."""
        replacement = {"callback": "detections"}.get(node.name)
        if self.page == "visualize_depth" and node.name == "estimate_depth":
            replacement = "_example_depth_map"
        if (
            replacement is not None
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and node.body[0].value.value is Ellipsis
        ):
            node.body[0] = ast.copy_location(
                ast.Return(ast.Name(replacement, ast.Load())), node.body[0]
            )
        self.generic_visit(node)
        return node


def _prepare(code: str, module: str | None) -> dict[str, Any]:
    """Build fresh media, dataset inputs, and a starting namespace."""
    image = Image.new("RGB", (32, 24), color=(90, 130, 180))
    pixels = np.array(image)[:, :, ::-1].copy()
    boxes = np.array([[4.0, 4.0, 16.0, 14.0]])
    detections = sv.Detections(
        xyxy=boxes, confidence=np.array([0.9]), class_id=np.array([0])
    )
    for path in _IMAGE_PATHS:
        _write_image(path, image)
    if re.search(
        r"\.mp4\b|<\w*(?:VIDEO|FILE)\w*>|VideoCapture\(0\)"
        r"|(?:video_path|source_path)\s*=\s*['\"]\.\.\.['\"]"
        r"|_raise_on_decode_error\(capture,",
        code,
    ):
        for path in ("video.mp4", "source.mp4", "vehicles.mp4"):
            values = [50, 90] * (31 if "start=60" in code else 1)
            _write_video(Path(path), values)
    if '"source_video.mp4"' in code:
        _write_video(Path("source_video.mp4"), [50, 90])
    if "disp_occ_0/000000_10.png" in code:
        depth_path = Path("disp_occ_0/000000_10.png")
        depth_path.parent.mkdir()
        Image.fromarray(np.full((24, 32), 256, dtype=np.uint16)).save(depth_path)
    if "Adirondack/disp0.pfm" in code:
        depth_path = Path("Adirondack/disp0.pfm")
        depth_path.parent.mkdir()
        depth_path.write_bytes(
            b"Pf\n32 24\n-1.0\n" + np.ones((24, 32), dtype="<f4").tobytes()
        )

    dataset = sv.DetectionDataset(
        ["dog"],
        [str(Path("example.png").resolve())],
        {str(Path("example.png").resolve()): detections},
    )
    _dataset_files(code, image, dataset)
    _install_fakes(code, pixels)
    namespace = dict(vars(importlib.import_module(module))) if module else {}
    namespace.update(
        image=pixels,
        frame=pixels.copy(),
        scene=pixels.copy(),
        detections=detections,
        _example_image=pixels,
        _example_boxes=boxes,
        _example_detections=detections,
        _example_dataset=dataset,
        _example_depth_map=sv.DepthMap(
            np.ones(pixels.shape[:2], dtype=np.float32), "depth_m"
        ),
        _example_label_map=np.indices((24, 32))[1] // 16,
    )
    if module is not None:
        namespace.update(
            SOURCE_IMAGE_PATH="example.png",
            SOURCE_VIDEO_PATH="video.mp4",
            WORKSPACE_ID="workspace",
            PROJECT_ID="project",
            PROJECT_VERSION=1,
            train_ds=dataset,
            valid_ds=dataset,
            test_ds=dataset,
            ds=dataset,
            classes=dataset.classes,
            image_paths=dataset.image_paths,
            annotations=dataset.annotations,
            IMAGE=pixels,
            images="example.png",
            MODEL_TYPE="vit_h",
            CHECKPOINT_PATH="weights.pth",
            DEVICE="cpu",
        )
    if module == "supervision.detection.core" and "model.generate_content(" in code:
        namespace.update(vlm_globals(), image_bytes=Path("example.png").read_bytes())
    if (
        module == "supervision.video.frames"
        and "_raise_on_decode_error(capture," in code
    ):
        capture = cv2.VideoCapture("video.mp4")
        assert capture.isOpened()
        while capture.grab():
            pass
        namespace.update(capture=capture, source_path="video.mp4")
    return namespace


def _compile_example(code: str, identity: str, page: str, reference: bool) -> CodeType:
    """Compile a fence and register its source for tracebacks."""
    tree = _ExampleInputs(page, reference).visit(ast.parse(code, filename=identity))
    assert isinstance(tree, ast.Module)
    lines = code.splitlines(keepends=True)
    linecache.cache[identity] = (len(code), None, lines, identity)
    return compile(ast.fix_missing_locations(tree), identity, "exec", dont_inherit=True)


def _fusion_prediction(view: np.ndarray) -> sv.Detections:
    """Return a detection in original-image coordinates for a tutorial view."""
    return sv.Detections(
        xyxy=np.array([[4.0, 4.0, 16.0, 14.0]]),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )


def _write_video_assets(code: str) -> None:
    """Populate the asset cache with local clips and matching checksums."""
    for asset in VideoAssets:
        if asset.filename in code or f"VideoAssets.{asset.name}" in code:
            path = Path(asset.filename)
            _write_video(path, [50, 90])
            url, _ = MEDIA_ASSETS[asset.filename]
            digest = md5(path.read_bytes(), usedforsecurity=False).hexdigest()
            MEDIA_ASSETS[asset.filename] = (url, digest)


def _prepare_reference(code: str, namespace: dict[str, Any]) -> None:
    """Supply the local media and explicitly omitted inputs used in reference pages."""
    image = Image.open("example.png")
    for path in ("image.jpg", "image.png", "path/to/image.jpg"):
        if f'"{path}"' in code:
            _write_image(path, image)
    if "TTF_FONT_PATH" in code:
        from matplotlib import get_data_path

        font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
        Path("example.ttf").write_bytes(font.read_bytes())
    if "download_assets(" in code:
        _write_video_assets(code)
    prepare_dataset_placeholders(code, namespace)

    height, width = namespace["image"].shape[:2]
    boxes = np.array([[4.0, 4.0, 16.0, 14.0], [16.0, 6.0, 26.0, 18.0]])
    masks = np.zeros((len(boxes), height, width), dtype=bool)
    masks[0, 4:14, 4:16] = True
    masks[1, 6:18, 16:26] = True
    detections = sv.Detections(
        xyxy=boxes,
        confidence=np.array([0.9, 0.8]),
        class_id=np.array([0, 1]),
        mask=masks,
        data={CLASS_NAME_DATA_FIELD: np.array(["dog", "cat"])},
    )
    joints = np.arange(17)
    points = np.stack((4 + joints, 6 + joints % 4), axis=-1)[None].astype(float)
    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 2] = 1
    namespace.update(
        _example_reference_boxes=boxes,
        _example_reference_detections=detections,
        detections_a=detections,
        detections_b=detections,
        _example_keypoints=points,
        _example_keypoint_data={
            KEYPOINT_COVARIANCE_DATA_FIELD: np.broadcast_to(
                np.diag([4, 2]).astype(np.float32), (*points.shape[:2], 2, 2)
            ).copy()
        },
        _example_normals=normals,
        _example_gradient=np.broadcast_to(
            np.linspace(0, 1, width, dtype=np.float32), (height, width)
        ),
        SOURCE_IMAGE_PATH="example.png",
        WORKSPACE_ID="workspace",
        PROJECT_ID="project",
        PROJECT_VERSION=1,
        IMAGE=namespace["image"],
        MODEL_TYPE="vit_h",
        CHECKPOINT_PATH="weights.pth",
        DEVICE="cpu",
    )
    if "TEST_DATALOADER" in code:
        namespace.update(metric_model_globals(namespace["image"]))
    if "zip(PREDICTIONS, TARGETS)" in code:
        pose = sv.KeyPoints(
            xy=points, class_id=np.array([0]), detection_confidence=np.array([0.9])
        )
        namespace.update(PREDICTIONS=[pose], TARGETS=[pose])


def _prepare_how_to(page: str, code: str, namespace: dict[str, Any]) -> None:
    """Supply inputs that the tutorial explicitly leaves to its reader."""
    pixels = namespace["image"]
    prepare_dataset_page(page, code, namespace)
    if page in {"semantic_segmentation", "visualize_depth"}:
        write_map_inputs(code, pixels.shape[:2])
    if page == "filter_detections":
        namespace["_example_polygon"] = np.array([[0, 8], [31, 8], [31, 23], [0, 23]])
    elif page == "fuse_detections":
        namespace.update(
            views=[pixels, pixels[:, ::-1]], predict_view=_fusion_prediction
        )
    elif page == "use_compact_masks":
        namespace["_example_rle_counts"] = sv.CompactMask.from_coco_rle(
            [{"size": [720, 1280], "counts": [0, 720 * 1280]}],
            image_shape=(720, 1280),
        ).to_coco_rle()[0]["counts"]
        namespace["result"] = {
            "image": {"height": 24, "width": 32},
            "predictions": [
                {
                    "x": 9,
                    "y": 11,
                    "width": 10,
                    "height": 12,
                    "class": "person",
                    "class_id": 0,
                    "confidence": 0.9,
                    "rle": {"size": [24, 32], "counts": [0, 24 * 32]},
                }
            ],
        }
        detections = namespace["detections"]
        detections.mask = np.ones((1, *pixels.shape[:2]), dtype=bool)
    elif page in {"count_in_zone", "track_objects"}:
        _write_video_assets(code)


def run_example(
    code: str,
    identity: str,
    module: str | None,
    directory: str,
    prerequisites: tuple[tuple[str, str], ...] = (),
) -> None:
    """Execute any prerequisite fences before testing the target in isolation."""
    os.chdir(directory)
    sys.addaudithook(_block_network)
    np.random.seed(0)
    all_code = "\n".join([*(earlier for earlier, _ in prerequisites), code])
    namespace = _prepare(all_code, module)
    page = ""
    reference = module is None and not identity.startswith("docs/how_to/")
    if identity.startswith("docs/how_to/"):
        page = Path(identity.split(":", 1)[0]).stem
        _prepare_how_to(page, all_code, namespace)
    elif reference:
        _prepare_reference(all_code, namespace)
    for earlier, earlier_id in prerequisites:
        # Each earlier fence is tested on its own, including its runtime limits.
        with suppress(Exception):
            exec(_compile_example(earlier, earlier_id, page, reference), namespace)  # noqa: S102
    compiled = _compile_example(code, identity, page, reference)
    try:
        exec(compiled, namespace)  # noqa: S102
    except Exception:
        traceback.print_exc()
        raise SystemExit(3) from None
