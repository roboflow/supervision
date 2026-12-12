"""Tests for decoding and caching images loaded from URLs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import requests

from supervision import _cv2 as cv2
from supervision._cv2._image import _encode_png_16bit_color, _imdecode
from supervision.image.url import _decode_image_from_bytes, load_image_from_url

if TYPE_CHECKING:
    import numpy.typing as npt
    from typing_extensions import assert_type

    def _check_load_image_from_url_overloads() -> None:
        """Pin the return type of both overloads of
        :func:`~supervision.image.url.load_image_from_url`."""
        assert_type(load_image_from_url("url"), npt.NDArray[np.uint8])
        assert_type(load_image_from_url("url", cv2.IMREAD_UNCHANGED), npt.NDArray[Any])


def test_decode_unchanged_16bit_png_keeps_depth() -> None:
    """Unchanged decoding preserves 16-bit color samples and their layout."""
    # Unequal sides and distinct samples expose any flip, transpose or byte swap.
    pixels = np.arange(18, dtype=np.uint16).reshape(2, 3, 3) * 1021 + 129
    data = _encode_png_16bit_color(pixels[..., ::-1])  # PNG stores RGB.

    result = _decode_image_from_bytes(data, cv2.IMREAD_UNCHANGED)

    assert result.dtype == np.uint16
    assert result.shape == (2, 3, 3)
    np.testing.assert_array_equal(result, pixels)


class TestLoadImageFromUrl:
    @pytest.mark.parametrize("use_cache", [True, False])
    def test_grayscale_flag_returns_single_channel(
        self, tmp_path: Path, use_cache: bool
    ) -> None:
        """The fallback URL loader honors grayscale reads with or without a cache."""
        image = np.full((10, 20, 3), (0, 255, 0), dtype=np.uint8)
        response = Mock()
        response.content = cv2.imencode(".png", image)[1].tobytes()
        response.raise_for_status.return_value = None

        with (
            patch("supervision.io.file.requests.get", return_value=response),
            patch("supervision.image.url.cv2.imdecode", side_effect=_imdecode),
        ):
            result = load_image_from_url(
                "https://example.test/image.png",
                cv_imread_flags=0,
                cache_dir=tmp_path,
                use_cache=use_cache,
            )

        assert result.shape == image.shape[:2]
        assert result.dtype == np.uint8

    def test_returns_decoded_image(self, tmp_path: Path) -> None:
        """Valid image URL returns an OpenCV image."""
        # given
        image = np.full((10, 20, 3), 127, dtype=np.uint8)
        encoded = cv2.imencode(".jpg", image)[1]
        response = Mock()
        response.content = encoded.tobytes()
        response.raise_for_status.return_value = None

        # when
        with patch("supervision.io.file.requests.get", return_value=response) as get:
            result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )

        # then
        get.assert_called_once_with(
            "https://media.roboflow.com/quickstart/dog.jpeg",
            stream=False,
            allow_redirects=True,
            timeout=30.0,
        )
        assert result.shape == image.shape
        assert result.dtype == np.uint8
        response.close.assert_called_once()

    def test_uses_cached_image_on_repeated_calls(self, tmp_path: Path) -> None:
        """Repeated image URL loads use the local cache."""
        # given
        image = np.full((10, 20, 3), 127, dtype=np.uint8)
        encoded = cv2.imencode(".jpg", image)[1]
        response = Mock()
        response.content = encoded.tobytes()
        response.raise_for_status.return_value = None

        # when
        with patch("supervision.io.file.requests.get", return_value=response) as get:
            first_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )
            second_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )

        # then
        get.assert_called_once()
        assert first_result.shape == image.shape
        assert second_result.shape == image.shape

    def test_downloads_each_time_when_cache_is_disabled(self, tmp_path: Path) -> None:
        """Disabled cache skips cache reads and writes."""
        # given
        image = np.full((10, 20, 3), 127, dtype=np.uint8)
        encoded = cv2.imencode(".jpg", image)[1]
        first_response = Mock()
        first_response.content = encoded.tobytes()
        first_response.raise_for_status.return_value = None
        second_response = Mock()
        second_response.content = encoded.tobytes()
        second_response.raise_for_status.return_value = None

        # when
        with patch(
            "supervision.io.file.requests.get",
            side_effect=[first_response, second_response],
        ) as get:
            first_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
                use_cache=False,
            )
            second_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
                use_cache=False,
            )

        # then
        assert get.call_count == 2
        assert first_result.shape == image.shape
        assert second_result.shape == image.shape
        assert list(tmp_path.iterdir()) == []

    def test_force_reload_refreshes_cached_image(self, tmp_path: Path) -> None:
        """Force reload bypasses the cached image and refreshes it."""
        # given
        first_image = np.zeros((10, 20, 3), dtype=np.uint8)
        second_image = np.full((12, 22, 3), 127, dtype=np.uint8)
        first_response = Mock()
        first_response.content = cv2.imencode(".jpg", first_image)[1].tobytes()
        first_response.raise_for_status.return_value = None
        second_response = Mock()
        second_response.content = cv2.imencode(".jpg", second_image)[1].tobytes()
        second_response.raise_for_status.return_value = None

        # when
        with patch(
            "supervision.io.file.requests.get",
            side_effect=[first_response, second_response],
        ) as get:
            cached_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )
            refreshed_result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
                force_reload=True,
            )

        # then
        assert get.call_count == 2
        assert cached_result.shape == first_image.shape
        assert refreshed_result.shape == second_image.shape

    def test_redownloads_when_cached_image_is_invalid(self, tmp_path: Path) -> None:
        """Invalid cached image bytes are discarded and downloaded again."""
        # given
        image = np.full((10, 20, 3), 127, dtype=np.uint8)
        first_response = Mock()
        first_response.content = cv2.imencode(".jpg", image)[1].tobytes()
        first_response.raise_for_status.return_value = None
        second_response = Mock()
        second_response.content = cv2.imencode(".jpg", image)[1].tobytes()
        second_response.raise_for_status.return_value = None

        # when
        with patch(
            "supervision.io.file.requests.get",
            side_effect=[first_response, second_response],
        ) as get:
            load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )
            for cache_file in tmp_path.iterdir():
                cache_file.write_bytes(b"not an image")
            result = load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )

        # then
        assert get.call_count == 2
        assert result.shape == image.shape

    def test_raises_when_bytes_are_not_image(self, tmp_path: Path) -> None:
        """Invalid image bytes raise ValueError."""
        # given
        response = Mock()
        response.content = b"not an image"
        response.raise_for_status.return_value = None

        # when / then
        with (
            patch("supervision.io.file.requests.get", return_value=response),
            pytest.raises(ValueError, match="could not be decoded into image"),
        ):
            load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )
        response.close.assert_called_once()

    def test_raises_for_request_error(self, tmp_path: Path) -> None:
        """Request failures are propagated."""
        # given
        request_error = requests.RequestException("boom")

        # when / then
        with (
            patch("supervision.io.file.requests.get", side_effect=request_error),
            pytest.raises(requests.RequestException, match="boom"),
        ):
            load_image_from_url(
                "https://media.roboflow.com/quickstart/dog.jpeg",
                cache_dir=tmp_path,
            )

    @patch("supervision.io.file.requests.get")
    def test_rejects_non_http_url(self, get: MagicMock) -> None:
        """Non-HTTP URLs are rejected before making a request."""
        # given
        # when / then
        with pytest.raises(ValueError, match="HTTP"):
            load_image_from_url("file:///tmp/image.jpg")

        get.assert_not_called()
