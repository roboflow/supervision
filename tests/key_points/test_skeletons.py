import importlib.util

import pytest

from supervision.key_points.skeletons import (
    SKELETONS_BY_EDGE_COUNT,
    SKELETONS_BY_VERTEX_COUNT,
    Skeleton,
)

# Independently-verified-correct MediaPipe hand topology: 21 keypoints (wrist +
# 4 joints per finger), 21 edges (wrist-to-knuckle spokes replaced by a palm
# ring connecting the 4 knuckles, plus the wrist-to-index-knuckle and
# wrist-to-pinky-knuckle spokes). Kept independent of skeletons.py so this test
# fails loudly if Skeleton.HAND regresses, rather than comparing the value to
# itself.
HAND = (
    (1, 2),
    (1, 6),
    (1, 18),
    (6, 10),
    (10, 14),
    (14, 18),
    (2, 3),
    (3, 4),
    (4, 5),
    (6, 7),
    (7, 8),
    (8, 9),
    (10, 11),
    (11, 12),
    (12, 13),
    (14, 15),
    (15, 16),
    (16, 17),
    (18, 19),
    (19, 20),
    (20, 21),
)

# `skeleton` of the person category in the COCO 2017 key point annotations
# (`person_keypoints_val2017.json`), copied here so this test stays independent of
# skeletons.py.
COCO = (
    (16, 14),
    (14, 12),
    (17, 15),
    (15, 13),
    (12, 13),
    (6, 12),
    (7, 13),
    (6, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (9, 11),
    (2, 3),
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 7),
)


class TestSkeletons:
    def test_skeleton_enum_values(self) -> None:
        """Test skeleton enum has correct structure."""
        for skeleton in Skeleton:
            assert isinstance(skeleton.value, tuple)
            assert all(
                isinstance(edge, tuple) and len(edge) == 2 for edge in skeleton.value
            )

    def test_skeletons_by_vertex_count(self) -> None:
        """Test SKELETONS_BY_VERTEX_COUNT dictionary population."""
        # Test that the dictionary is populated
        assert len(SKELETONS_BY_VERTEX_COUNT) > 0

        # Test specific known skeletons
        coco_skeleton = Skeleton.COCO.value
        assert 17 in SKELETONS_BY_VERTEX_COUNT  # COCO has 17 keypoints
        assert SKELETONS_BY_VERTEX_COUNT[17] == coco_skeleton

    def test_skeletons_by_edge_count(self) -> None:
        """Test SKELETONS_BY_EDGE_COUNT dictionary mapping."""
        # Test that the dictionary is populated
        assert len(SKELETONS_BY_EDGE_COUNT) > 0

        # Reconstruct the expected mapping: for each skeleton, map the number of
        # edges in skeleton.value to skeleton.value itself (as done in skeletons.py).
        expected = {}
        for skeleton in Skeleton:
            edge_count = len(skeleton.value)
            expected[edge_count] = skeleton.value

        assert SKELETONS_BY_EDGE_COUNT == expected

    def test_unique_vertices_calculation(self) -> None:
        """Test unique vertices calculation from skeleton edges."""
        coco_skeleton = Skeleton.COCO.value
        unique_vertices = {vertex for edge in coco_skeleton for vertex in edge}
        assert len(unique_vertices) == 17  # COCO has 17 keypoints

    def test_skeletons_by_vertex_count_mapping_behaviour(self) -> None:
        """Test SKELETONS_BY_VERTEX_COUNT uses last-in-wins for duplicate counts."""
        expected_mapping = {}
        for skeleton in Skeleton:
            vertex_count = len({v for edge in skeleton.value for v in edge})
            # Mimic skeletons.py: later skeletons overwrite earlier ones
            expected_mapping[vertex_count] = skeleton.value

        # The keys (vertex counts) should match
        assert set(SKELETONS_BY_VERTEX_COUNT.keys()) == set(expected_mapping.keys())

        # For each vertex count, the stored skeleton should be the last one encountered
        for vertex_count, skeleton_value in expected_mapping.items():
            assert SKELETONS_BY_VERTEX_COUNT[vertex_count] == skeleton_value

    def test_hand_skeleton_definition(self) -> None:
        """Test MediaPipe hand skeleton definition matches the verified topology."""
        hand_skeleton = Skeleton.HAND.value

        assert len(hand_skeleton) == 21
        assert len({vertex for edge in hand_skeleton for vertex in edge}) == 21
        assert SKELETONS_BY_VERTEX_COUNT[21] == hand_skeleton
        assert SKELETONS_BY_EDGE_COUNT[21] == hand_skeleton

    def test_hand_skeleton_edges(self) -> None:
        """Test MediaPipe hand skeleton follows expected palm and finger connections.

        The palm is the closing knuckle arch defined by MediaPipe's
        `HAND_PALM_CONNECTIONS`, not a spoke-fan from the wrist: the wrist links only to
        the thumb, index and pinky bases, and the knuckles chain across. Asserted
        against the independently-transcribed `HAND` tuple above, not imported from
        `skeletons.py`, so this fails loudly on a regression there.
        """
        assert Skeleton.HAND.value == HAND

    def test_coco_skeleton_edges(self) -> None:
        """Test COCO skeleton has the edges of the COCO person category."""
        expected = sorted(sorted(edge) for edge in COCO)

        actual = sorted(sorted(edge) for edge in Skeleton.COCO.value)

        assert actual == expected

    @pytest.mark.integration
    @pytest.mark.skipif(
        importlib.util.find_spec("mediapipe") is None,
        reason="MediaPipe reference is installed in the dedicated parity job",
    )
    def test_ghum_skeleton_matches_mediapipe_pose_connections(self) -> None:
        """Compare the GHUM edges with MediaPipe pose connections."""
        from mediapipe.tasks.python.vision.pose_landmarker import (
            PoseLandmarksConnections,
        )

        expected = sorted(
            (edge.start + 1, edge.end + 1)
            for edge in PoseLandmarksConnections.POSE_LANDMARKS
        )

        actual = sorted(Skeleton.GHUM.value)

        assert actual == expected
