import numpy as np
import pytest

pytest.importorskip('cv2')

from databoard_core.clients import ImageClient


def _proto_with_square(mh, mw, y1, x1, y2, x2):
    """A prototype whose first component is a square (background -1, square +1)."""
    proto = np.full((32, mh, mw), -1.0, dtype=np.float32)
    proto[0, y1:y2, x1:x2] = 1.0
    return proto


def _polygon(proto, box=(20.0, 20.0, 60.0, 60.0), coeff=10.0, maskconf=0.5, simplify=0.005):
    imgsz = 80
    coeffs = np.array([[coeff] + [0.0] * 31], dtype=np.float32)
    shape = (imgsz, imgsz)  # h, w, no letterboxing
    boxes = np.array([box])
    # _polygons expects the raw model output with a batch dimension.
    return ImageClient._polygons(proto[None], coeffs, 1.0, (0.0, 0.0), shape, imgsz, boxes, maskconf, simplify)[0]


# The polygon is simplified to a few points instead of a pixel-by-pixel trace.
def test_polygon_is_simplified():
    proto = _proto_with_square(20, 20, 5, 5, 15, 15)

    polygon = _polygon(proto)

    assert len(polygon) <= 8


# The polygon stays within the detection box, so mask noise outside the box
# cannot enlarge it beyond the object.
def test_polygon_stays_within_the_box():
    proto = _proto_with_square(20, 20, 5, 5, 15, 15)
    # Noise far from the object (top-left corner of the prototype).
    proto[0, 0:2, 0:2] = 1.0

    polygon = _polygon(proto)

    x1, y1, x2, y2 = (20.0, 20.0, 60.0, 60.0)
    for x, y in polygon:
        assert x1 - 3 <= x <= x2 + 3, (x, y)
        assert y1 - 3 <= y <= y2 + 3, (x, y)


# A higher simplify factor gives a coarser outline with fewer points.
def test_simplify_controls_the_number_of_points():
    proto = _proto_with_square(20, 20, 5, 5, 15, 15)

    coarse = _polygon(proto, simplify=0.1)
    fine = _polygon(proto, simplify=0.0)

    assert len(coarse) <= 6
    assert len(fine) > len(coarse)


# A higher maskconf threshold cuts off lower-confidence pixels, so the square
# disappears once the threshold exceeds its confidence.
def test_maskconf_controls_the_mask_extent():
    proto = _proto_with_square(20, 20, 5, 5, 15, 15)
    # A weak signal: sigmoid(1) = 0.73 inside, sigmoid(-1) = 0.27 outside.
    coeff = 1.0

    polygon = _polygon(proto, coeff=coeff, maskconf=0.5)
    assert polygon is not None

    polygon = _polygon(proto, coeff=coeff, maskconf=0.8)
    assert polygon is None
