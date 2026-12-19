from databoard_core.clients import ImageClient


# A tilted band is straightened: the short (left/right) ends become perpendicular
# to the long direction, so the corners are right angles.
def test_rectify_straightens_the_ends():
    band = [[0, 0], [10, 0], [10.5, 1], [0.5, 1]]

    rectified = ImageClient._rectifyPolygon(band, 1.0)

    assert abs(rectified[0][0] - rectified[3][0]) < 1e-9  # left end is vertical
    assert abs(rectified[1][0] - rectified[2][0]) < 1e-9  # right end is vertical
    assert abs(rectified[0][1] - rectified[1][1]) < 1e-9  # top stays horizontal
    assert abs(rectified[3][1] - rectified[2][1]) < 1e-9  # bottom stays horizontal


# The weight blends between the original and the fully rectified polygon.
def test_rectify_weight_blends():
    band = [[0, 0], [10, 0], [10.5, 1], [0.5, 1]]

    unchanged = ImageClient._rectifyPolygon(band, 0.0)
    half = ImageClient._rectifyPolygon(band, 0.5)
    full = ImageClient._rectifyPolygon(band, 1.0)

    assert unchanged == band
    orig_dx = abs(band[2][0] - band[1][0])
    half_dx = abs(half[2][0] - half[1][0])
    full_dx = abs(full[2][0] - full[1][0])
    assert 0 < half_dx < orig_dx
    assert full_dx < half_dx


# Non-band shapes (a square, or anything that is not a quadrilateral) are left
# unchanged.
def test_rectify_ignores_non_band():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    triangle = [[0, 0], [10, 0], [5, 10]]

    assert ImageClient._rectifyPolygon(square, 1.0) == square
    assert ImageClient._rectifyPolygon(triangle, 1.0) == triangle


# The pipeline runs the rectify step over the detections of the previous step.
def test_rectify_lines_step_updates_polygons():
    client = ImageClient()
    client.settings['rectify'] = 1.0
    context = {
        'detections': [
            {'bbox': [0, 0, 10, 1], 'polygon': [[0, 0], [10, 0], [10.5, 1], [0.5, 1]]},
        ],
    }

    client._rectifyLines(context)

    rectified = context['detections'][0]['polygon']
    assert abs(rectified[0][0] - rectified[3][0]) < 1e-9
    assert abs(rectified[1][0] - rectified[2][0]) < 1e-9


# The pipeline lists the steps in order: detect first, then rectify.
def test_pipeline_steps():
    client = ImageClient()
    assert client._pipeline() == [client._detect, client._rectifyLines]
