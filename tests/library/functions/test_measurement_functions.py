import numpy as np
import pytest

from cellprofiler_library.functions.measurement import measure_image_intensities, measure_object_neighbors
from cellprofiler_library.opts.measureobjectneighbors import DistanceMethod


def test_float32_mean_preserves_double_precision():
    pixels = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    measurements, _ = measure_image_intensities(pixels)
    mean = measurements[1]
    assert isinstance(mean, np.float64)
    assert mean == 0.20000000794728598


@pytest.mark.parametrize("axis", range(3))
def test_percent_touching_for_face_adjacent_cubes(axis):
    labels = np.zeros((7, 13, 17), dtype=np.int32)
    labels[0:3, 8:11, 14:17] = 1
    labels[3:6, 8:11, 14:17] = 2
    labels = np.swapaxes(labels, 0, axis).copy()

    result = measure_object_neighbors(
        labels, labels, labels, labels, neighbors_are_objects=True, dimensions=3,
        distance_value=1, distance_method=DistanceMethod.ADJACENT,
        kept_label_has_pixels=np.ones(2, dtype=bool), nkept_objects=2,
    )
    percent_touching = result[6]
    np.testing.assert_allclose(percent_touching, [100 * 9 / 26] * 2)
