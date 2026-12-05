import numpy as np
import pytest

from cellprofiler_library.functions.image_processing import get_global_threshold
from cellprofiler_library.functions.measurement import (
    calculate_threshold_for_threshold_group,
    measure_image_intensities,
)
from cellprofiler_library.opts.threshold import Assignment, Method


def test_float32_mean_preserves_double_precision():
    pixels = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    measurements, _ = measure_image_intensities(pixels)
    mean = measurements[1]
    assert isinstance(mean, np.float64)
    assert mean == 0.20000000794728598


@pytest.mark.parametrize(
    "method, assignment",
    [(Method.OTSU, Assignment.FOREGROUND),
     (Method.MULTI_OTSU, Assignment.FOREGROUND),
     (Method.MULTI_OTSU, Assignment.BACKGROUND)],
)
def test_weighted_otsu_quality_threshold_matches_segmentation(method, assignment):
    rng = np.random.default_rng(55)
    image = (rng.integers(0, 255, (16, 16)) / 255).astype(np.float32)
    mask = np.indices(image.shape)[1] % 2 == 0

    measured = calculate_threshold_for_threshold_group(
        image, mask, two_class_otsu=method == Method.OTSU,
        assign_middle_to_foreground=assignment == Assignment.FOREGROUND,
    )
    expected = get_global_threshold(
        image, mask, threshold_method=method, assign_middle_to_foreground=assignment,
    )
    assert measured == expected


def test_weighted_otsu_quality_threshold_ignores_invalid_pixels_without_clamping():
    valid = np.array([2.0, 3.0, 8.0, 10.0], dtype=np.float32)
    image = np.array([[2.0, 3.0, np.nan, np.inf], [8.0, 10.0, -1.0, 12.0]], dtype=np.float32)
    mask = np.array([[True, True, True, True], [True, True, True, False]])
    expected = get_global_threshold(valid, threshold_max=np.inf)
    assert expected > 1.0
    assert calculate_threshold_for_threshold_group(image, mask) == expected
    assert calculate_threshold_for_threshold_group(image, np.zeros_like(mask)) == 1.0
