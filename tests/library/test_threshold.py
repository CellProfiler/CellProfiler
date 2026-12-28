import numpy
import pytest

from cellprofiler_library.modules import threshold
from cellprofiler_library.opts.threshold import Method, Scope


@pytest.mark.parametrize("scope", [Scope.GLOBAL, Scope.ADAPTIVE])
@pytest.mark.parametrize("smoothing", [0, 1])
@pytest.mark.parametrize("masked", [False, True])
def test_automatic_threshold_blank_image(scope, smoothing, masked):
    image = numpy.zeros((16, 16), dtype=numpy.float32)
    mask = None
    if masked:
        mask = numpy.zeros(image.shape, dtype=bool)
        mask[4:12, 4:12] = True
        image[~mask] = 1
    final, original, guide, binary, sigma = threshold(
        image,
        mask=mask,
        threshold_scope=scope,
        threshold_method=Method.OTSU,
        window_size=5,
        smoothing=smoothing,
    )
    numpy.testing.assert_array_equal(binary, numpy.zeros_like(image, dtype=bool))
    numpy.testing.assert_array_equal(final, 0)
    numpy.testing.assert_array_equal(original, 0)
    assert guide == (0 if scope == Scope.ADAPTIVE else None)
    assert sigma == pytest.approx(smoothing / 0.6744 / 2)


@pytest.mark.parametrize("scope", [Scope.GLOBAL, Scope.ADAPTIVE])
def test_automatic_threshold_nonzero_uniform_image(scope):
    image = numpy.full((16, 16), 0.25, dtype=numpy.float32)
    _, _, _, binary, _ = threshold(
        image, threshold_scope=scope, threshold_method=Method.OTSU, window_size=5
    )
    assert binary.all()


def test_predefined_zero_threshold_is_inclusive():
    image = numpy.zeros((16, 16), dtype=numpy.float32)
    mask = numpy.zeros_like(image, dtype=bool)
    mask[4:12, 4:12] = True
    _, _, _, binary, _ = threshold(image, mask=mask, predefined_threshold=0)
    numpy.testing.assert_array_equal(binary, mask)


def test_automatic_zero_threshold_mixed_image_still_inclusive():
    image = numpy.zeros((16, 16), dtype=numpy.float32)
    image[3:5, 3:5] = 1
    _, _, _, binary, _ = threshold(image, threshold_correction_factor=0)
    assert binary.all()


@pytest.mark.parametrize("scope", [Scope.GLOBAL, Scope.ADAPTIVE])
def test_automatic_threshold_blank_volume(scope):
    image = numpy.zeros((3, 16, 16), dtype=numpy.float32)
    _, _, _, binary, _ = threshold(
        image,
        threshold_scope=scope,
        threshold_method=Method.OTSU,
        window_size=5,
        volumetric=True,
    )
    assert not binary.any()


@pytest.mark.parametrize("scope", [Scope.GLOBAL, Scope.ADAPTIVE])
def test_automatic_threshold_fully_masked_image(scope):
    image = numpy.ones((16, 16), dtype=numpy.float32)
    mask = numpy.zeros_like(image, dtype=bool)
    _, _, _, binary, _ = threshold(
        image,
        mask=mask,
        threshold_scope=scope,
        threshold_method=Method.OTSU,
        window_size=5,
    )
    assert not binary.any()
