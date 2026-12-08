import os

import numpy
import pytest
import skimage
import skimage.measure
import tifffile
from cellprofiler_library.functions.file_processing import (
    save_object_image_crops,
    save_tiff,
)


@pytest.mark.parametrize("n_channels", [2, 3, 4, 5])
def test_save_tiff_imagej_channels(n_channels, tmp_path):
    rng = numpy.random.default_rng(0)
    pixels = (rng.random((n_channels, 10, 12)) * 255).astype(numpy.uint8)
    filename = tmp_path / "stack.tiff"

    save_tiff(filename, pixels, check_contrast=False, imagej=True)

    with tifffile.TiffFile(filename) as tif:
        assert tif.is_imagej
        assert tif.series[0].axes == "CYX"
        numpy.testing.assert_array_equal(tif.asarray(), pixels)


@pytest.mark.parametrize("n_channels", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "file_format, convert",
    [("tiff8", skimage.img_as_ubyte), ("tiff16", skimage.img_as_uint)],
)
def test_save_object_image_crops_channelstack(
    n_channels, file_format, convert, tmp_path
):
    rng = numpy.random.default_rng(0)
    pixel_data = rng.random((40, 50, n_channels)).astype(numpy.float32)

    segmented = numpy.zeros((40, 50), dtype=int)
    segmented[5:15, 5:20] = 1
    segmented[20:35, 25:45] = 2

    filenames = save_object_image_crops(
        input_image=pixel_data,
        input_objects=segmented,
        save_dir=str(tmp_path),
        file_format=file_format,
        save_names={"input_filename": None, "input_objects_name": "example"},
        channelstack=True,
    )

    assert filenames == [
        os.path.join(str(tmp_path), f"example_{label}.tiff") for label in (1, 2)
    ]

    for label, filename in zip((1, 2), filenames):
        mask_in = numpy.repeat(
            (segmented == label)[:, :, numpy.newaxis], n_channels, axis=2
        )
        expected = skimage.measure.regionprops(
            mask_in.astype(int), intensity_image=pixel_data
        )[0].image_intensity

        with tifffile.TiffFile(filename) as tif:
            assert tif.is_imagej
            assert tif.series[0].axes == "CYX"
            saved = tif.asarray()

        numpy.testing.assert_array_equal(
            numpy.transpose(saved, (1, 2, 0)), convert(expected)
        )


def test_save_object_image_crops_color_not_channelstack(tmp_path):
    rng = numpy.random.default_rng(0)
    pixel_data = rng.random((40, 50, 3)).astype(numpy.float32)

    segmented = numpy.zeros((40, 50), dtype=int)
    segmented[5:15, 5:20] = 1

    (filename,) = save_object_image_crops(
        input_image=pixel_data,
        input_objects=segmented,
        save_dir=str(tmp_path),
        file_format="tiff8",
        save_names={"input_filename": None, "input_objects_name": "example"},
    )

    with tifffile.TiffFile(filename) as tif:
        assert not tif.is_imagej
        assert tif.series[0].axes == "YXS"
        assert tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
