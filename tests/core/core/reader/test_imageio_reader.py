import numpy
import pytest
import tifffile

from cellprofiler_core.pipeline import ImageFile
from cellprofiler_core.readers.imageio_reader import ImageIOReader


@pytest.mark.parametrize("channel_first", [True, False])
def test_read_tiff_volume_with_channels_last(tmp_path, channel_first):
    pixels = numpy.arange(2 * 7 * 11 * 3, dtype=numpy.uint16).reshape(2, 7, 11, 3)
    filename = tmp_path / "volume.ome.tif"
    if channel_first:
        tifffile.imwrite(filename, numpy.moveaxis(pixels, -1, 1),
                         photometric="minisblack", metadata={"axes": "ZCYX"})
    else:
        tifffile.imwrite(filename, pixels, photometric="rgb", metadata={"axes": "ZYXS"})
    reader = ImageIOReader(ImageFile(filename.as_uri()))
    try:
        numpy.testing.assert_array_equal(reader.read_volume(), pixels)
        numpy.testing.assert_array_equal(reader.read_volume(c=1), pixels[..., 1])
    finally:
        reader.close()
