import numpy
import pytest
import tifffile

from cellprofiler_core.pipeline import ImageFile
from cellprofiler_core.readers.imageio_reader import ImageIOReader


@pytest.mark.parametrize("axes", ["ZCYX", "ZSYX", "ZYXS"])
def test_read_tiff_volume_with_channels_last(tmp_path, axes):
    pixels = numpy.arange(2 * 7 * 11 * 3, dtype=numpy.uint16).reshape(2, 7, 11, 3)
    filename = tmp_path / "volume.ome.tif"
    if axes == "ZCYX":
        tifffile.imwrite(filename, numpy.moveaxis(pixels, -1, 1),
                         photometric="minisblack", metadata={"axes": axes})
    elif axes == "ZSYX":
        tifffile.imwrite(filename, numpy.moveaxis(pixels, -1, 1),
                         photometric="rgb", planarconfig="separate", metadata={"axes": axes})
    else:
        tifffile.imwrite(filename, pixels, photometric="rgb", metadata={"axes": axes})
    reader = ImageIOReader(ImageFile(filename.as_uri()))
    try:
        numpy.testing.assert_array_equal(reader.read_volume(), pixels)
        numpy.testing.assert_array_equal(reader.read_volume(c=1), pixels[..., 1])
    finally:
        reader.close()
