from types import SimpleNamespace

import numpy
import pytest
import tifffile

from cellprofiler_core.readers.imageio_reader_v3 import ImageIOReaderV3


@pytest.mark.parametrize(
    ("dtype", "expected_scale"),
    [(numpy.uint8, (0.0, 255.0)), (numpy.uint16, (0.0, 65535.0)), (numpy.float32, None)],
)
def test_read_volume_with_metadata_rescale(tmp_path, dtype, expected_scale):
    pixels = numpy.arange(2 * 7 * 11 * 3, dtype=dtype).reshape(2, 7, 11, 3)
    filename = tmp_path / "rgb.ome.tif"
    tifffile.imwrite(filename, pixels, photometric="rgb", metadata={"axes": "ZYXS"})
    reader = ImageIOReaderV3(SimpleNamespace(path=str(filename)))
    try:
        data, scale = reader.read_volume(wants_metadata_rescale=True)
        numpy.testing.assert_array_equal(data, pixels)
        assert scale == expected_scale
        numpy.testing.assert_array_equal(reader.read_volume(c=1), pixels[..., 1])
    finally:
        reader.close()
