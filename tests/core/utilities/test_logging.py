import logging

import pytest

from cellprofiler_core.utilities.logging import SourceFormatter


@pytest.mark.parametrize(
    "name,expected",
    [
        ("cellprofiler.modules.align", "[CP - INFO] msg"),
        ("cellprofiler_core.reader", "[CP - INFO] msg"),
        ("cellprofiler_library.functions", "[CP - INFO] msg"),
        ("root", "[CP - INFO] msg"),
        ("numcodecs.registry", "[numcodecs - INFO] msg"),
        ("h5py", "[h5py - INFO] msg"),
    ],
)
def test_source_formatter(name, expected):
    formatter = SourceFormatter("[%(source)s - %(levelname)s] %(message)s")
    record = logging.LogRecord(name, logging.INFO, __file__, 1, "msg", None, None)
    assert formatter.format(record) == expected
