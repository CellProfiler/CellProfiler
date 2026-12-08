import logging

import pytest

from cellprofiler_core.utilities.logging import (
    CP_LOGGER_PREFIXES,
    LOGGING_DISABLED,
    SourceFormatter,
    get_cp_log_level,
    set_log_level,
    third_party_logging_enabled,
)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("cellprofiler.modules.align", "[CP - INFO] msg"),
        ("cellprofiler_core.reader", "[CP - INFO] msg"),
        ("cellprofiler_library.functions", "[CP - INFO] msg"),
        ("root", "[root - INFO] msg"),
        ("numcodecs.registry", "[numcodecs - INFO] msg"),
        ("h5py", "[h5py - INFO] msg"),
    ],
)
def test_source_formatter(name, expected):
    formatter = SourceFormatter("[%(source)s - %(levelname)s] %(message)s")
    record = logging.LogRecord(name, logging.INFO, __file__, 1, "msg", None, None)
    assert formatter.format(record) == expected


@pytest.fixture
def restore_logging():
    names = ("matplotlib",) + CP_LOGGER_PREFIXES
    root_level = logging.root.level
    levels = {name: logging.getLogger(name).level for name in names}
    third_party = third_party_logging_enabled()
    yield
    set_log_level(str(root_level), third_party=third_party)
    logging.root.setLevel(root_level)
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def test_third_party_logging_disabled_by_default(restore_logging):
    set_log_level("DEBUG")
    assert not third_party_logging_enabled()
    assert get_cp_log_level() == logging.DEBUG
    assert logging.getLogger("cellprofiler_core.reader").isEnabledFor(logging.DEBUG)
    assert logging.getLogger("cellprofiler.modules.plugins.runcellpose").isEnabledFor(
        logging.DEBUG
    )
    assert logging.root.level == LOGGING_DISABLED
    assert not logging.getLogger("numcodecs.registry").isEnabledFor(logging.CRITICAL)
    assert not logging.getLogger("wx").isEnabledFor(logging.CRITICAL)


def test_third_party_logging_enabled(restore_logging):
    set_log_level("10", third_party=True)
    assert third_party_logging_enabled()
    assert get_cp_log_level() == logging.DEBUG
    assert logging.getLogger("numcodecs.registry").isEnabledFor(logging.DEBUG)
    assert not logging.getLogger("matplotlib.font_manager").isEnabledFor(logging.INFO)
