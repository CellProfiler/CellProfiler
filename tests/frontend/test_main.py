import os.path
import re

import cellprofiler.__main__
import pytest
from cellprofiler_core.constants.measurement import EXPERIMENT
from cellprofiler_core.constants.pipeline import EXIT_STATUS
from cellprofiler_core.measurement import Measurements

import tests.frontend


@pytest.fixture(scope="module")
def resources():
    return os.path.join(os.path.dirname(tests.frontend.__file__), "resources/test_main")


def test_get_batch_commands_grouped_batch_data(resources, capsys):
    batch_file = os.path.join(resources, "grouped_batch_data.h5")

    cellprofiler.__main__.get_batch_commands(batch_file)

    batch_commands = capsys.readouterr()[0].strip().split("\n")

    assert len(batch_commands) == 3

    expected_groups = [("1", "3"), ("4", "6"), ("7", "9")]

    groups = [
        re.match(".* -f ([0-9]) -l ([0-9])", batch_command).groups()
        for batch_command in batch_commands
    ]

    assert groups == expected_groups


def test_get_batch_commands(resources, capsys):
    batch_file = os.path.join(resources, "batch_data.h5")

    cellprofiler.__main__.get_batch_commands(batch_file)

    batch_commands = capsys.readouterr()[0].strip().split("\n")

    assert len(batch_commands) == 9

    for idx, batch_command in enumerate(batch_commands):
        first, last = re.match(".* -f ([0-9]) -l ([0-9])", batch_command).groups()

        assert first == str(idx + 1)

        assert last == first


def test_get_batch_commands_grouped_by_metadata_batch_data(resources, capsys):
    batch_file = os.path.join(resources, "metadata_batch_data.h5")

    cellprofiler.__main__.get_batch_commands(batch_file)

    batch_commands = capsys.readouterr()[0].strip().split("\n")

    assert len(batch_commands) == 3

    expected_groups = ["g01", "g02", "g03"]

    groups = [
        re.match(".* -g Metadata_Plate=(g0[0-9])", batch_command).groups()[0]
        for batch_command in batch_commands
    ]

    assert groups == expected_groups


def test_print_groups(resources, capsys):
    batch_file = os.path.join(resources, "batch_data.h5")

    cellprofiler.__main__.print_groups(batch_file)

    print_groups_str = capsys.readouterr()[0].strip()
    print_groups = eval(print_groups_str)

    assert len(print_groups) == 9

    for i, g in enumerate(print_groups):
        # Assert only 1 image per group
        assert len(g[1]) == 1

        imnr = g[1][0]
        # Assert internal consistency between group metadata and image number
        assert int(g[0]["ImageNumber"]) == imnr
        # Assert order correctly
        assert i + 1 == imnr


@pytest.mark.parametrize(
    "platform,environ,expected",
    [
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, "x11,wayland"),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, "x11,wayland"),
        (
            "linux",
            {"WAYLAND_DISPLAY": "wayland-0", "GDK_BACKEND": "wayland"},
            "wayland",
        ),
        ("linux", {"DISPLAY": ":0"}, None),
        ("linux", {"WAYLAND_DISPLAY": ""}, None),
        ("darwin", {"WAYLAND_DISPLAY": "wayland-0"}, None),
        ("win32", {"WAYLAND_DISPLAY": "wayland-0"}, None),
    ],
)
def test_prefer_xwayland(platform, environ, expected):
    cellprofiler.__main__.prefer_xwayland(environ, platform)

    assert environ.get("GDK_BACKEND") == expected


def test_exit_code_from_measurements_without_a_run():
    assert cellprofiler.__main__.exit_code_from_measurements(None) == 1


def test_exit_code_from_measurements_complete():
    measurements = Measurements()
    measurements.add_experiment_measurement(EXIT_STATUS, "Complete")

    assert measurements.has_feature(EXPERIMENT, EXIT_STATUS)

    assert cellprofiler.__main__.exit_code_from_measurements(measurements) == 0


def test_exit_code_from_measurements_failure():
    """Regression test for CellProfiler#5310

    A run whose post_run failed was recorded as Complete by Pipeline.post_run,
    and the headless runner ignored the recorded status entirely, so the
    process exited 0 after failing to write its last-cycle output.
    """
    measurements = Measurements()
    measurements.add_experiment_measurement(EXIT_STATUS, "Failure")

    assert cellprofiler.__main__.exit_code_from_measurements(measurements) == 1
