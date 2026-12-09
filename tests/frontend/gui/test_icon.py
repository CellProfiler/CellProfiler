import datetime
import os

import pytest
from cellprofiler.gui.utilities.icon import (
    DEFAULT_ICON_NAME,
    ICON_MONTH_ENV,
    SEASONAL_ICON_NAMES,
    icon_path,
    seasonal_icon_name,
)

EXPECTED = {
    1: "CellebrateProfiler",
    2: "CellentinesProfiler",
    10: "SpellProfiler",
    11: "CellProfaller",
    12: "JingleCellProfiler",
}


@pytest.fixture(autouse=True)
def clear_override(monkeypatch):
    monkeypatch.delenv(ICON_MONTH_ENV, raising=False)


@pytest.mark.parametrize("month", range(1, 13))
def test_seasonal_icon_name(month):
    today = datetime.date(2026, month, 15)
    assert seasonal_icon_name(today) == EXPECTED.get(month, DEFAULT_ICON_NAME)


@pytest.mark.parametrize(
    "override,expected", [("10", "SpellProfiler"), ("5", "CellProfiler")]
)
def test_env_override(monkeypatch, override, expected):
    monkeypatch.setenv(ICON_MONTH_ENV, override)
    assert seasonal_icon_name(datetime.date(2026, 12, 1)) == expected


@pytest.mark.parametrize("override", ["13", "0", "october"])
def test_invalid_env_override_ignored(monkeypatch, override):
    monkeypatch.setenv(ICON_MONTH_ENV, override)
    assert seasonal_icon_name(datetime.date(2026, 12, 1)) == "JingleCellProfiler"


@pytest.mark.parametrize(
    "name", [DEFAULT_ICON_NAME] + list(SEASONAL_ICON_NAMES.values())
)
@pytest.mark.parametrize("extension", [".png", ".ico", ".icns"])
def test_icon_assets_exist(name, extension):
    assert os.path.isfile(icon_path(name, extension))


def test_rounded_rect_alpha():
    from cellprofiler.gui.utilities.icon import rounded_rect_alpha

    mask = rounded_rect_alpha(100, 20)
    assert mask.shape == (100, 100)
    assert mask[50, 50] == 1
    assert mask[50, 0] == 1
    assert mask[0, 50] == 1
    assert mask[0, 0] == 0
    assert mask[99, 99] == 0
    assert (mask == mask.T).all()
    assert (mask == mask[::-1, ::-1]).all()


@pytest.mark.parametrize("month", ["5", "12"])
def test_dock_image_fits_macos_grid(monkeypatch, month):
    import numpy
    import wx
    from cellprofiler.gui.utilities import icon

    monkeypatch.setenv(ICON_MONTH_ENV, month)
    monkeypatch.setattr(icon, "cp_image", None)
    app = wx.App.Get() or wx.App(False)
    img = icon.get_cp_dock_image()
    assert app is not None
    assert img.GetWidth() == img.GetHeight() == icon.MACOS_ICON_CANVAS
    alpha = numpy.frombuffer(bytes(img.GetAlpha()), numpy.uint8).reshape(
        img.GetHeight(), img.GetWidth()
    )
    ys, xs = numpy.nonzero(alpha)
    offset = (icon.MACOS_ICON_CANVAS - icon.MACOS_ICON_BODY) // 2
    last = offset + icon.MACOS_ICON_BODY - 1
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (offset, last, offset, last)
    assert alpha[offset, offset] == 0
    assert alpha[icon.MACOS_ICON_CANVAS // 2, offset] > 127


@pytest.mark.parametrize(
    "version,expected",
    [
        ("26.0", True),
        ("26.7.3", True),
        ("27.1", True),
        ("16.0", True),
        ("15.6.1", False),
        ("14.0", False),
        ("10.15.7", False),
        ("", False),
    ],
)
def test_macos_uses_liquid_glass(version, expected):
    from cellprofiler.gui.utilities.icon import macos_uses_liquid_glass

    assert macos_uses_liquid_glass(version) is expected


def test_macos_uses_liquid_glass_off_macos(monkeypatch):
    from cellprofiler.gui.utilities import icon

    monkeypatch.setattr(icon.sys, "platform", "linux")
    assert icon.macos_uses_liquid_glass() is False
