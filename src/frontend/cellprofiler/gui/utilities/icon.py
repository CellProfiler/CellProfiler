import datetime
import importlib.resources
import logging
import os
import sys

import cellprofiler.icons

LOGGER = logging.getLogger(__name__)

DEFAULT_ICON_NAME = "CellProfiler"

SEASONAL_ICON_NAMES = {
    1: "CellebrateProfiler",
    2: "CellentinesProfiler",
    10: "SpellProfiler",
    11: "CellProfaller",
    12: "JingleCellProfiler",
}

ICON_MONTH_ENV = "CELLPROFILER_ICON_MONTH"

cp_image = None


def _icon_month(today=None):
    override = os.environ.get(ICON_MONTH_ENV)
    if override:
        try:
            month = int(override)
            if 1 <= month <= 12:
                return month
        except ValueError:
            pass
        LOGGER.warning(f"Ignoring invalid {ICON_MONTH_ENV}={override!r}")
    if today is None:
        today = datetime.date.today()
    return today.month


def seasonal_icon_name(today=None):
    """The basename of the CellProfiler icon for the given (or current) date"""
    return SEASONAL_ICON_NAMES.get(_icon_month(today), DEFAULT_ICON_NAME)


def icon_path(name, extension):
    """The path to the named CellProfiler icon asset"""
    return str(
        importlib.resources.files("cellprofiler").joinpath(
            "data", "icons", name + extension
        )
    )


def _icon_path(extension):
    for name in (seasonal_icon_name(), DEFAULT_ICON_NAME):
        path = icon_path(name, extension)
        if os.path.isfile(path):
            return path
        LOGGER.debug(f"Icon not found: {path}")
    return path


def get_cp_image():
    """The CellProfiler icon as a wx.Image"""
    global cp_image

    if cp_image is None:
        import wx

        path = _icon_path(".png")
        try:
            cp_image = cellprofiler.icons.image_cache[path]
        except KeyError:
            cellprofiler.icons.image_cache[path] = cp_image = wx.Image(path)

    return cp_image


def get_cp_bitmap(size=None):
    """The CellProfiler icon as a wx.Bitmap"""
    import wx

    img = get_cp_image()
    if size is not None:
        img = img.Scale(size, size, wx.IMAGE_QUALITY_HIGH)
    return wx.Bitmap(img)


def get_cp_icon(size=None):
    """The CellProfiler icon as a wx.Icon"""
    import wx

    if sys.platform.startswith("win"):
        icon = wx.Icon()
        icon.LoadFile(_icon_path(".ico"), wx.BITMAP_TYPE_ICO)
        return icon
    icon = wx.Icon()
    icon.CopyFromBitmap(get_cp_bitmap(size))
    return icon


MACOS_ICON_CANVAS = 1024
MACOS_ICON_BODY = 824
MACOS_ICON_CORNER_RADIUS = 185.4

MACOS_LIQUID_GLASS_VERSION = 26
MACOS_LIQUID_GLASS_COMPAT_VERSION = 16


def macos_uses_liquid_glass(version=None):
    """Whether the running (or given) macOS version uses the Liquid Glass design

    Binaries linked against an SDK older than macOS 26 are told the system
    is version 16, so that is treated as macOS 26 too.
    """
    if version is None:
        if sys.platform != "darwin":
            return False
        import platform

        version = platform.mac_ver()[0]
    try:
        major = int(version.split(".")[0])
    except ValueError:
        return False
    return (
        major >= MACOS_LIQUID_GLASS_VERSION
        or major == MACOS_LIQUID_GLASS_COMPAT_VERSION
    )


def rounded_rect_alpha(size, radius):
    """An antialiased rounded-rectangle coverage mask of shape (size, size)"""
    import numpy

    half = size / 2.0
    coords = numpy.abs(numpy.arange(size) + 0.5 - half)
    qx = coords[numpy.newaxis, :] - (half - radius)
    qy = coords[:, numpy.newaxis] - (half - radius)
    outside = numpy.hypot(numpy.maximum(qx, 0), numpy.maximum(qy, 0))
    inside = numpy.minimum(numpy.maximum(qx, qy), 0)
    distance = outside + inside - radius
    return numpy.clip(0.5 - distance, 0, 1)


def get_cp_dock_image():
    """The CellProfiler icon fit to the macOS app icon grid as a wx.Image

    macOS draws a runtime Dock icon as-is, so the full-bleed artwork is
    cropped to its opaque extent, scaled to the grid's icon body, masked to
    its rounded rectangle, and centered on a transparent canvas.
    """
    import numpy
    import wx

    img = get_cp_image()
    if img.HasAlpha():
        alpha = numpy.frombuffer(bytes(img.GetAlpha()), numpy.uint8).reshape(
            img.GetHeight(), img.GetWidth()
        )
        ys, xs = numpy.nonzero(alpha > 127)
        if len(xs) > 0:
            img = img.GetSubImage(
                wx.Rect(
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() - xs.min() + 1),
                    int(ys.max() - ys.min() + 1),
                )
            )

    body = MACOS_ICON_BODY
    img = img.Scale(body, body, wx.IMAGE_QUALITY_HIGH)
    if not img.HasAlpha():
        img.InitAlpha()

    rgb = numpy.frombuffer(bytes(img.GetData()), numpy.uint8).reshape(body, body, 3)
    alpha = numpy.frombuffer(bytes(img.GetAlpha()), numpy.uint8).reshape(body, body)
    mask = rounded_rect_alpha(body, MACOS_ICON_CORNER_RADIUS)
    alpha = (alpha * mask).round().astype(numpy.uint8)

    canvas = MACOS_ICON_CANVAS
    offset = (canvas - body) // 2
    out_rgb = numpy.zeros((canvas, canvas, 3), numpy.uint8)
    out_alpha = numpy.zeros((canvas, canvas), numpy.uint8)
    out_rgb[offset : offset + body, offset : offset + body] = rgb
    out_alpha[offset : offset + body, offset : offset + body] = alpha

    result = wx.Image(canvas, canvas)
    result.SetData(out_rgb.tobytes())
    result.SetAlpha(out_alpha.tobytes())
    return result


def get_cp_dock_icon():
    """The CellProfiler icon fit to the macOS app icon grid as a wx.Icon"""
    import wx

    icon = wx.Icon()
    icon.CopyFromBitmap(wx.Bitmap(get_cp_dock_image()))
    return icon


def get_cp_icon_bundle():
    """The CellProfiler icon at multiple sizes as a wx.IconBundle"""
    import wx

    if sys.platform.startswith("win"):
        return wx.IconBundle(_icon_path(".ico"), wx.BITMAP_TYPE_ICO)
    bundle = wx.IconBundle()
    for size in (16, 24, 32, 48, 64, 128, 256):
        bundle.AddIcon(get_cp_icon(size))
    return bundle
