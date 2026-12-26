from pydantic import ConfigDict, validate_call

from cellprofiler_library.functions.image_processing import (
    gray_to_cmyk,
    gray_to_composite_color,
    gray_to_rgb,
    gray_to_stacked_color,
)
from cellprofiler_library.opts.graytocolor import Scheme
from cellprofiler_library.types import Image2DColor, Image2DGrayscale


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def gray_to_color(
    pixel_data_arr: list[Image2DGrayscale | None],
    scheme: Scheme,
    color_array: list[tuple[int, int, int]] | None = None,
    weight_array: list[float] | None = None,
    adjustment_factor_array: list[float] | None = None,
    intensities: list[tuple[float, ...]] = [  # noqa: B006
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ],
    wants_rescale: bool = True,
) -> Image2DColor:
    rgb_pixel_data = None
    if scheme == Scheme.RGB:
        assert adjustment_factor_array is not None, (
            "adjustment_factor_array must be provided for RGB mode"
        )
        assert intensities is not None, "intensities must be provided for RGB mode"
        rgb_pixel_data = gray_to_rgb(
            pixel_data_arr=pixel_data_arr,
            adjustment_factor_array=adjustment_factor_array,
            intensities=intensities,
            wants_rescale=wants_rescale,
        )
    elif scheme == Scheme.CMYK:
        assert adjustment_factor_array is not None, (
            "adjustment_factor_array must be provided for CMYK mode"
        )
        assert intensities is not None, "intensities must be provided for CMYK mode"
        rgb_pixel_data = gray_to_cmyk(
            pixel_data_arr=pixel_data_arr,
            adjustment_factor_array=adjustment_factor_array,
            intensities=intensities,
            wants_rescale=wants_rescale,
        )
    elif scheme == Scheme.COMPOSITE:
        assert color_array is not None, (
            "color_array must be provided for composite mode"
        )
        assert weight_array is not None, (
            "weight_array must be provided for composite mode"
        )
        rgb_pixel_data = gray_to_composite_color(
            pixel_data_arr=pixel_data_arr,
            color_array=color_array,
            weight_array=weight_array,
            wants_rescale=wants_rescale,
        )
    elif scheme == Scheme.STACK:
        assert pixel_data_arr is not None, (
            "pixel_data_arr must be provided for stack mode"
        )
        rgb_pixel_data = gray_to_stacked_color(
            pixel_data_arr=pixel_data_arr,
        )
    else:
        raise ValueError(
            f"Unimplemented scheme: {scheme.value if isinstance(scheme, Scheme) else scheme}"
        )
    if scheme.value != Scheme.STACK and wants_rescale:
        # If we rescaled, clip values that went out of range after multiplication
        rgb_pixel_data[rgb_pixel_data > 1] = 1
    return rgb_pixel_data
