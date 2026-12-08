"""Resize module core functionality.

This module contains the extracted resize functions that implement
the core image resizing algorithms.
"""

from typing import Annotated

from pydantic import ConfigDict, Field, validate_call

from cellprofiler_library.functions.image_processing import apply_resize
from cellprofiler_library.opts.resize import (
    DimensionMethod,
    InterpolationMethod,
    ResizingMethod,
)
from cellprofiler_library.types import ImageAny, ImageBinary, ImageGrayscaleMask


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def resize_image(
    im_pixel_data: Annotated[
        ImageAny, Field(description="Input image pixel data array")
    ],
    im_mask: Annotated[ImageGrayscaleMask, Field(description="Input image mask")],
    im_dimensions: Annotated[
        int, Field(description="Number of spatial dimensions in the image", ge=2, le=3)
    ],
    im_crop_mask: Annotated[ImageBinary | None, Field(description="Image crop mask")],
    size_method: Annotated[
        ResizingMethod, Field(description="Method for determining resize dimensions")
    ],
    resizing_factor_x: Annotated[
        float, Field(description="X-axis scaling factor", gt=0)
    ],
    resizing_factor_y: Annotated[
        float, Field(description="Y-axis scaling factor", gt=0)
    ],
    resizing_factor_z: Annotated[
        float | None, Field(description="Z-axis scaling factor", gt=0)
    ],
    use_manual_or_image: Annotated[
        DimensionMethod, Field(description="Method for specifying dimensions")
    ],
    specific_width: Annotated[
        int | None, Field(description="Specific width in pixels", ge=1)
    ],
    specific_height: Annotated[
        int | None, Field(description="Specific height in pixels", ge=1)
    ],
    specific_planes: Annotated[
        int | None, Field(description="Specific number of planes", ge=1)
    ],
    reference_image_shape: Annotated[
        tuple[int, ...] | None,
        Field(description="Shape of reference image for dimensions"),
    ],
    interpolation_method: Annotated[
        InterpolationMethod, Field(description="Interpolation method for resizing")
    ],
) -> tuple[ImageAny, ImageGrayscaleMask, ImageBinary | None]:
    # Apply the resize operation using library
    return apply_resize(
        im_pixel_data,
        im_mask,
        im_dimensions,
        im_crop_mask,
        size_method,
        resizing_factor_x,
        resizing_factor_y,
        resizing_factor_z,
        use_manual_or_image,
        specific_width,
        specific_height,
        specific_planes,
        reference_image_shape,
        interpolation_method,
    )
