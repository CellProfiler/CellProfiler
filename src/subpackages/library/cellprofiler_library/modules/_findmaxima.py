from typing import Annotated

from pydantic import ConfigDict, Field, validate_call

from cellprofiler_library.functions.image_processing import (
    apply_target_mask,
    find_maxima_in_data,
    find_maxima_threshold,
)
from cellprofiler_library.opts.findmaxima import BackgroundExclusionMode
from cellprofiler_library.types import ImageAny, ImageBinary, ObjectSegmentation


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def find_maxima(
    x_data: Annotated[ImageAny, Field(description="Input image to search for maxima")],
    exclude_mode: Annotated[
        BackgroundExclusionMode, Field(description="Method for excluding background")
    ],
    min_distance_value: Annotated[
        int, Field(description="Minimum distance between maxima")
    ],  # Minimum distance between maxima
    label_maxima: Annotated[bool, Field(description="Individually label maxima?")],
    min_intensity_value: Annotated[
        float | None, Field(description="Specify the minimum intensity of a peak")
    ],
    target_mask: Annotated[
        ImageAny | ObjectSegmentation | None,
        Field(description="The image or objects to search within"),
    ],
) -> ImageBinary | ObjectSegmentation:
    th_abs = min_intensity_value

    if exclude_mode.value == BackgroundExclusionMode.THRESHOLD.value:
        x_data = find_maxima_threshold(x_data)
    elif exclude_mode.value == BackgroundExclusionMode.MASK.value:
        assert target_mask is not None, "Mask image is required for mask mode"
        x_data = apply_target_mask(x_data, target_mask)
    elif exclude_mode.value == BackgroundExclusionMode.OBJECTS.value:
        assert target_mask is not None, "Objects are required for within objects mode"
        x_data = apply_target_mask(x_data, target_mask)
    else:
        raise NotImplementedError("Invalid background method choice")

    return find_maxima_in_data(x_data, min_distance_value, label_maxima, th_abs)
