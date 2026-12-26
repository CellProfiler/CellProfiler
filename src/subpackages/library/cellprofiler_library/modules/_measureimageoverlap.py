from typing import Annotated

import numpy
from pydantic import BaseModel, ConfigDict, Field, validate_call

from cellprofiler_library.functions.measurement import (
    compute_earth_movers_distance,
    measure_image_overlap_statistics,
)
from cellprofiler_library.measurements.measurement_model import LibraryMeasurements
from cellprofiler_library.opts.measureimageoverlap import (
    ALL_FEATURES,
    C_IMAGE_OVERLAP,
    DM,
    Feature,
)
from cellprofiler_library.types import ImageBinary, ImageBinaryMask

ImageOverlapStatistics = list[tuple[str, int | float | numpy.float64 | numpy.int_]]


class ImageOverlapDisplayData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    statistics: ImageOverlapStatistics


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def measureimageoverlap(
    ground_truth_image: Annotated[
        ImageBinary, Field(description="Ground truth binary image")
    ],
    test_image: Annotated[ImageBinary, Field(description="Test binary image")],
    test_image_name: Annotated[str, Field(description="Name of the test image")],
    mask: Annotated[ImageBinaryMask | None, Field(description="Mask image")] = None,
    calculate_emd: Annotated[
        bool, Field(description="Calculate Earth Movers Distance")
    ] = False,
    max_distance: Annotated[int, Field(description="Maximum distance for EMD")] = 250,
    penalize_missing: Annotated[
        bool, Field(description="Penalize missing points")
    ] = False,
    decimation_method: Annotated[
        DM, Field(description="Decimation method")
    ] = DM.KMEANS,
    max_points: Annotated[int, Field(description="Maximum number of points")] = 250,
    return_visualization_data: Annotated[
        bool, Field(description="Return data for display")
    ] = False,
) -> LibraryMeasurements | tuple[LibraryMeasurements, ImageOverlapDisplayData]:

    all_features = list(ALL_FEATURES)

    data = measure_image_overlap_statistics(
        ground_truth_image=ground_truth_image, test_image=test_image, mask=mask
    )

    if calculate_emd:
        all_features.append(Feature.EARTH_MOVERS_DISTANCE)
        emd = compute_earth_movers_distance(
            ground_truth_image=ground_truth_image,
            test_image=test_image,
            max_distance=max_distance,
            penalize_missing=penalize_missing,
            decimation_method=decimation_method,
            max_points=max_points,
        )
        data.update({"EarthMoversDistance": emd})

    measurements = LibraryMeasurements()
    stats: ImageOverlapStatistics = []

    for key, value in data.items():
        if isinstance(value, (int, float, numpy.number)):
            # Scalar measurement
            # Overlap_true_positives_Orig_Blue
            feature_name = f"{C_IMAGE_OVERLAP}_{key}_{test_image_name}"
            measurements.add_image_measurement(feature_name, float(value))
            if key in all_features:
                stats.append((key, value))
        else:
            # Display data (arrays)
            measurements.image[key] = value

    if return_visualization_data:
        return measurements, ImageOverlapDisplayData(statistics=stats)
    return measurements
