from typing import Annotated

from pydantic import ConfigDict, Field, validate_call

from cellprofiler_library.functions.object_processing import find_centroids
from cellprofiler_library.types import ObjectSegmentation


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def shrink_to_object_centers(
    label_image: Annotated[ObjectSegmentation, Field(description="Input label image")],
) -> ObjectSegmentation:
    return find_centroids(label_image)
