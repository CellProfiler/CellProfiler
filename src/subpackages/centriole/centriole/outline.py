import numpy


def outline(labels):
    """Given a label matrix, return a matrix of the outlines of the labeled objects

    If a pixel is not zero and has at least one neighbor with a different
    value, then it is part of the outline. For 3D label matrices, neighbors
    include voxels adjacent along the last array axis (previously ignored),
    so touching faces perpendicular to that axis are now outlined on both
    objects, keeping :func:`MeasureObjectNeighbors` percent-touching
    symmetric regardless of how the geometry is rotated.
    """

    output = numpy.zeros(labels.shape, labels.dtype)
    different = numpy.zeros(labels.shape, bool)

    # Axis 0 (first axis): adjacent slices differ.
    d0 = labels[1:] != labels[:-1]
    different[1:][d0] = True
    different[:-1][d0] = True
    # Axis 1 (second axis): adjacent slices differ.
    d1 = labels[:, 1:] != labels[:, :-1]
    different[:, 1:][d1] = True
    different[:, :-1][d1] = True
    # Axis 2 (third axis): for 3D, detect changes along the last array axis.
    if labels.ndim == 3:
        d2 = labels[:, :, 1:] != labels[:, :, :-1]
        different[:, :, 1:][d2] = True
        different[:, :, :-1][d2] = True

    # Diagonals within the (axis 0, axis 1) plane (unchanged 2D behavior).
    d01 = labels[1:, 1:] != labels[:-1, :-1]
    d02 = labels[1:, :-1] != labels[:-1, 1:]
    different[1:, 1:][d01] = True
    different[:-1, :-1][d01] = True
    different[1:, :-1][d02] = True
    different[:-1, 1:][d02] = True
    if labels.ndim == 3:
        # Diagonals spanning axis 2 for full 3D (26-connectivity) outlines.
        d0_2 = labels[1:, :, 1:] != labels[:-1, :, :-1]
        d1_2 = labels[:, 1:, 1:] != labels[:, :-1, :-1]
        d0_2b = labels[1:, :, :-1] != labels[:-1, :, 1:]
        d1_2b = labels[:, 1:, :-1] != labels[:, :-1, 1:]
        different[1:, :, 1:][d0_2] = True
        different[:-1, :, :-1][d0_2] = True
        different[:, 1:, 1:][d1_2] = True
        different[:, :-1, :-1][d1_2] = True
        different[1:, :, :-1][d0_2b] = True
        different[:-1, :, 1:][d0_2b] = True
        different[:, 1:, :-1][d1_2b] = True
        different[:, :-1, 1:][d1_2b] = True

    # Labels on edges need outlines.
    different[0] = True
    different[-1] = True
    different[:, 0] = True
    different[:, -1] = True
    if labels.ndim == 3:
        different[:, :, 0] = True
        different[:, :, -1] = True

    output[different] = labels[different]
    return output
