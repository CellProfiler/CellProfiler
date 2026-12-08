import numpy

from cellprofiler_library.functions.object_processing import split_objects


def test_split_objects_splits_disconnected_pieces():
    labels = numpy.zeros((10, 20), int)
    labels[2:5, 3:8] = 1
    labels[2:5, 13:18] = 1
    output = split_objects(labels)
    assert output[3, 5] != output[3, 15]
    assert set(numpy.unique(output)) == {0, 1, 2}


def test_split_objects_keeps_touching_objects_separate():
    labels = numpy.zeros((10, 20), int)
    labels[2:5, 3:8] = 1
    labels[2:5, 8:13] = 2
    output = split_objects(labels)
    assert output[3, 5] != output[3, 10]
    assert len(numpy.unique(output[labels == 1])) == 1
    assert len(numpy.unique(output[labels == 2])) == 1


def test_split_objects_diagonal_pixels_connected():
    labels = numpy.zeros((5, 5), int)
    labels[1, 1] = 1
    labels[2, 2] = 1
    output = split_objects(labels)
    assert output[1, 1] == output[2, 2] == 1


def test_split_objects_3d_keeps_touching_objects_separate():
    labels = numpy.zeros((4, 10, 20), int)
    labels[1:3, 2:5, 3:8] = 1
    labels[1:3, 2:5, 8:13] = 2
    labels[1:3, 2:5, 15:18] = 2
    output = split_objects(labels)
    assert len(numpy.unique(output[output > 0])) == 3
    assert output[1, 3, 5] != output[1, 3, 10]
    assert output[1, 3, 10] != output[1, 3, 16]
