from __future__ import absolute_import
from __future__ import division
import numpy as np
import scipy.sparse
import scipy.ndimage

from .cpmorphology import minimum_enclosing_circle, fixup_scipy_ndimage_result
from .cpmorphology import fill_labeled_holes, draw_line
from centriole._np_compat import np_cumproduct

# Limit each batch of complex polynomial values to 64 MiB when possible.
_ZERNIKE_BATCH_BYTES = 64 * 1024 * 1024


def construct_zernike_lookuptable(zernike_indexes):
    """Return a lookup table of the sum-of-factorial part of the radial
    polynomial of the zernike indexes passed
    
    zernike_indexes - an Nx2 array of the Zernike polynomials to be
                      computed.
    """
    n_max = np.max(zernike_indexes[:, 0])
    factorial = np.ones((1 + n_max,), dtype=float)
    factorial[1:] = np_cumproduct(np.arange(1, 1 + n_max, dtype=float))
    width = int(n_max // 2 + 1)
    lut = np.zeros((zernike_indexes.shape[0], width), dtype=float)
    for idx, (n, m) in enumerate(zernike_indexes):
        alt = 1
        npmh = (n + m) // 2
        nmmh = (n - m) // 2
        for k in range(0, nmmh + 1):
            lut[idx, k] = (
                alt
                * factorial[n - k]
                / (factorial[k] * factorial[npmh - k] * factorial[nmmh - k])
            )
            alt = -alt
    return lut


def construct_zernike_polynomials(x, y, zernike_indexes, mask=None, weight=None):
    """Return the zernike polynomials for all objects in an image
    
    x - the X distance of a point from the center of its object
    y - the Y distance of a point from the center of its object
    zernike_indexes - an Nx2 array of the Zernike polynomials to be computed.
    mask - a mask with same shape as X and Y of the points to consider
    weight - weightings of points with the same shape as X and Y (default
             weight on each point is 1).
    
    returns a height x width x N array of complex numbers which are the
    e^i portion of the sine and cosine of the Zernikes
    """
    if x.shape != y.shape:
        raise ValueError("X and Y must have the same shape")
    if mask is None:
        pass
    elif mask.shape != x.shape:
        raise ValueError("The mask must have the same shape as X and Y")
    else:
        x = x[mask]
        y = y[mask]
        if weight is not None:
            weight = weight[mask]
    lut = construct_zernike_lookuptable(zernike_indexes)  # precompute poly. coeffs.
    nzernikes = zernike_indexes.shape[0]
    # compute radii
    r_square = np.square(x)  # r_square = x**2
    np.add(r_square, np.square(y), out=r_square)  # r_square = x**2 + y**2
    # z = y + 1j*x
    # each Zernike polynomial is poly(r)*(r**m * np.exp(1j*m*phi)) ==
    #                            poly(r)*(y + 1j*x)**m
    z = np.empty(x.shape, complex)
    np.copyto(z.real, y)
    np.copyto(z.imag, x)
    # preallocate buffers
    s = np.empty_like(x)
    zf = np.zeros((nzernikes,) + x.shape, complex)
    z_pows = {}
    for idx, (n, m) in enumerate(zernike_indexes):
        s[:] = 0
        if not m in z_pows:
            if m == 0:
                z_pows[m] = complex(1.0)
            else:
                z_pows[m] = z if m == 1 else (z ** m)
        z_pow = z_pows[m]
        # use Horner scheme
        for k in range((n - m) // 2 + 1):
            s *= r_square
            s += lut[idx, k]
        s[r_square > 1] = 0
        if weight is not None:
            s *= weight.astype(s.dtype)
        if m == 0:
            np.copyto(zf[idx], s)  # zf[idx] = s
        else:
            np.multiply(s, z_pow, out=zf[idx])  # zf[idx] = s*exp_term

    if mask is None:
        result = zf.transpose(tuple(range(1, 1 + x.ndim)) + (0,))
    else:
        result = np.zeros(mask.shape + (nzernikes,), complex)
        result[mask] = zf.transpose(tuple(range(1, 1 + x.ndim)) + (0,))
    return result


def score_zernike(zf, radii, labels, indexes=None):
    """Score the output of construct_zernike_polynomials
    
    zf - polynomial values, with the shape of labels plus a final axis
         for the K polynomials
    radii - a vector of the radius of each of N labeled objects
    labels - a label matrix
    
    outputs a N x K matrix of the scores of each of the Zernikes for
    each labeled object.
    """
    if indexes is None:
        indexes = np.arange(1, np.max(labels) + 1, dtype=np.int32)
    else:
        indexes = np.array(indexes, dtype=np.int32)
    radii = np.asarray(radii, dtype=float)
    n = radii.size
    k = zf.shape[-1]
    score = np.zeros((n, k))
    if n == 0:
        return score
    areas = np.square(radii)
    areas *= np.pi
    for ki in range(k):
        zfk = zf[..., ki]
        real_score = scipy.ndimage.sum(zfk.real, labels, indexes)
        real_score = fixup_scipy_ndimage_result(real_score)

        imag_score = scipy.ndimage.sum(zfk.imag, labels, indexes)
        imag_score = fixup_scipy_ndimage_result(imag_score)
        # one_score = np.sqrt(real_score**2+imag_score**2) / areas
        np.square(real_score, out=real_score)
        np.square(imag_score, out=imag_score)
        one_score = real_score + imag_score
        np.sqrt(one_score, out=one_score)
        one_score /= areas
        score[:, ki] = one_score
    return score


def zernike(zernike_indexes, labels, indexes):
    """Compute the Zernike features for the labels with the label #s in indexes
    
    Returns an array of scores, with one row per label and one column per feature.
    """
    #
    # "Reverse_indexes" is -1 if a label # is not to be processed. Otherwise
    # reverse_index[label] gives you the index into indexes of the label
    # and other similarly shaped vectors (like the results)
    #
    indexes = np.array(indexes, dtype=np.int32)
    nindexes = len(indexes)
    reverse_indexes = np.empty((np.max(indexes) + 1,), int)
    reverse_indexes.fill(-1)
    reverse_indexes[indexes] = np.arange(indexes.shape[0], dtype=int)
    mask = reverse_indexes[labels] != -1

    centers, radii = minimum_enclosing_circle(labels, indexes)
    rows, cols = np.nonzero(mask)
    selected_labels = labels[rows, cols]
    if selected_labels.size == 0:
        # Absent labels have no area, so their normalized scores are undefined.
        return np.full((nindexes, len(zernike_indexes)), np.nan)
    object_indices = reverse_indexes[selected_labels]

    # Normalize the selected pixels to their objects' enclosing circles.
    y = (rows - centers[object_indices, 0]) / radii[object_indices]
    x = (cols - centers[object_indices, 1]) / radii[object_indices]

    # Score only the selected pixels and keep a bounded batch of terms in memory.
    bytes_per_term = max(1, selected_labels.size) * np.dtype(complex).itemsize
    batch_size = max(1, _ZERNIKE_BATCH_BYTES // bytes_per_term)
    score = np.empty((nindexes, len(zernike_indexes)))
    for start in range(0, len(zernike_indexes), batch_size):
        stop = start + batch_size
        score[:, start:stop] = score_zernike(
            construct_zernike_polynomials(x, y, zernike_indexes[start:stop]),
            radii,
            selected_labels,
            indexes,
        )
    return score


def get_zernike_indexes(limit=10):
    """Return a list of all Zernike indexes up to the given limit
    
    limit - return all Zernike indexes with N less than this limit
    
    returns an array of 2-tuples. Each tuple is organized as (N,M).
    The Zernikes are stored as complex numbers with the real part
    being (N,M) and the imaginary being (N,-M)
    """

    def zernike_indexes_iter(n_max):
        for n in range(0, n_max):
            for m in range(n % 2, n + 1, 2):
                yield n
                yield m

    z_ind = np.fromiter(zernike_indexes_iter(limit), np.intc)
    z_ind = z_ind.reshape((len(z_ind) // 2, 2))
    return z_ind
