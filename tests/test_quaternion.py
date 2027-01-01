"""Check quaternion order and bit preservation for single and batched poses."""
from __future__ import annotations

import numpy as np
import pytest

from long_horizon_vla.common.quaternion import wxyz_to_xyzw, xyzw_to_wxyz

CASES = [
    [0.0, 0.0, 0.0, 1.0],
    [0.1, 0.2, 0.3, 0.9273618495495704],
    [-0.5, 0.5, -0.5, 0.5],
    [1.0, 2.0, 3.0, 4.0],
]


def test_xyzw_to_wxyz_moves_the_scalar_to_the_front():
    assert list(xyzw_to_wxyz(np.array([1.0, 2.0, 3.0, 4.0]))) == [4.0, 1.0, 2.0, 3.0]


def test_wxyz_to_xyzw_moves_the_scalar_to_the_back():
    assert list(wxyz_to_xyzw(np.array([4.0, 1.0, 2.0, 3.0]))) == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("values", CASES)
def test_the_two_are_inverses(values):
    quaternion = np.asarray(values)
    assert np.array_equal(wxyz_to_xyzw(xyzw_to_wxyz(quaternion)), quaternion)
    assert np.array_equal(xyzw_to_wxyz(wxyz_to_xyzw(quaternion)), quaternion)


def test_a_list_is_accepted_and_an_array_comes_back():
    result = xyzw_to_wxyz([1.0, 2.0, 3.0, 4.0])
    assert isinstance(result, np.ndarray)
    assert list(result) == [4.0, 1.0, 2.0, 3.0]


def test_the_dtype_is_kept():
    for dtype in (np.float32, np.float64):
        assert xyzw_to_wxyz(np.array([1, 2, 3, 4], dtype=dtype)).dtype == dtype


def test_a_stack_of_quaternions_converts_row_by_row():
    stack = np.asarray(CASES)
    converted = xyzw_to_wxyz(stack)
    assert converted.shape == stack.shape
    for row, expected in zip(converted, stack):
        assert np.array_equal(row, xyzw_to_wxyz(expected))


def test_a_wrong_length_is_refused():
    with pytest.raises(ValueError):
        xyzw_to_wxyz(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        wxyz_to_xyzw(np.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_component_order_preserves_each_bit(dtype):
    # Use an explicit second convention so inverse mistakes cannot cancel out.
    xyzw = np.asarray(CASES, dtype=dtype).reshape(2, 2, 4)
    xyzw[0, 0, 0] = -0.0
    wxyz = np.asarray([
        [[1.0, -0.0, 0.0, 0.0], [0.9273618495495704, 0.1, 0.2, 0.3]],
        [[0.5, -0.5, 0.5, -0.5], [4.0, 1.0, 2.0, 3.0]],
    ], dtype=dtype)
    for fn, source, expected in ((xyzw_to_wxyz, xyzw, wxyz), (wxyz_to_xyzw, wxyz, xyzw)):
        actual = fn(source[:, ::-1])
        assert actual.shape == expected.shape
        assert actual.dtype == dtype
        assert actual.tobytes() == expected[:, ::-1].tobytes()
