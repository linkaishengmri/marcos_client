"""Bitwise RX compatibility with the previous integer-list conversion path."""
import unittest

import msgpack
import numpy as np

from device import Device, _rx_integer_array


def previous_decode(dev, raw):
    output = {}
    for channel in ('rx0', 'rx1'):
        try:
            output[channel] = (dev._rx0_cic_factor/(1 << 24))*(
                np.array(raw[channel+'_i']).astype(np.int32).astype(float)
                + 1j*np.array(raw[channel+'_q']).astype(np.int32).astype(float))
        except (KeyError, TypeError):
            pass
    return output


class RXDecodeTests(unittest.TestCase):
    def setUp(self):
        self.device = object.__new__(Device)
        self.device._close_socket = False
        self.device._rx0_cic_factor = 0.723456789
        self.device._rx1_cic_factor = 0.5  # Preserve the existing scaling behavior.

    def assert_same(self, raw):
        expected = previous_decode(self.device, raw)
        actual = self.device._decode_run_seq_rxd(raw)
        self.assertEqual(actual.keys(), expected.keys())
        for channel in actual:
            self.assertEqual(actual[channel].shape, expected[channel].shape)
            self.assertEqual(actual[channel].dtype, expected[channel].dtype)
            self.assertEqual(actual[channel].tobytes(), expected[channel].tobytes())

    def test_uint32_wire_round_trip_and_sign_boundaries(self):
        rng = np.random.default_rng(7261)
        boundary = np.array([0, 1, 2**31-1, 2**31, 2**32-1], dtype=np.uint32)
        values = np.r_[boundary, rng.integers(0, 2**32, 50000, dtype=np.uint32)]
        raw = {key: np.roll(values, shift).tolist() for shift, key in
               enumerate(('rx0_i', 'rx0_q', 'rx1_i', 'rx1_q'))}
        self.assert_same(msgpack.unpackb(msgpack.packb(raw)))

    def test_signed_lists_tuples_and_zero_scaling(self):
        values = [-2**31, -1, 0, 1, 2**31-1]
        for scale in (0., -0., 1., 0.723456789):
            for container in (list, tuple):
                with self.subTest(scale=scale, container=container):
                    self.device._rx0_cic_factor = scale
                    self.assert_same({'rx0_i': container(values), 'rx0_q': container(values[::-1])})

    def test_numpy_integer_inputs_read_only_and_noncontiguous(self):
        for dtype in (np.uint32, np.int32, np.int64, np.uint64):
            values = np.arange(200, dtype=dtype)[::2]
            values.flags.writeable = False
            before = values.tobytes()
            with self.subTest(dtype=dtype):
                self.assert_same({'rx0_i': values, 'rx0_q': values[::-1],
                                  'rx1_i': values, 'rx1_q': values})
                self.assertEqual(values.tobytes(), before)

    def test_empty_and_missing_channels_keep_previous_behavior(self):
        for raw in ({}, {'rx0_i': [], 'rx0_q': []}, {'rx0_i': [1]},
                    {'rx1_i': [1, 2], 'rx1_q': [3, 4]},
                    {'rx0_i': None, 'rx0_q': [1], 'rx1_i': [2], 'rx1_q': [3]}):
            with self.subTest(raw=raw):
                self.assert_same(raw)

    def test_typed_buffer_keeps_unsigned_bits_and_owns_its_storage(self):
        values = [0, 2**31, 2**32-1]
        samples = _rx_integer_array(values)
        self.assertEqual(samples.dtype, np.dtype(np.uint32))
        values[:] = [9, 9, 9]
        np.testing.assert_array_equal(samples, [0, 2**31, 2**32-1])

    def test_non_wire_inputs_retain_previous_conversion(self):
        cases = ([0, -1, 2**32-1], [0, 2**32, 2**63],
                 [0., 2.5e9, -3.5e9, float('nan'), float('inf')],
                 ['0', '-1', '123'], [[0, 1], [2, 3]],
                 np.array([0, 2**63, 2**64-1], dtype=np.uint64))
        with np.errstate(invalid='ignore', over='ignore'):
            for values in cases:
                with self.subTest(values=values):
                    self.assert_same({'rx0_i': values, 'rx0_q': values})

    def test_platform_with_non_32_bit_unsigned_int_uses_fallback(self):
        from unittest.mock import patch
        class WideBuffer:
            itemsize = 8
        with patch('device._integer_buffer', return_value=WideBuffer()):
            self.assert_same({'rx0_i': [1, 2**31], 'rx0_q': [3, 2**32-1]})


if __name__ == '__main__':
    unittest.main()
