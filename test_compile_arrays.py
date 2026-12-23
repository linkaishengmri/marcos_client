"""Compare the array compiler against the retained original implementation."""
import contextlib
import io
import unittest
import warnings
from unittest.mock import patch
import numpy as np
import marcompile as mc


class ArrayCompilerTest(unittest.TestCase):
    def compile(self, sequence, enabled, mode=1, board='ocra1_5761', trigger=0, capture=False,
                initial=None, latency=None, safe=False):
        if initial is None:
            initial = np.zeros(mc.MARGA_BUFS, np.uint16)
            initial[0] = 0x100  # divider zero: 26-cycle minimum gradient interval
        if latency is None:
            latency = np.zeros(mc.MARGA_BUFS, np.uint16)
            latency[1:3] = 3
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(mc, 'USE_ARRAY_COMPILER', enabled))
            stack.enter_context(patch.object(mc, 'USE_BDATA_FAST', mode))
            stack.enter_context(patch.object(mc, 'grad_board', board))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if capture:
                stack.enter_context(patch.object(mc, 'bdata_fast', side_effect=lambda a,*_: np.array(a, dtype=np.int64)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result = np.asarray(mc.dict2bin(sequence, initial, latency, trigger, ocra1_safe=safe))
            return result, [(type(w.message), str(w.message)) for w in caught]

    def payload(self, n, board, seed=42):
        rng = np.random.default_rng(seed)
        time = np.arange(n, dtype=np.int64)*1000+2000
        sd = {k: (time.copy(), rng.integers(0, 65536, n, dtype=np.uint32))
              for k in ('tx0_i', 'tx0_q', 'tx1_i', 'tx1_q')}
        prefix = 'fhdo_' if board == 'gpa-fhdo' else 'ocra1_'
        for i, axis in enumerate(('vx', 'vy', 'vz', 'vz2')):
            sd[prefix+axis] = (time + (i*100 if board == 'gpa-fhdo' else 0),
                               rng.integers(0, 65536, n, dtype=np.uint32))
        sd['rx0_en'] = (time+150, rng.integers(0, 2, n, dtype=np.uint32))
        sd['lo0_freq'] = (time+200, rng.integers(0, 2**31, n, dtype=np.uint32))
        sd['vib_reg'] = (time+250, rng.integers(0, 2**32, n, dtype=np.uint32))
        return sd

    def compare(self, sd, **options):
        a, wa = self.compile(sd, False, **options)
        b, wb = self.compile(sd, True, **options)
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(wa, wb)

    def test_words_all_gradient_boards_modes_and_triggers(self):
        for board in ('ocra1', 'ocra1_5761', 'gpa-fhdo'):
            for mode in (1, 3):
                for trigger in (0, -1, 150):
                    with self.subTest(board=board, mode=mode, trigger=trigger):
                        self.compare(self.payload(1500, board), board=board, mode=mode, trigger=trigger)

    def test_large_hardware_uint16_latencies_use_array_path(self):
        # grad_board.bin_config returns uint16 latencies in real Device runs.
        # Byte parity alone would also pass if every input silently fell back.
        with patch.object(mc, 'cl2bin', side_effect=AssertionError('unexpected legacy fallback')):
            actual, _ = self.compile(self.payload(1500, 'ocra1_5761'), True)
        self.assertGreater(actual.size, 20000)

    def test_legacy_modes_and_small_inputs(self):
        for mode in (0, 1, 3):
            for size in (1, 8, 80):
                self.compare(self.payload(size, 'ocra1'), board='ocra1', mode=mode)
        self.compare(self.payload(1500, 'ocra1'), board='ocra1', mode=2)
        # Preserve the pre-existing debug-mode failure on the small path too.
        for enabled in (False, True):
            with self.assertRaises(UnboundLocalError):
                self.compile(self.payload(1, 'ocra1'), enabled, mode=2, board='ocra1')

    def test_stable_ties_and_unsorted_channels(self):
        # Capture final events: conflicting duplicate updates are intentionally
        # rejected by the unchanged instruction generator, but ordering matters.
        for seed in range(8):
            sd = self.payload(1500, 'ocra1_5761', seed)
            for key, (times, values) in list(sd.items()):
                times[10:14] = times[9]
                order = np.random.default_rng(seed).permutation(len(times))
                sd[key] = times[order], values[order]
            self.compare(sd, capture=True)

    def test_spi_warning_falls_back_without_changing_diagnostics(self):
        sd = self.payload(1500, 'ocra1')
        times, values = sd['ocra1_vx']
        times[1] = times[0]+1
        self.compare(sd, board='ocra1', capture=True)

    def test_float_time_fallback_and_threshold(self):
        for n in (20000, 20001):
            times = np.arange(n, dtype=np.int64)*20+2000
            self.compare({'tx0_i': (times, np.arange(n, dtype=np.uint32))})
        self.compare({'tx0_i': (times.astype(float)+.25, np.arange(n, dtype=np.uint32))})

    def test_nonzero_initial_state_and_noncontiguous_readonly_inputs(self):
        rng = np.random.default_rng(813)
        initial = rng.integers(0,65536,mc.MARGA_BUFS,dtype=np.uint16)
        initial[0] = 0x100
        latency = np.arange(mc.MARGA_BUFS,dtype=np.uint16)*2
        for board in ('ocra1','ocra1_5761','gpa-fhdo'):
            sd = self.payload(3000,board)
            for key,(times,values) in sd.items():
                times,values = times[::2],values[::2]
                times.flags.writeable = values.flags.writeable = False
                sd[key] = times,values
            before = {k:(t.tobytes(),v.tobytes()) for k,(t,v) in sd.items()}
            self.compare(sd,board=board,initial=initial,latency=latency)
            self.assertEqual(before,{k:(t.tobytes(),v.tobytes()) for k,(t,v) in sd.items()})

    def test_safe_ocra_deduplication_keeps_fast_path_and_input_bytes(self):
        sd = self.payload(3000, 'ocra1_5761')
        for key, (times, values) in sd.items():
            if key.startswith('ocra1_'):
                values[1::3] = values[:-1:3]
            times.flags.writeable = values.flags.writeable = False
        before = {k: (t.tobytes(), v.tobytes()) for k, (t, v) in sd.items()}
        expected, warnings_before = self.compile(sd, False, safe=True)
        with patch.object(mc, 'cl2bin', side_effect=AssertionError('unexpected legacy fallback')):
            actual, warnings_after = self.compile(sd, True, safe=True)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(warnings_after, warnings_before)
        self.assertEqual(before, {k: (t.tobytes(), v.tobytes()) for k, (t, v) in sd.items()})

    def test_safe_ocra_spi_boundaries_keep_words_and_exact_errors(self):
        initial = np.zeros(mc.MARGA_BUFS, np.uint16)
        initial[0] = 0x100 | (15 << 2)
        filler = (np.arange(21000, dtype=np.int64) * 40 + 100000,
                  np.arange(21000, dtype=np.uint32))
        for count, advance in ((1, 0), (2, 1), (3, 3), (4, 5)):
            for allowed in (False, True):
                with self.subTest(count=count, allowed=allowed):
                    next_time = 10000 + 389 + advance - (not allowed)
                    sd = {'tx0_i': filler,
                          'ocra1_vx': (np.array([10000, next_time]), np.array([10, 20], np.uint32))}
                    for axis in ('y', 'z', 'z2')[:count-1]:
                        sd['ocra1_v'+axis] = (np.array([next_time]), np.array([30], np.uint32))
                    if allowed:
                        expected, _ = self.compile(sd, False, initial=initial, safe=True)
                        with patch.object(mc, 'cl2bin', side_effect=AssertionError('unexpected legacy fallback')):
                            actual, _ = self.compile(sd, True, initial=initial, safe=True)
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                    else:
                        errors = []
                        for enabled in (False, True):
                            with self.assertRaisesRegex(ValueError, 'OCRA1') as caught:
                                self.compile(sd, enabled, initial=initial, safe=True)
                            errors.append(str(caught.exception))
                        self.assertEqual(*errors)

    def test_safe_ocra_first_zero_time_and_conflicting_dac_codes(self):
        sd = self.payload(1500, 'ocra1_5761')
        for key, (times, values) in sd.items():
            if key.startswith('ocra1_'):
                times[0] = 0
        self.compare(sd, safe=True, capture=True, latency=np.zeros(mc.MARGA_BUFS, np.int32))
        sd['ocra1_vx'][0][1] = 0
        sd['ocra1_vx'][1][1] = sd['ocra1_vx'][1][0] ^ 1
        for enabled in (False, True):
            with self.assertRaisesRegex(ValueError, 'Conflicting OCRA1 DAC values'):
                self.compile(sd, enabled, safe=True)

    def test_q_gate_shares_buffer_without_changing_other_bits(self):
        initial = np.zeros(mc.MARGA_BUFS, np.uint16)
        initial[mc.GATES_LEDS] = 0x8020  # Stale Q high must not survive initialization.
        times = np.array([3000, 4000], dtype=np.int64)
        sd = {k: (times, np.array([1, 0])) for k in
              ('tx_gate', 'rx_gate', 'trig_out', 'rxgain_write', 'rxgain_sel')}
        sd['leds'] = (times, np.array([0x55, 0xAA]))
        sd['q_gate'] = (times + 100, np.array([1, 0]))
        # Both the short and the accelerated long-sequence paths.
        for fast in (False, True):
            if fast:
                sd['rx0_en'] = (np.arange(20500) * 20 + 5000, np.arange(20500) & 1)
            words, _ = self.compile(sd, fast, initial=initial, trigger=-1)
            gate_words = words[(words >> 24) == (0x80 | mc.GATES_LEDS)] & 0xFFFF
            np.testing.assert_array_equal(gate_words, [0x8000, 0x551F, 0x553F, 0xAA20, 0xAA00])
        self.assertEqual(initial[mc.GATES_LEDS], 0x8020)

    def test_reject_invalid_or_unclosed_q_gate(self):
        for times, values in [([100, 200], [0, 1]), ([100, 100], [1, 0]),
                              ([100, 200], [2, 0]), ([100], [1, 0])]:
            with self.assertRaisesRegex(ValueError, 'q_gate'):
                self.compile({'q_gate': (np.array(times), np.array(values))}, True)

    def test_fast_compiler_matches_legacy_cl2bin_for_trigger_waits(self):
        times = np.arange(20500, dtype=np.int64) * 20 + 2000
        sd = {'rx0_en': (times, (np.arange(20500) & 1).astype(np.uint32))}
        for trigger, expected_word in ((0, None), (-1, mc.insta(mc.ITRIGFOREVER, 0)), (150, mc.insta(mc.ITRIG, 150))):
            legacy, _ = self.compile(sd, False, mode=0, trigger=trigger)
            legacy_u32 = np.asarray(legacy, dtype=np.uint32)
            for enabled in (False, True):
                for mode in (1, 3):
                    with self.subTest(trigger=trigger, enabled=enabled, mode=mode):
                        actual, _ = self.compile(sd, enabled, mode=mode, trigger=trigger)
                        self.assertEqual(actual.dtype, np.uint32)
                        self.assertEqual(actual.tobytes(), legacy_u32.tobytes())
                        if expected_word is not None:
                            self.assertEqual(int(actual[mc.MARGA_BUFS]), int(expected_word))
        for enabled in (False, True):
            with self.assertRaises(AssertionError):
                self.compile(sd, enabled, mode=1, trigger=mc.COUNTER_MAX + 1)


if __name__ == '__main__':
    unittest.main()
