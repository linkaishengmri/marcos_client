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
                initial=None, latency=None):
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
                result = np.asarray(mc.dict2bin(sequence, initial, latency, trigger))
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


if __name__ == '__main__':
    unittest.main()
