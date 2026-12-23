#!/usr/bin/env python3
#
# Basic toolbox for server operations; wraps up a lot of stuff to avoid the need for hardcoding on the user's side.

import socket, time, warnings
from array import array as _integer_buffer
import numpy as np
import matplotlib.pyplot as plt

import local_config as lc
import grad_board as gb
import server_comms as sc
import marcompile as mc
from acquisition import AcquisitionAborted


def _rx_integer_array(values):
    """Build uint32 wire samples without NumPy's general list conversion.

    array('I') owns a native-endian C integer buffer; frombuffer keeps it alive.
    Signed/oversized values, non-integer lists and NumPy inputs retain the old
    conversion path, including its shapes, dtype inference and error behavior.
    """
    if isinstance(values, (list, tuple)):
        try:
            words = _integer_buffer('I', values)
        except (OverflowError, TypeError, ValueError):
            pass
        else:
            if words.itemsize == 4:
                return np.frombuffer(words, dtype=np.uint32)
    return np.array(values)


class Device:
    """Wrapper class for managing a hardware interface to an SDRLab
    ip_address: IP address of SDRLab

    port: port of SDRLab

    fpga_clk_freq_MHz: SDRLab's clock frequency

    grad_board: gradient board of SDRLab; either "ocra1", "gpa-fhdo" or "none". ## TODO enable NONE functionality for grad_board

    lo_freq: local oscillator frequencies, MHz: either single float,
    iterable of two or iterable of three values. Control three
    independent LOs. At least a single float must be supplied.
    If supplying 2 or 3 values, must also specify the rx_lo.

    rx_t: RF RX sampling time/s in microseconds; single float or tuple
    of two.

    rx_lo: RX local oscillator sources (integers): 0 - 2 correspond to
    the three LO NCOs, 3 is DC. Single integer or tuple of two.  By
    default will use local oscillator 0 for both RX channels, unless
    otherwise specified.

    Note: TX0 and TX1 will always be assigned to NCOs 0 and 1. NCO 2
    is for free adjustment of the RX frequency relative to the TX.

    csv_file: path to a CSV execution file, which will be
    compiled with marcompile.py . If this is not supplied, the
    sequence bytecode should be supplied manually using
    define_sequence() before run() is called.

    OPTIONAL PARAMETERS - ONLY ALTER IF YOU KNOW WHAT YOU'RE DOING

    grad_max_update_rate: used to calculate the frequency to run the
    gradient SPI interface at - must be high enough to support your
    maximum gradient sample rate but not so high that you experience
    communication issues. Leave this alone unless you know what you're
    doing.

    print_infos: print debugging messages from server to stdout

    assert_errors: errors returned from the server will be treated as
    exceptions by the class, halting the program

    init_gpa: initialise the GPA during the construction of this class
    """

    def __init__(
        self,
        ip_address=lc.ip_address,  # by default imported from local_config, but can be overriden if desired
        port=lc.port,  # by default imported from local_config, but can be overriden if desired
        fpga_clk_freq_MHz=lc.fpga_clk_freq_MHz,
        grad_board=lc.grad_board,
        lo_freq=1,  # MHz
        rx_t=3.125,  # us; multiples of 1/122.88, such as 3.125, are exact, others will be rounded to the nearest multiple of the 122.88 MHz clock
        seq_dict=None,  # provide upon construction rather than using add_flodict() later
        seq_csv=None,  # provide upon construction rather than using add_flodict() later
        rx_lo=0,  # which of internal NCO local oscillators (LOs), out of 0, 1, 2, to use for each channel
        grad_max_update_rate=0.2,  # MSPS, across all channels in parallel, best-effort
        grad_latency=0,  # us, delay inherent in gradient board + external hardware (positive values are corrected for by shifting the gradient update events back in time)
        gpa_fhdo_offset_time=0,  # when GPA-FHDO is used, offset the Y, Z and Z2 gradient times by 1x, 2x and 3x this value to emulate 'simultaneous' updates
        print_infos=True,  # show server info messages
        assert_errors=True,  # halt on server errors
        init_gpa=False,  # initialise the GPA (will reset its outputs when the Device object is created)
        initial_wait=None,  # initial pause before experiment begins - required to configure the LOs and RX rate; must be at least a few us. Is suitably set based on grad_max_update_rate by default.
        auto_leds=True,  # automatically scan the LED pattern from 0 to 255 as the sequence runs (set to off if you wish to manually control the LEDs)
        mimo_master=False,  # if MIMO master, add a trigger pulse to trig_out channel
        trig_output_time=0, # usec, when should the master's trig_out pulse occur
        slave_trig_latency=6.079,  # usec, how much to delay MIMO master events after the trigger is sent to slaves. Only used for MIMO masters, MIMO slaves or standalone devices unaffected. Device, trigger method and cable-specific.
        trig_timeout=0,  # if MIMO slave or externally-triggered master, nonzero values will add a wait-for-trigger instruction to the start of the sequence, with a timeout in microseconds. Positive values must be below 136533 (0.13sec), which is the current limit of marga. Negative values will lead to an infinite wait (i.e. never timing out, blocking forever until a trigger arrives.)
        prev_socket=None,  # previously-opened socket, if want to maintain status, running a simulation, etc
        fix_cic_scale=True,  # scale the RX data precisely based on the rate being used; otherwise a 2x variation possible in data amplitude based on rate
        set_cic_shift=False,  # program the CIC internal bit shift to maintain the gain within a factor of 2 independent of rate; required if the open-source CIC is used in the design
        allow_user_init_cfg=True,  # allow user-defined alteration of marga configuration set by init, namely RX rate, LO properties etc; see the compile() method for details
        halt_and_reset=False,  # upon connecting to the server, halt any existing sequences that may be running
        flush_old_rx=False,  # when debugging or developing new code, you may accidentally fill up the RX FIFOs - they will not automatically be cleared in case there is important data inside. Setting this true will always read them out and clear them before running a sequence. More advanced manual code can read RX from existing sequences.
        rx_gain={3:0}, # set the RX gain in percent, a dictionary for each channel 
        ena_vib_setting=0, # enable the vibration settings. Only when ena_vib_setting is 1 or 2, the following vibration parameters will be used
        vib_freqency=1, # Hz, the frequency of the vibration of the DDS, it determines pinc reg. Effective only when ena_vib_setting is 1
        vib_phase=0.0, # deg, phase of the vibration of the DDS, it determines poff reg. Effective only when ena_vib_setting is 2
        vib_amplitude=0.0, # Hz, amplitude of the vibration of the DDS, it determines amp reg. Effective only when ena_vib_setting is 2
    ):
        self._ip_address = ip_address
        self._port = port
        self._fpga_clk_freq_MHz = fpga_clk_freq_MHz
        self._grad_board = grad_board

        # create socket early so that destructor works
        self._close_socket = True
        if prev_socket is None:
            self._s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._s.connect((ip_address, port))
        else:
            self._s = prev_socket
            self._close_socket = False  # do not close previous socket

        self.set_lo_freq(lo_freq)

        if not hasattr(rx_t, "__len__"):
            rx_t = rx_t, rx_t  # extend to 2 elements

        # TODO: enable variable rates during a single TR
        self._rx_divs = np.round(np.array(rx_t) * fpga_clk_freq_MHz).astype(np.uint32)
        self._rx_ts = self._rx_divs / fpga_clk_freq_MHz

        if not hasattr(rx_lo, "__len__"):
            rx_lo = rx_lo, rx_lo  # extend to 2 elements
        self._rx_lo = rx_lo

        assert grad_board in ("ocra1", "gpa-fhdo", "ocra1_5761"), "Unknown gradient board!"
        if grad_board == "ocra1":
            gradb_class = gb.OCRA1
            self._gpa_fhdo_offset_time = 0
        elif grad_board == "ocra1_5761":
            gradb_class = gb.OCRA1_5761
            self._gpa_fhdo_offset_time = 0
        else:
            gradb_class = gb.GPAFHDO
            self._gpa_fhdo_offset_time = gpa_fhdo_offset_time
        self.gradb = gradb_class(self.server_command, grad_max_update_rate)
        self._grad_latency = grad_latency

        if initial_wait is None:
            # auto-set the initial wait to be long enough for initial gradient configuration to finish, plus 1us for miscellaneous startup
            self._initial_wait = 1 + 1 / grad_max_update_rate

        self._auto_leds = auto_leds

        self._mimo_master = mimo_master
        # Gain-bus ownership must survive disable_mimo_sync(). MimoDevices
        # also assigns it to board 0 when starting directly with a single board.
        self._rx_gain_control = mimo_master
        if self._mimo_master:
            self._trig_output_time = trig_output_time
            self._slave_trig_latency = slave_trig_latency
        else:
            self._trig_output_time = 0
            self._slave_trig_latency = 0

        if trig_timeout < 0:
            self._trig_wait_time = np.int32(-1)
        else:
            self._trig_wait_time = np.round(trig_timeout * fpga_clk_freq_MHz).astype(np.uint32)

        self._rx_gain = rx_gain
        assert (seq_csv is None) or (
            seq_dict is None
        ), "Cannot supply both a sequence dictionary and a CSV file."
        self._csv = None
        self._seq = None
        if seq_dict is not None:
            self.add_flodict(seq_dict)
        elif seq_csv is not None:
            self._csv = seq_csv  # None unless a CSV was supplied

        self._print_infos = print_infos
        self._assert_errors = assert_errors

        if init_gpa:
            self.gradb.init_hw()

        if halt_and_reset:
            halted = sc.command({"halt_and_reset": 0}, self._s)[0][4]["halt_and_reset"]
            assert (
                halted
            ), "Could not halt the execution of an existing sequence. Please file a bug report."

        self._fix_cic_scale = fix_cic_scale
        self._set_cic_shift = set_cic_shift
        self._flush_old_rx = flush_old_rx
        self._allow_user_init_cfg = allow_user_init_cfg
        self._ena_vib_setting = ena_vib_setting
        self._vib_freqency = vib_freqency
        self._vib_phase = vib_phase
        self._vib_amplitude = vib_amplitude

    def __del__(self):
        if self._close_socket:
            self._s.close()

    def server_command(self, server_dict):
        return sc.command(server_dict, self._s, self._print_infos, self._assert_errors)

    def get_rx_ts(self):
        return self._rx_ts

    def set_lo_freq(self, lo_freq):
        # lo_freq: either a single floating-point value, or an iterable of up to three values for each marga NCO

        # extend lo_freq to 3 elements
        if not hasattr(lo_freq, "__len__"):
            lo_freq = lo_freq, lo_freq, lo_freq  # extend to 3 elements
        elif len(lo_freq) < 3:
            lo_freq = lo_freq[0], lo_freq[1], lo_freq[0]  # extend from 2 to 3 elements

        # calculate real LO freqs -- TODO: print for debugging
        self._dds_phase_steps = np.round(
            2**31 / self._fpga_clk_freq_MHz * np.array(lo_freq)
        ).astype(np.uint32)
        self._lo_freqs = self._dds_phase_steps * self._fpga_clk_freq_MHz / (2**31)

        # force recompilation -- TODO: could just modify the instructions setting the LO
        self._seq_compiled = False

    def flo2int(self, seq_dict):
        """Convert a floating-point sequence dictionary to an integer binary
        dictionary"""
        intdict = {}

        ## Various functions to handle the conversion
        def times_us(farr):
            """farr: float array, times in us units; [0, inf)"""
            # negative values will get rejected at a later stage
            return np.round(self._fpga_clk_freq_MHz * farr).astype(np.int64)

        # TODO: alter calculation later to use these integer offsets, to avoid floating-point addition
        initial_wait_b = times_us(self._initial_wait)
        grad_latency_b = times_us(self._grad_latency)
        gpa_fhdo_offset_time_b = times_us(self._gpa_fhdo_offset_time)

        # TODO add initial_wait_b to this, so that it doesn't need to occur later
        master_offset_b = times_us(self._trig_output_time + self._slave_trig_latency)

        def tx_real(farr):
            """farr: float array, [-1, 1]"""
            return np.round(32767 * farr).astype(np.uint16)

        def tx_complex(times, farr, tolerance=2e-6):
            """times: float time array, farr: complex float array, [-1-1j, 1+1j]
            tolerance: minimum difference two values need to be considered binary-unique (2e-6 corresponds to ~19 bits)
            -- returns a tuple with repeated elements removed"""
            idata, qdata = farr.real, farr.imag
            unique = lambda k: np.concatenate([[True], np.abs(np.diff(k)) > tolerance])
            # DEBUGGING: use the below lambda instead to avoid stripping repeated values
            # unique = lambda k: np.ones_like(k, dtype=bool)
            idata_u, qdata_u = unique(idata), unique(qdata)
            tbins = (
                times_us(times[idata_u] + self._initial_wait) + master_offset_b,
                times_us(times[qdata_u] + self._initial_wait) + master_offset_b,
            )
            txbins = (tx_real(idata[idata_u]), tx_real(qdata[qdata_u]))
            return tbins, txbins

        for key, (times, vals) in seq_dict.items():
            # each possible dictionary entry returns a tuple (even if one element) for the binary dictionary to send to marcompile
            tbin = None  # will be overwritten later
            if key in ["tx0_i", "tx0_q", "tx1_i", "tx1_q"]:
                valbin = (tx_real(vals),)
                keybin = (key,)
            elif key in ["tx0", "tx1"]:
                tbin, valbin = tx_complex(times, vals)
                keybin = key + "_i", key + "_q"
            elif key in [
                "grad_vx",
                "grad_vy",
                "grad_vz",
                "grad_vz2",
                "fhdo_vx",
                "fhdo_vy",
                "fhdo_vz",
                "fhdo_vz2",
                "ocra1_vx",
                "ocra1_vy",
                "ocra1_vz",
                "ocra1_vz2",
            ]:
                # marcompile will figure out whether the key matches the selected grad board
                keyb, channel = self.gradb.key_convert(key)
                keybin = (keyb,)  # tuple
                valbin = (self.gradb.float2bin(vals, channel),)

                # hack to de-synchronise GPA-FHDO outputs, to give the
                # user the illusion of being able to output on several
                # channels in parallel
                if self._gpa_fhdo_offset_time:
                    # TODO the floating-point additions here are unfavourable, should pre-calculate per-channel offsets!
                    tbin = (times_us(times + self.initial_wait) + channel * gpa_fhdo_offset_time_b - grad_latency_b + master_offset_b,)
                else:
                    # compensate latency
                    tbin = (times_us(times + self._initial_wait) - grad_latency_b + master_offset_b,) # + initial_wait_b - grad_latency_b,)

            elif key in ["rx0_rate", "rx1_rate"]:
                keybin = (key,)
                valbin = (vals.astype(np.uint16),)
            elif key in [
                "rx0_rate_valid",
                "rx1_rate_valid",
                "rx0_rst_n",
                "rx1_rst_n",
                "rx0_en",
                "rx1_en",
                "tx_gate",
                "rx_gate",
                "trig_out",
            ]:
                keybin = (key,)
                # binary-valued data
                valbin = (vals.astype(np.int32),)
                for vb in valbin:
                    assert np.all(
                        (0 <= vb) & (vb <= 1)
                    ), "Binary columns must be [0,1] or [False, True] valued"
            elif key == "q_gate":
                times = np.asarray(times, dtype=float)
                values = np.asarray(vals)
                mc.validate_q_gate(times, values)
                # Drop redundant highs before matching each pulse to its falling edge.
                keep = np.ones(len(times), dtype=bool)
                keep[1:] = (values[1:] == 0) | (values[:-1] == 0)
                times, values = times[keep], values[keep]
                ticks = times_us(times + self._initial_wait) + master_offset_b
                rises = np.flatnonzero(values)
                falls = rises + 1
                # Independent rounding at half ticks can stretch a pulse by one
                # clock. Keep the RF edge and never round the duration upwards.
                span = times[falls] - times[rises]
                limit = np.floor((span + np.spacing(times[falls])) * self._fpga_clk_freq_MHz)
                ticks[falls] = np.minimum(ticks[falls], ticks[rises] + limit.astype(np.int64))
                short = rises[ticks[falls] <= ticks[rises]]
                keep = np.ones(len(times), dtype=bool)
                keep[short] = keep[short + 1] = False
                keybin = (key,)
                tbin = (ticks[keep],)
                valbin = (values[keep].astype(np.int32),)
            elif key in ["leds"]:
                keybin = (key,)
                valbin = (vals.astype(np.int32),)
            elif key in ["lo0_freq", "lo1_freq", "lo2_freq"]:
                keybin = (key,)
                valbin = (
                    np.round(2**31 / self._fpga_clk_freq_MHz * vals).astype(np.uint32),
                )
            elif key in ['lo0_freq_offset', 'lo1_freq_offset', 'lo2_freq_offset']:
                lo_index = int(key[2])  
                if np.issubdtype(vals.dtype, np.floating) or np.issubdtype(vals.dtype, np.integer):
                    valbin = (
                        np.round(2**31 / self._fpga_clk_freq_MHz * (vals + self._lo_freqs[lo_index])).astype(np.uint32),
                    )
                    keybin = (key[:8],)  # 'lo0_freq'
                else:
                    raise TypeError(f"The lo_freq_offset value must be float or int, got {vals.dtype}")
            elif key in ['lo0_rst', 'lo1_rst', 'lo2_rst']:
                keybin = (key,)
                valbin = (vals.astype(np.int32),)
            elif key in ['rxgain_sel', 'rxgain_write']:
                keybin = (key,)
                # binary-valued data
                valbin = (vals.astype(np.int32),)
                for vb in valbin:
                    assert np.all(
                        (0 <= vb) & (vb <= 1)
                    ), "Binary columns must be [0,1] or [False, True] valued"
                tbin = (times_us(times + self._initial_wait) + 0,)
            elif key in ['rxgain_reg']:
                keybin = (key,)
                valbin = (
                    np.round(vals).astype(np.uint32),
                )
                tbin = (times_us(times + self._initial_wait) + 0,)
            elif key in ['vib_pinc_valid', 'vib_poff_valid', 'vib_rst', 'vib_amp_valid', 'vib_pinc_high_valid', 'vib_poff_high_valid']:
                keybin = (key,)
                # binary-valued data
                valbin = (vals.astype(np.int32),)
                for vb in valbin:
                    assert np.all(
                        (0 <= vb) & (vb <= 1)
                    ), "Binary columns must be [0,1] or [False, True] valued"
                tbin = (times_us(times + self._initial_wait) - grad_latency_b + master_offset_b,)
            elif key in ['vib_reg']:
                keybin = (key,)
                valbin = (
                    np.round(vals).astype(np.uint32),
                )
                tbin = (times_us(times + self._initial_wait) - grad_latency_b + master_offset_b,)
            else:
                warnings.warn("Unknown marga experiment dictionary key: " + key)
                continue

            # default tbin
            if tbin is None:
                tbin = (times_us(times + self._initial_wait) + master_offset_b,)

            for t, k, v in zip(tbin, keybin, valbin):
                intdict[k] = (t, v)

        return intdict

    def add_intdict(self, seq_intdict, append=True):
        """Add an integer-format dictionary to the sequence, or replace the old (time, value) tuples with new ones"""
        if self._seq is None:
            self._seq = {}

        for name, sb in seq_intdict.items():
            if name in self._seq.keys() and append:
                a, b = self._seq[name]
                self._seq[name] = (np.append(a, sb[0]), np.append(b, sb[1]))
            else:
                self._seq[name] = sb

    def add_flodict(self, flodict, append=True):
        """Add a floating-point dictionary to the sequence"""
        assert (
            self._csv is None
        ), "Cannot replace the dictionary for an Device class created from a CSV"
        self.add_intdict(self.flo2int(flodict), append)
        self._seq_compiled = False

    def disable_mimo_sync(self):
        """Restore direct-run timing when no slave board is participating.

        Master waveform times are offset while floating-point events are added.
        If a configured multi-board system later turns out to use only board 0,
        remove that offset before compilation and suppress the trigger pulse.
        """
        if not self._mimo_master:
            return
        if self._seq_compiled:
            raise RuntimeError(
                "Cannot disable MIMO synchronisation after the sequence was compiled"
            )

        offset = int(round(
            (self._trig_output_time + self._slave_trig_latency)
            * self._fpga_clk_freq_MHz
        ))
        # RX-gain control is deliberately not shifted in flo2int().
        unshifted_keys = {"rxgain_sel", "rxgain_write", "rxgain_reg"}
        if self._seq is not None and offset:
            for key, (times, values) in tuple(self._seq.items()):
                if key not in unshifted_keys:
                    self._seq[key] = (times - offset, values)

        self._mimo_master = False
        self._trig_output_time = 0
        self._slave_trig_latency = 0
        self._seq_compiled = False

    def compile(self):
        """Convert either dictionary or CSV file into machine code, with
        extra machine code at the start to ensure the system is initialised to
        the correct state.

        Initially, configure the RX rates and set the LEDs.
        Remainder of the sequence will be as programmed.
        """

        # RX and LO configuration
        tstart = 50  # cycles before doing anything
        rx_wait = 50  # cycles to run RX before setting rate, then later resetting again
        vib_setting_wait = 40
        initial_cfg = {  # 'rx0_rst_n': ( np.array([tstart, tstart + 2*rx_wait]), np.array([1, 0]) ),
            # 'rx1_rst_n': ( np.array([tstart, tstart + 2*rx_wait]), np.array([1, 0]) ),
            "rx0_rst_n": (np.array([tstart]), np.array([1])),
            "rx1_rst_n": (np.array([tstart]), np.array([1])),
            "lo0_freq": (np.array([tstart]), np.array([self._dds_phase_steps[0]])),
            "lo1_freq": (np.array([tstart]), np.array([self._dds_phase_steps[1]])),
            "lo2_freq": (np.array([tstart]), np.array([self._dds_phase_steps[2]])),
            "lo0_rst": (np.array([tstart, tstart + 1]), np.array([1, 0])),
            "lo1_rst": (np.array([tstart, tstart + 1]), np.array([1, 0])),
            "lo2_rst": (np.array([tstart, tstart + 1]), np.array([1, 0])),
            "rxgain_sel": (np.array([tstart, tstart + 1]), np.array([0])),
            "rxgain_write": (np.array([tstart, tstart + 1]), np.array([0])),
            "rxgain_reg": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_reg": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_pinc_valid": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_pinc_high_valid": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_poff_valid": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_poff_high_valid": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_amp_valid": (np.array([tstart, tstart + 1]), np.array([0])),
            "vib_rst": (np.array([tstart, tstart + 1]), np.array([0])),
        }

        # Set CIC decimation rate and internal shift, if necessary, and calculate CIC scale correction
        rx0_words, self._rx0_cic_factor = mc.cic_words(
            self._rx_divs[0], self._set_cic_shift
        )
        rx1_words, self._rx1_cic_factor = mc.cic_words(
            self._rx_divs[1], self._set_cic_shift
        )
        if not self._fix_cic_scale:  # clear the correction factor
            self._rx0_cic_factor = 1
            self._rx1_cic_factor = 1
        rx0r_st = tstart + rx_wait
        wds = len(rx0_words)
        ar0 = np.arange(wds, dtype=int)
        ar1 = np.arange(wds + 1, dtype=int)
        ow = np.ones(wds + 1, dtype=int)
        ow[-1] = 0

        initial_cfg.update(
            {
                "rx0_rate": (tstart + rx_wait + ar0, np.array(rx0_words)),
                "rx1_rate": (tstart + rx_wait + ar0, np.array(rx1_words)),
                "rx0_rate_valid": (tstart + rx_wait + ar1, ow),
                "rx1_rate_valid": (tstart + rx_wait + ar1, ow),
            }
        )

        # LO source configuration (only set non-default values if necessary)
        if self._rx_lo[0] != 0:
            initial_cfg.update(
                {"rx0_lo": (np.array([tstart]), np.array([self._rx_lo[0]]))}
            )
        if self._rx_lo[1] != 0:
            initial_cfg.update(
                {"rx1_lo": (np.array([tstart]), np.array([self._rx_lo[1]]))}
            )
        # vibration reference configuration
        vib_time_base = tstart + vib_setting_wait
        if self._ena_vib_setting == 1: # reset vib dds and set the pinc reg
            vib_dict = vib_set_pinc(vib_time_base, self._vib_freqency, 64, self._fpga_clk_freq_MHz)
            self.add_flodict(vib_dict)
        elif self._ena_vib_setting == 2: # set vib phase and amplitude
            vib_dict = vib_set_phase_ampl(vib_time_base, self._vib_phase, self._vib_amplitude, 64, 31, 16, 16, self._fpga_clk_freq_MHz)
            self.add_flodict(vib_dict)

        # Automatic trigger pulse if master
        if self._mimo_master:
            # trigger has to occur before the slave trigger latency is applied
            # to all the regular channels during compilation
            self.add_flodict({'trig_out': (np.array([-self._slave_trig_latency, -self._slave_trig_latency + 1]), np.array([1, 0]))})

        # The primary board programs RX gains even without MIMO triggering.
        # Slave boards must not issue competing writes to the gain bus.
        if self._rx_gain_control:
            time_base = tstart + rx_wait
            rxgain_dict = {
                'rxgain_sel': [[], []],
                'rxgain_write': [[], []],
                'rxgain_reg': [[], []],
            }
            rxgain_dict=build_rxgain_dict(rxgain_dict, self._rx_gain, time_base, append=False, fpga_clk_freq_MHz=self._fpga_clk_freq_MHz)
            self.add_flodict(rxgain_dict)
            
        # Original PKspec reports the master sequence endpoint in seconds,
        # before automatic LED/initialization events are appended.
        ultimate_time = 0
        for times, _values in (self._seq or {}).values():
            if len(times):
                ultimate_time = max(ultimate_time, times[-1])
        self.total_time_in_second = float(ultimate_time / self._fpga_clk_freq_MHz * 1e-6)

        # Automatic LED scan
        if self._auto_leds:
            led_steps = 256
            if ultimate_time < 256:
                led_steps = ultimate_time
            led_times = np.linspace(tstart, ultimate_time + tstart, 256).astype(
                np.int64
            )
            led_vals = np.linspace(1, 256, led_steps).astype(np.uint32)
            initial_cfg.update(
                {"leds": (led_times, led_vals)}
            )  # should overlap with any previous LED settings

        # do not clear relevant dictionary values if user-defined configuration
        # of init parameters at runtime is allowed
        self.add_intdict(initial_cfg, append=self._allow_user_init_cfg)

        mc.grad_board = self._grad_board  # BAD, SETTING GLOBAL VARIABLE - TODO FIX
        if self._csv:  # TODO: handle CSVs in Device class. UNTESTED, SHOULD WORK
            self._machine_code = np.array(
                mc.csv2bin(
                    self._csv,
                    self.gradb.bin_config["initial_bufs"],
                    # TODO: can add extra manipulation here, e.g. add to another array etc
                    self.gradb.bin_config["latencies"],
                    self._trig_wait_time,
                ),
                dtype=np.uint32,
            )
        else:
            self._machine_code = np.array(
                mc.dict2bin(
                    self._seq,
                    self.gradb.bin_config["initial_bufs"],
                    # TODO: can add extra manipulation here, e.g. add to another array etc
                    self.gradb.bin_config["latencies"],
                    self._trig_wait_time,
                    ocra1_safe=self._grad_board == "ocra1_5761",
                ),
                dtype=np.uint32,
            )

        self._seq_compiled = True

    def get_flodict(self, intd=None):
        """Calculate floating-point dictionaries based on the data inside the
        Device class so far -- useful for plotting or testing the sequence"""

        if intd is None:
            if not self._seq_compiled:
                self.compile()

            intd = self._seq

        flodict = {}

        def convert_t(t_bin, y):
            # add a zero event in the beginning, and shift the times to the 'user frame'
            t = (
                np.concatenate(([0], t_bin)) / self._fpga_clk_freq_MHz
                - self._initial_wait
            )
            # add a zero value in the beginning of outputs
            y2 = np.concatenate(([0], y))
            return t, y2

        # Convert TX channels
        for txl in ["tx0_i", "tx0_q", "tx1_i", "tx1_q"]:
            try:
                t_bin, tx_bin = intd[txl]
                t, tx = convert_t(t_bin, tx_bin.astype(np.int16) / 32768)
                flodict[txl] = (t, tx)
            except KeyError:
                continue

        # Convert gradient channels
        for gradl in self.gradb.keys():
            try:
                t_bin, grad_bin = intd[gradl]
                t, grad = convert_t(t_bin, self.gradb.bin2float(grad_bin))
                flodict[gradl] = (t, grad)
            except KeyError:
                continue

        # Convert RX enable channels
        for rxl in ["rx0_en", "rx1_en"]:
            try:
                t_bin, rx = intd[rxl]
                t, rx = convert_t(t_bin, rx)
                flodict[rxl] = (t, rx)
            except KeyError:
                continue

        # Convert digital outputs
        for iol in ["tx_gate", "rx_gate", "q_gate", "trig_out", "leds"]:
            try:
                t_bin, io = intd[iol]
                t, io = convert_t(t_bin, io)
                if iol == "leds":
                    io = io.astype(np.uint8).astype(float) / 256
                flodict[iol] = (t, io)
            except KeyError:
                continue

        return flodict

    def plot_sequence(self, axes=None):
        """axes: 4-element tuple of axes upon which the TX, gradients, RX and digital I/O plots will be drawn.
        If not provided, plot_sequence() will create its own."""
        if axes is None:
            _, axes = plt.subplots(4, 1, figsize=(12, 8), sharex="col")

        (txs, grads, rxs, ios) = axes

        fd = self.get_flodict()

        # Plot TX channels
        for txl in ["tx0_i", "tx0_q", "tx1_i", "tx1_q"]:
            try:
                txs.step(*fd[txl], where="post", label=txl)
            except KeyError:
                continue

        # Plot gradient channels
        for gradl in self.gradb.keys():
            try:
                grads.step(*fd[gradl], where="post", label=gradl)
            except KeyError:
                continue

        # Plot RX enable channels
        for rxl in ["rx0_en", "rx1_en"]:
            try:
                rxs.step(*fd[rxl], where="post", label=rxl)
            except KeyError:
                continue

        # Plot digital outputs
        for iol in ["tx_gate", "rx_gate", "q_gate", "trig_out", "leds"]:
            try:
                ios.step(*fd[iol], where="post", label=iol)
            except KeyError:
                continue

        for ax in axes:
            ax.legend()
            ax.grid(True)

        ios.set_xlabel(r"time ($\mu$s)")
        return fd

    def _decode_run_seq_rxd(self, rxd):
        """Convert a raw ``run_seq`` reply map into complex IQ arrays per channel."""
        rxd_iq = {}

        # (1 << 24) just for the int->float conversion to be reasonable - exact value doesn't matter for now
        rx0_norm_factor = self._rx0_cic_factor / (1 << 24)
        rx1_norm_factor = self._rx0_cic_factor / (1 << 24)

        # MessagePack RX arrays contain uint32 sample values. Construct their
        # typed buffer directly, retaining the existing int32 wrap and float/IQ
        # arithmetic. This changes no server messages or sample values.
        try:
            rxd_iq["rx0"] = rx0_norm_factor * (
                _rx_integer_array(rxd["rx0_i"]).astype(np.int32).astype(float)
                + 1j * _rx_integer_array(rxd["rx0_q"]).astype(np.int32).astype(float)
            )
        except (KeyError, TypeError):
            pass

        try:
            rxd_iq["rx1"] = rx1_norm_factor * (
                _rx_integer_array(rxd["rx1_i"]).astype(np.int32).astype(float)
                + 1j * _rx_integer_array(rxd["rx1_q"]).astype(np.int32).astype(float)
            )
        except (KeyError, TypeError):
            pass

        return rxd_iq

    def prepare(self):
        """Compile the current sequence without sending anything to hardware."""
        if not self._seq_compiled:
            _t0 = time.perf_counter()
            self.compile()
            print(f"[timing] device.run: compile {time.perf_counter() - _t0:.6f} s")

    def run(
        self,
        report_armed=False,
        on_armed=None,
        on_started=None,
        rearm=False,
        send_context=None,
        acquisition_id=None,
    ):
        """compile the TX and grad data, send everything over.
        Returns the resultant data.

        ``report_armed`` opts a trigger-waiting slave into the server's
        intermediate ``armed`` reply.  ``on_armed`` is called only after the
        server has observed the FPGA in ``TRIG_FOREVER``.  ``rearm`` explicitly
        releases the server's emergency-stop latch immediately before this
        scan; legacy direct calls retain the historical raw-binary request.
        """

        self.prepare()

        if not hasattr(self._s, "sendall"):
            print("[timing] device.run: no socket (hardware unavailable), skipping send")
            return {}, {"warning": "no hardware"}

        if self._flush_old_rx:
            rx_data_old, _ = sc.command({"read_rx": 0}, self._s)
            # TODO: do something with RX data previously collected by the server

        if not (report_armed or rearm or on_started is not None):
            rx_data, msgs = sc.command(
                {"run_seq": self._machine_code.tobytes()},
                self._s,
                self._print_infos,
                self._assert_errors,
            )

            rxd = rx_data[4]["run_seq"]
            if isinstance(rxd, dict) and rxd.get("aborted"):
                raise AcquisitionAborted("Server aborted acquisition")
            rxd_iq = self._decode_run_seq_rxd(rxd)
            return rxd_iq, msgs

        run_seq = {
            "data": self._machine_code.tobytes(),
            "rearm": bool(rearm),
            "report_armed": bool(report_armed),
            "grad_board": self._grad_board,
        }
        if acquisition_id is not None:
            run_seq["acquisition_id"] = str(acquisition_id)
        request = {"run_seq": run_seq}
        armed_seen = not report_armed
        replies = sc.send_packet_stream(
            sc.construct_packet(request),
            self._s,
            on_sent=on_started,
            send_context=send_context,
        )
        for reply in replies:
            raw_rxd = reply[4].get("run_seq", {})
            if isinstance(raw_rxd, dict) and raw_rxd.get("aborted"):
                sc.process_reply(reply, self._print_infos, False)
                raise AcquisitionAborted("Server aborted acquisition")

            _, msgs = sc.process_reply(
                reply, self._print_infos, self._assert_errors
            )
            if isinstance(raw_rxd, dict) and raw_rxd.get("armed"):
                if not armed_seen:
                    armed_seen = True
                    if on_armed is not None:
                        on_armed()
                continue

            if not armed_seen:
                raise RuntimeError(
                    "MIMO slave run completed without the required armed event"
                )

            return self._decode_run_seq_rxd(raw_rxd), msgs

        raise ConnectionError("Server closed run_seq before its final reply")

    def run_stream(
        self,
        chunk_points=None,
        rx_channels=None,
        on_started=None,
        send_context=None,
        acquisition_id=None,
        report_armed=False,
        on_armed=None,
    ):
        """Run the sequence and stream RX data back in chunks.

        ``chunk_points`` is the number of raw RX samples (per channel) the server
        should return per message. If ``None``/0 the behaviour matches :meth:`run`
        but is still exposed as a one-shot generator for convenience.

        ``rx_channels`` is an optional list of physical RX channels (0/1) that are
        active for this acquisition; the server uses it to decide when a complete
        chunk is available (all active channels reach ``chunk_points``).

        Yields ``(rxd_iq, msgs, meta)`` per chunk where ``meta`` contains
        ``chunk_index`` and ``final``.
        ``report_armed`` / ``on_armed`` have the same slave handshake semantics
        as :meth:`run`; armed replies are control events, not RX chunks.
        """
        if not self._seq_compiled:
            _t0 = time.perf_counter()
            self.compile()
            print(f"[timing] device.run_stream: compile {time.perf_counter() - _t0:.6f} s")

        if not hasattr(self._s, "sendall"):
            print("[timing] device.run_stream: no socket (hardware unavailable), skipping send")
            return

        if self._flush_old_rx:
            sc.command({"read_rx": 0}, self._s)

        if not chunk_points:
            rxd_iq, msgs = self.run(
                rearm=True,
                report_armed=report_armed,
                on_armed=on_armed,
                on_started=on_started,
                send_context=send_context,
                acquisition_id=acquisition_id,
            )
            yield rxd_iq, msgs, {"chunk_index": 0, "final": True}
            return

        run_seq = {
            "data": self._machine_code.tobytes(),
            "chunk_points": int(chunk_points),
            "rearm": True,
            "report_armed": bool(report_armed),
            "grad_board": self._grad_board,
        }
        if acquisition_id is not None:
            run_seq["acquisition_id"] = str(acquisition_id)
        if rx_channels is not None:
            run_seq["rx_channels"] = [int(c) for c in rx_channels]

        request = {"run_seq": run_seq}
        armed_seen = not report_armed
        for reply in sc.send_packet_stream(
            sc.construct_packet(request),
            self._s,
            on_sent=on_started,
            send_context=send_context,
        ):
            rxd = reply[4]["run_seq"]
            if isinstance(rxd, dict) and rxd.get("aborted"):
                sc.process_reply(reply, self._print_infos, False)
                raise AcquisitionAborted("Server aborted acquisition")
            _, msgs = sc.process_reply(
                reply, self._print_infos, self._assert_errors
            )
            if isinstance(rxd, dict) and rxd.get("armed"):
                if not armed_seen:
                    armed_seen = True
                    if on_armed is not None:
                        on_armed()
                continue
            if not armed_seen:
                raise RuntimeError(
                    "MIMO slave stream received data or completion without the required armed event"
                )
            rxd_iq = self._decode_run_seq_rxd(rxd)
            meta = {
                "chunk_index": rxd.get("chunk_index", 0),
                "final": bool(rxd.get("final", False)),
            }
            yield rxd_iq, msgs, meta
            if meta["final"]:
                return

        # EOF is not a successful scan completion, even when all expected RX
        # samples arrived. The final reply also carries hardware error status.
        raise ConnectionError("Server closed run_seq stream before its final reply")

    def emergency_stop(self, timeout=2.0, acquisition_id=None):
        """Emergency-stop this board using a new, independent connection."""
        with socket.create_connection(
            (self._ip_address, self._port), timeout=timeout
        ) as stop_socket:
            stop_socket.settimeout(timeout)
            payload = {"grad_board": self._grad_board}
            if acquisition_id is not None:
                payload["acquisition_id"] = str(acquisition_id)
            packet = sc.construct_packet(payload, command=sc.emergency_stop_pkt)
            reply = sc.send_packet(packet, stop_socket)
            return sc.validate_emergency_stop_reply(reply)

    def close_server(self, only_if_sim=False):
        ## Either always close server, or only close server if it's a simulation
        if (
            not only_if_sim
            or sc.command({"are_you_real": 0}, self._s)[0][4]["are_you_real"]
            == "simulation"
        ):
            sc.send_packet(
                sc.construct_packet({}, 0, command=sc.close_server_pkt), self._s
            )
    

def vib_set_pinc(time_base, vib_freqency, phase_width=64, fpga_clk_freq_MHz=122.88):
    """
    Calculates and sets the Phase Increment (PINC) value for a VIB NCO.
    This function also asserts a reset signal. (This function is unchanged)

    Args:
        time_base (float): The base time (in microseconds) for this sequence.
        vib_freqency (float): The desired output frequency in Hz.
        phase_width (int): The bit width of the phase accumulator.
        fpga_clk_freq_MHz (float): The FPGA clock frequency in MHz.

    Returns:
        dict: The modified vib_dict.
    """
    vib_dict = {
                'vib_reg': [[], []],
                'vib_pinc_valid': [[], []],
                'vib_pinc_high_valid': [[], []],
                'vib_rst': [[], []],
            }
    # Calculate the clock period in microseconds (since clock is in MHz)
    clk_period_us = 1.0 / fpga_clk_freq_MHz
    
    # --- PINC Calculation ---
    
    # 1. Calculate the FPGA clock frequency in Hz
    fpga_clk_freq_hz = fpga_clk_freq_MHz * 1e6
    
    # 2. Calculate the frequency resolution (Hz per LSB of the phase accumulator)
    # freq_res = (FPGA Clock Frequency) / (2^Phase Width)
    freq_resolution = fpga_clk_freq_hz / (2**phase_width)
    
    # 3. Calculate the PINC register value
    # PINC = (Desired Frequency) / (Frequency Resolution)
    # We round to the nearest integer for the register value
    pinc = int(round(vib_freqency / freq_resolution))
    pinc_high = ((pinc >> 32) & 0xFFFFFFFF)
    pinc_low = (pinc & 0xFFFFFFFF)
    
    # --- Dictionary Population ---
    
    # 'vib_rst': Reset pulse
    # Time: [time_base, time_base + 1*clk]
    # Value: [1 (assert reset), 0 (de-assert reset)]
    vib_dict['vib_rst'][0].extend([time_base, time_base + clk_period_us])
    vib_dict['vib_rst'][1].extend([1, 0])
    
    # 'vib_reg' (for PINC): PINC data
    t_pinc_start = time_base + 2 * clk_period_us
    t_pinc_lowend = time_base + 3 * clk_period_us
    t_pinc_end = time_base + 4 * clk_period_us
    vib_dict['vib_reg'][0].extend([t_pinc_start, t_pinc_lowend, t_pinc_end])
    vib_dict['vib_reg'][1].extend([pinc_low, pinc_high, 0])
    
    # 'vib_pinc_valid': PINC write enable (valid) signal
    vib_dict['vib_pinc_valid'][0].extend([t_pinc_start, t_pinc_lowend])
    vib_dict['vib_pinc_valid'][1].extend([1, 0])
    vib_dict['vib_pinc_high_valid'][0].extend([t_pinc_lowend, t_pinc_end])
    vib_dict['vib_pinc_high_valid'][1].extend([1, 0])
    vib_dict_dst = {
        k: (np.array(v[0]), np.array(v[1])) for k, v in vib_dict.items()
    }
    return vib_dict_dst
    

def vib_set_phase_ampl(time_base, vib_phase_deg, vib_amplitude, phase_width=64, dds012_phase_width=31, amp_width=16, phase_add_width=16, fpga_clk_freq_MHz=122.88):
    """
    Calculates and sets the Phase Offset (POFF) and Amplitude (AMP) values.
    **The amplitude calculation logic has been updated based on your clarification.**

    Args:
        time_base (float): The base time (in microseconds) for this sequence.
        vib_phase_deg (float): The desired phase offset in degrees (0-360).
        vib_amplitude (float): The desired amplitude in Hz.
        phase_width (int): The bit width of the main phase accumulator (used for freq resolution).
        amp_width (int): The bit width of the amplitude register (unsigned, e.g., 16).
        phase_add_width (int): The bit width of the DDS sine output (signed, e.g., 16).
        fpga_clk_freq_MHz (float): The FPGA clock frequency in MHz.

    Returns:
        dict: The modified vib_dict.
    """
    vib_dict = {
                'vib_reg': [[], []],
                'vib_poff_valid': [[], []],
                'vib_poff_high_valid': [[], []],
                'vib_amp_valid': [[], []],
            }

    # Calculate the clock period in microseconds
    clk_period_us = 1.0 / fpga_clk_freq_MHz
    
    # --- POFF (Phase Offset) Calculation ---
    
    # 1. Convert degrees (0-360) to a register value (0 to 2^phase_width)
    poff_float = ((vib_phase_deg + 360) % 360.0) / 360.0 * (2**phase_width)
    
    # 2. Round to the nearest integer
    poff = int(round(poff_float))
    poff_high = ((poff >> 32) & 0xFFFFFFFF)
    poff_low = (poff & 0xFFFFFFFF)
    # --- Dictionary Population (POFF) ---
    
    # 'vib_reg' (for POFF): POFF data
    t_poff_start = time_base
    t_poff_lowend = time_base + clk_period_us
    t_poff_end = time_base + 2 * clk_period_us
    vib_dict['vib_reg'][0].extend([t_poff_start, t_poff_lowend, t_poff_end])
    vib_dict['vib_reg'][1].extend([poff_low, poff_high, 0])
    
    # 'vib_poff_valid': POFF write enable (valid) signal
    vib_dict['vib_poff_valid'][0].extend([t_poff_start, t_poff_lowend])
    vib_dict['vib_poff_valid'][1].extend([1, 0])
    vib_dict['vib_poff_high_valid'][0].extend([t_poff_lowend, t_poff_end])
    vib_dict['vib_poff_high_valid'][1].extend([1, 0])
    # --- Amplitude Calculation (Revised Logic) ---
    
    # 1. Calculate the FPGA clock frequency in Hz
    fpga_clk_freq_hz = fpga_clk_freq_MHz * 1e6
    
    # 2. Calculate the NCO's frequency resolution (Hz per LSB of the phase accumulator)
    freq_resolution = fpga_clk_freq_hz / (2**dds012_phase_width)
    
    # 3. Calculate the maximum positive output value of the signed DDS
    # Excluding the sign bit and the reduction from multiplication right shift in vib_real_trunc_0
    max_dds_output_val = (2**(phase_add_width - 3)) - 1 
    
    # 4. Calculate the maximum amplitude in Hz (unscaled, i.e., at 1.0x gain)
    max_hz_amplitude = freq_resolution * max_dds_output_val
    
    # 5. Calculate the required scaling factor
    # This is the ratio of desired Hz to the maximum possible Hz.
    # We use abs() for safety, as the amp register is unsigned.
    if max_hz_amplitude == 0:
        scaling_factor = 0.0
    else:
        scaling_factor = abs(vib_amplitude) / max_hz_amplitude
    
    if scaling_factor > 1.0:
        scaling_factor = 1.0
        warnings.warn("Vibration amplitude value is too high for the given frequency resolution. Clamping to maximum amplitude:" + str(max_hz_amplitude)+ " Hz")

    # 6. Calculate the amplitude register value.
    # 6. Calculate the amplitude register value.
    # The (e.g., 16-bit) unsigned amp_width register represents this scaling factor.
    # Amp_Reg / (2^amp_width) = scaling_factor
    # So, Amp_Reg = scaling_factor * (2^amp_width)
    amp_reg_val_float = scaling_factor * (2**(amp_width-1))
    
    # 7. Clamp the value to the maximum possible for the unsigned register
    max_amp_reg_val = (2**(amp_width-1)) - 1  
    if amp_reg_val_float > max_amp_reg_val:
        amp_reg_val_float = max_amp_reg_val
    elif amp_reg_val_float < 0:
        amp_reg_val_float = 0
        
    # 8. Round to the nearest integer
    amp_reg_val = int(round(amp_reg_val_float))
    # --- Dictionary Population (Amplitude) ---
    
    # 'vib_reg' (for AMP): Amplitude data
    t_amp_start = time_base + 3 * clk_period_us
    t_amp_end = time_base + 4 * clk_period_us
    vib_dict['vib_reg'][0].extend([t_amp_start, t_amp_end])
    vib_dict['vib_reg'][1].extend([amp_reg_val, 0])
    
    # 'vib_amp_valid': Amplitude write enable (valid) signal
    vib_dict['vib_amp_valid'][0].extend([t_amp_start, t_amp_end])
    vib_dict['vib_amp_valid'][1].extend([1, 0])
    
    # Convert lists back to tuple(np.array, np.array)
    vib_dict_dst = {
        k: (np.array(v[0]), np.array(v[1])) for k, v in vib_dict.items()
    }
    return vib_dict_dst

def build_rxgain_dict(rxgain_dict_src: dict, rx_gain: dict, time_base: float, append: bool = True, fpga_clk_freq_MHz: float = 122.88):
    """
    Build or extend an RX gain control dictionary.

    Parameters
    ----------
    rxgain_dict_src : dict
        Existing RX gain dictionary in the form:
        {
            'rxgain_sel': (np.array(times), np.array(values)),
            'rxgain_write': (...),
            'rxgain_reg': (...)
        }
    rx_gain : dict
        Channel-to-gain mapping, e.g. {0: 50.0, 1: 30.0} where values are percentages.
    time_base : float
        Starting time in microseconds.
    append : bool, optional
        If True, append to rxgain_dict_src; if False, start a new dictionary.
    fpga_clk_freq_MHz : float, optional
        FPGA clock frequency in MHz, used to compute timing steps.

    Returns
    -------
    dict
        Updated RX gain dictionary with the same structure as rxgain_dict_src.
    """

    # Initialize as lists for easier appending
    if append:
        # Convert existing tuple(np.array, np.array) to mutable lists
        rxgain_dict = {
            k: [list(v[0]), list(v[1])] for k, v in rxgain_dict_src.items()
        }
    else:
        # Start from empty lists
        rxgain_dict = {
            'rxgain_sel': [[], []],
            'rxgain_write': [[], []],
            'rxgain_reg': [[], []],
        }

        
    def percent_to_reg(percent: float) -> int:
        """
        Convert output-voltage percentage to a 6-bit RF attenuator code.

        Rules:
        - 6-bit code, LSB = 0.5 dB, range 0.0 ~ 31.5 dB (code 0 ~ 63).
        - percent means Vout/Vin in %, e.g. 100 -> 1.0 (0 dB), 50 -> 0.5 (≈6.02 dB).
        - We quantize to the nearest 0.5 dB and saturate to [0, 63].

        Examples:
        - percent=100 -> 0 dB -> code 0
        - percent=50  -> ~6.02 dB -> quantized 6.0 dB -> code 12
        - percent=0   -> 31.5 dB max -> code 63
        """
        # Saturate edges first
        if percent >= 100.0:
            return 0
        if percent <= 0.0:
            return 63

        # Desired attenuation in dB: A = 20*log10(Vin/Vout) = 20*log10(100/percent)
        att_db = 20.0 * np.log10(100.0 / float(percent))

        # Quantize to nearest 0.5 dB and clamp to 0..63
        code = int(round(att_db / 0.5))
        return max(0, min(63, code))
    
    # Iterate over channels and gains
    for ch, g in rx_gain.items():
        g_reg = percent_to_reg(g)  # Convert percentage gain to register value

        # --- Step 1: Write the register address ---
        rxgain_dict['rxgain_sel'][0].append(time_base)
        rxgain_dict['rxgain_sel'][1].append(1)
        rxgain_dict['rxgain_reg'][0].append(time_base)
        rxgain_dict['rxgain_reg'][1].append(ch)
        time_base += 1 / fpga_clk_freq_MHz

        # --- Step 2: Write the gain value ---
        rxgain_dict['rxgain_sel'][0].append(time_base)
        rxgain_dict['rxgain_sel'][1].append(0)
        rxgain_dict['rxgain_reg'][0].append(time_base)
        rxgain_dict['rxgain_reg'][1].append(g_reg)
        time_base += 1 / fpga_clk_freq_MHz

        # --- Step 3: Enable register write ---
        rxgain_dict['rxgain_write'][0].append(time_base)
        rxgain_dict['rxgain_write'][1].append(1)

        # Wait for write completion
        # Required wait time: (DIV / 122.88 * (16+1) * 2) us
        # Example: DIV=40 → wait ≈ 11.06777 us
        time_base += 12  # microseconds

        # --- Step 4: Disable register write ---
        rxgain_dict['rxgain_write'][0].append(time_base)
        rxgain_dict['rxgain_write'][1].append(0)

    # Convert lists back to tuple(np.array, np.array)
    rxgain_dict_dst = {
        k: (np.array(v[0]), np.array(v[1])) for k, v in rxgain_dict.items()
    }

    return rxgain_dict_dst



def test_rx_scaling(
    lo_freq=0.5,
    rf_amp=0.5,
    rf_steps=True,
    rx_time=50,
    rx_periods=[600],
    rx_padding=20,
    plot_rx=False,
):
    dev = Device(
        lo_freq=lo_freq,
        rx_t=rx_periods[0] / lc.fpga_clk_freq_MHz,
        fix_cic_scale=False,
        set_cic_shift=False,
        allow_user_init_cfg=True,
        flush_old_rx=True,
    )
    tr_t = 0
    tr_period = rx_time + rx_padding
    rx_lengths = []

    def single_pulse_tr(tstart, rx_period=20):
        if rf_steps:
            tx_shape = (
                np.array([0, 0.2, 0.4, 0.6, 0.8, 1, 0.8, 0.6, 0.4, 0.2, 0]) * rf_amp
            )
            tx_times = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]) * (
                rx_time - 2 * rx_padding
            )
        else:
            tx_shape = np.array([1, 0]) * rf_amp
            tx_times = np.array([0, 1]) * (rx_time - 2 * rx_padding)
        tx_seq = (tstart + 5 + rx_padding + tx_times, tx_shape)
        rx_seq = (tstart + 5 + np.array([0, rx_time]), np.array([1, 0]))

        # Rate adjustment
        set_cic_shift = dev._set_cic_shift
        rx_words, _ = mc.cic_words(rx_period, set_cic_shift)
        rx_wait = 100
        rxr_st = tstart + rx_wait
        wds = len(rx_words)
        ar0 = np.arange(wds, dtype=int)
        ar1 = np.arange(wds + 1, dtype=int)
        ow = np.ones(wds + 1, dtype=int)
        ow[-1] = 0
        rate_seq = (tstart + (rx_wait + ar0) / lc.fpga_clk_freq_MHz, np.array(rx_words))
        rate_en_seq = (tstart + (rx_wait + ar1) / lc.fpga_clk_freq_MHz, ow)

        value_dict = {
            "tx0": tx_seq,
            "tx1": tx_seq,
            "rx0_en": rx_seq,
            "rx1_en": rx_seq,
            "rx0_rate": rate_seq,
            "rx1_rate": rate_seq,
            "rx0_rate_valid": rate_en_seq,
            "rx1_rate_valid": rate_en_seq,
        }

        # if rx_period % 2:
        #     value_dict.pop('rx0_rate_valid', None)
        #     value_dict.pop('rx1_rate_valid', None)

        return value_dict

    for rt in rx_periods:
        dev.add_flodict(single_pulse_tr(tr_t, rt))
        tr_t += tr_period
        rx_lengths.append(int(rx_time * lc.fpga_clk_freq_MHz / rt) + 1)

    rxd, msgs = dev.run()
    dev.close_server(True)

    # rx_lengths_a = np.array(rx_lengths)
    # print("RX lengths from calculation: ", rx_lengths)

    pulse_means = []

    if plot_rx:
        rx0_mag = np.abs(rxd["rx0"])
        rx1_mag = np.abs(rxd["rx1"])

        initial_excess = 5  # amount to throw away from the start of each acquisition
        M = 0

        plt.figure(figsize=(12, 6))
        plt.xlabel("RX sample")
        plt.ylabel("RF magnitude")
        for k, l in zip(rx_periods, rx_lengths):
            x = np.arange(M + initial_excess, M + l)
            y = np.array(rx1_mag[M + initial_excess : M + l])

            _, cic_correction = mc.cic_words(k)
            ysc = y * cic_correction

            # avoid off-by-1 errors - bit of a hack
            if len(ysc) != len(x):
                x = x[:-1]

            if True:
                plt.plot(x, ysc)
            M += l
            # pulse_means.append( y[y > 0.5*y.max()].mean() )
            # pulse_means.append( y.mean() )
            pulse_means.append(ysc.max())

        plt.figure(figsize=(8, 7))
        pma = np.array(pulse_means)
        plt.subplot(2, 1, 1)
        plt.plot(rx_periods, pma / pma.mean())
        plt.xlabel("RX decimation")
        plt.ylabel("RX peak amp")
        plt.grid(True)
        # plt.subplot(3,1,2)
        # plt.plot(rx_periods, rx_lengths)
        # plt.legend(['rx samples'])
        # plt.xlabel('RX decimation')
        # plt.grid(True)
        plt.subplot(2, 1, 2)
        _, cic_corrections = mc.cic_words(rx_periods)
        plt.plot(rx_periods, cic_corrections)
        plt.xlabel("RX decimation")
        plt.ylabel("RX CIC correction factor")
        plt.grid(True)
        plt.show()


def test_gpa_calibration():
    dev = Device(init_gpa=True)

    # test calibration on GPA-FHDO capable of driving a full current load
    # if false, just test over a narrow range
    full_current = True

    if full_current:
        dev.gradb.calibrate(
            channels=[0],
            max_current=0.7,
            num_calibration_points=30,
            averages=5,
            settle_time=0.005,
            poly_degree=5,
        )
        dev.gradb.calibrate(
            channels=[0],
            max_current=0.7,
            num_calibration_points=30,
            averages=1,
            test_cal=True,
        )
    else:
        dev.gradb.calibrate(
            channels=[0],
            max_current=0.05,
            num_calibration_points=30,
            averages=5,
            settle_time=0.005,
            poly_degree=2,
        )
        dev.gradb.calibrate(
            channels=[0],
            max_current=0.05,
            num_calibration_points=30,
            averages=1,
            test_cal=True,
        )


def test_lo_change():
    dev = Device(auto_leds=False)
    dev.add_flodict({"tx0": (np.array([1]), np.array([0.5]))})
    dev.compile()
    dev.set_lo_freq(2)
    dev.compile()
    dev.run()
    # dev.close_server(only_if_sim=True)


if __name__ == "__main__":
    print("No tests are run.")
    if False:
        test_rx_scaling(
            lo_freq=0.5,
            rf_amp=1,
            rf_steps=False,
            rx_time=300,
            rx_padding=10,
            # rx_periods = np.ones(10, dtype=int)*30,
            # rx_periods=np.arange(4, 400, 1),
            # rx_periods=np.arange(4, 40, 1),
            rx_periods=np.arange(4, 100, 1),
            # rx_periods=np.arange(10, 400, 1),
            # rx_periods=np.array([5, 10, 20, 50, 100, 200, 500]),
            plot_rx=False,
        )

    if False:
        test_gpa_calibration()

    if False:
        test_lo_change()
