#!/usr/bin/env python3
# Basic CSV -> machine code compiler for marga

import numpy as np
import logging
import warnings
from marmachine import *

try:
    from local_config import grad_board
except ModuleNotFoundError:
    grad_board = "gpa-fhdo"

# USE_BDATA_FAST mode:
# 0: keep original marcompile; 1: use bdata_fast to generate instruction events with tick;
# 2: ompare the results diff based on mode 1; 3: use bdata_fast without tick
USE_BDATA_FAST = 1
USE_ARRAY_COMPILER = True

from bdata_fast import  bdata_fast
import time, datetime
_last_tick = None  
def now_str():
    return datetime.datetime.now().isoformat(sep=' ', timespec='milliseconds')

def tick(tag):
    if USE_BDATA_FAST != 0 and USE_BDATA_FAST != 3:
        global _last_tick
        t = time.perf_counter()
        if _last_tick is None:
            print(f"[{now_str()}] {tag} START")
        else:
            dt = t - _last_tick
            print(f"[{now_str()}] {tag} +{dt:.6f}s")
        _last_tick = t


grad_data_bufs = (1, 2)
Q_GATE_MASK = 1 << 5
Q_GATE_COLUMN = 43  # Append after the vibration channels to preserve existing indices.

max_removed_instructions = 1000


def debug_print(*args, **kwargs):
    # print(*args, **kwargs)
    pass


def col2buf(col_idx, value):
    """Returns a tuple of (buffer indices), (values), (value masks)
    Value masks specify which bits are actually relevant on the output.
    Can accept arrays of values."""
    if col_idx in (1, 2, 3, 4):  # TX
        buf_idx = (col_idx + 4,)  # TX0_I, TX0_Q, TX1_I, TX1_Q
        val = (value,)
        mask = (0xFFFF,)
    elif col_idx in (5, 6, 7, 8, 9, 10, 11, 12):  # grad
        # Only encode value and channel into words here.  Precise
        # timing and broadcast logic will be handled at the next stage
        if grad_board == "gpa-fhdo":
            if col_idx in (9, 10, 11, 12):
                raise RuntimeError(
                    "GPA-FHDO is selected, but you are trying to control OCRA1"
                )
            grad_chan = col_idx - 5
            val_full = value | 0x80000 | (grad_chan << 16) | (grad_chan << 25)
        elif grad_board == "ocra1":
            if col_idx in (5, 6, 7, 8):
                raise RuntimeError(
                    "OCRA1 is selected, but you are trying to control GPA-FHDO"
                )
            grad_chan = col_idx - 9
            # always broadcast by default
            val_full = value << 2 | 0x00100000 | (grad_chan << 25) | 0x01000000
        elif grad_board == "ocra1_5761":
            if col_idx in (5, 6, 7, 8):
                raise RuntimeError(
                    "OCRA1 is selected, but you are trying to control GPA-FHDO"
                )
            grad_chan = col_idx - 9
            # always broadcast by default
            val_full = value | 0x00030000 | (grad_chan << 25) | 0x01000000
        else:
            raise ValueError("Unknown grad board")

        buf_idx = 2, 1  # GRAD_MSB, GRAD_LSB
        val = val_full >> 16, val_full & 0xFFFF
        mask = 0xFFFF, 0xFFFF
    elif col_idx in (13, 14):  # RX rate
        buf_idx = (col_idx - 10,)  # RX0_RATE, RX1_RATE
        val = (value,)
        mask = (0xFFFF,)
    elif col_idx in (15, 16):  # RX rate valid
        buf_idx = (16,)  # RX_CTRL
        bit_idx = col_idx - 15
        val = (value << (4 + bit_idx),)
        mask = (0x1 << (4 + bit_idx),)
    elif col_idx in (17, 18):  # RX resets, active low
        buf_idx = (16,)  # RX_CTRL
        bit_idx = col_idx - 17
        val = (value << (6 + bit_idx),)
        mask = (0x1 << (6 + bit_idx),)
    elif col_idx in (19, 20):  # RX resets, active low
        buf_idx = (16,)  # RX_CTRL
        bit_idx = col_idx - 19
        val = (value << (8 + bit_idx),)
        mask = (0x1 << (8 + bit_idx),)
    elif col_idx in (21, 22, 23):  # TX/RX gates, external trig
        buf_idx = (15,)  # GATES_LEDS
        bit_idx = col_idx - 21
        val = (value << bit_idx,)
        mask = (0x1 << bit_idx,)
    elif col_idx == 24:  # LEDs
        buf_idx = (15,)  # GATES_LEDS
        val = (value << 8,)
        mask = (0xFF00,)
    elif col_idx in (25, 26, 27):  # LO freqs
        lo_lsb_buf = 9 + 2 * (col_idx - 25)  # 9, 11 or 13
        # buf_idx = (lo_lsb_buf, lo_lsb_buf + 1, DDS[0,1,2]_PHASE_LSB, DDS[0,1,2]_PHASE_MSB
        buf_idx = (
            lo_lsb_buf,
            lo_lsb_buf + 1,
        )
        val = value & 0xFFFF, value >> 16
        mask = 0xFFFF, 0x7FFF
    elif col_idx in (28, 29, 30):  # LO phase reset
        lo_msb_buf = 10 + 2 * (col_idx - 28)  # DDS[0,1,2]_PHASE_MSB
        buf_idx = (lo_msb_buf,)
        val = (value << 15,)
        mask = (0x8000,)
    elif col_idx in (31, 32):  # LO source for RX demodulation
        buf_idx = (16,)  # RX_CTRL
        bit_idx = (col_idx - 31) * 2
        val = (value << bit_idx,)
        mask = (0x0003 << bit_idx,)
    elif col_idx in (33, 34):  # RX gain control
        buf_idx = (15,)
        bit_idx = col_idx - 33 + 3
        val = (value << bit_idx,)
        mask = (0x1 << bit_idx,)
    elif col_idx == 35:  # RX gain register
        buf_idx = (16,)
        val = (value << 10,)
        mask = (0xFC00,)
    elif col_idx == 36:  # vibration registers
        buf_idx = (17, 18)  # vib_reg
        val = (value >> 16, value & 0xFFFF)
        mask = (0xFFFF, 0xFFFF)
    elif col_idx in (37, 38, 39, 40, 41, 42): # vibration gates
        buf_idx = (19, )
        bit_idx = col_idx - 37 + 10
        val = (value << bit_idx,)
        mask = (0x1 << bit_idx,)
    elif col_idx == Q_GATE_COLUMN:
        buf_idx = (GATES_LEDS,)
        val = (value * Q_GATE_MASK,)
        mask = (Q_GATE_MASK,)
    return np.uint16(buf_idx), np.uint16(val), np.uint16(mask)


def _q_gate_initial_state(initial_bufs):
    # Each program writes all initial buffers before waiting for a trigger.
    if initial_bufs[GATES_LEDS] & Q_GATE_MASK:
        initial_bufs = initial_bufs.copy()
        initial_bufs[GATES_LEDS] &= 0xffff ^ Q_GATE_MASK
    return initial_bufs


def validate_q_gate(times, values):
    times, values = np.asarray(times), np.asarray(values)
    if times.ndim != 1 or times.shape != values.shape or not np.all((values == 0) | (values == 1)):
        raise ValueError("q_gate requires matching time and binary value arrays")
    if not np.all(np.isfinite(times)) or np.any(times[1:] <= times[:-1]):
        raise ValueError("q_gate times must be finite and strictly increasing")
    # FINISH does not clear the FPGA output latch.
    if values.size and values[-1] != 0:
        raise ValueError("q_gate must return to zero before the sequence ends")


def csv2bin(
    path,
    quick_start=False,
    initial_bufs=np.zeros(MARGA_BUFS, dtype=np.uint16),
    latencies=np.zeros(MARGA_BUFS, dtype=np.int32),
    trig_wait_time=0,
):
    """initial_bufs: starting state of output buffers, to track with instructions

    quick_start: strip out the initial RAM-writing dead time if the CSV was generated by the simulator or similar

    latencies: inherent buffer latencies to take into
    account. Latencies are primarily relevant to the gradients, but
    can be adjusted to suit various other external hardware effects
    like slow RF amps, very long cables etc

    trig_wait_time: nonzero values create a trigger instruction with an adjustable wait time in cycles.
    """

    # Input: CSV column, starting from 0 for tx0 i and ending with either 27 for
    # leds if 0.2-formatted CSV or 33 for third local-oscillator reset if
    # 0.3-formatted CSV
    #
    # Output: corresponding MaRGA buffer index or indices to change

    data = np.loadtxt(path, skiprows=1, delimiter=",", comments="#").astype(np.uint32)
    with open(path, "r") as csvf:
        cols = csvf.readline().strip().split(",")[1:]

    if cols[-1] != " csv_version_0.3":
        if cols[-1] == " csv_version_0.2":
            logging.info(f"csv2bin for {path}: '{cols[-1]}' is older CSV format")
        else:
            warnings.warn(f"csv2bin: '{cols[-1]}' unknown CSV format")

    if quick_start:
        # remove dead time in the beginning taken up by simulated memory writes, if the input CSV is generated from the simulator
        # data[1:, 0] = data[1:, 0] - data[1, 0] + latencies.max()
        data[1:, 0] = data[1:, 0] - data[1, 0] + 10

    initial_bufs = _q_gate_initial_state(initial_bufs)
    if data.shape[1] > Q_GATE_COLUMN:
        validate_q_gate(data[:, 0], data[:, Q_GATE_COLUMN])

    # Boolean: compare data offset by one row in time
    data_diff = data[:-1, 1:] != data[1:, 1:]

    changelist = []
    changelist_grad = []

    for k, dd in enumerate(data_diff):
        clocktime = data[k + 1, 0]
        dw = np.where(dd)[0]  # indices where data changed
        for col_idx, value in zip(dw + 1, data[k + 1][dw + 1]):
            buf_idces, vals, masks = col2buf(col_idx, value)
            for bi, v, m in zip(buf_idces, vals, masks):
                change = clocktime - latencies[bi], bi, v, m
                if bi in grad_data_bufs:
                    changelist_grad.append(change)
                else:
                    changelist.append(change)

    return cl2bin(changelist, changelist_grad, initial_bufs, trig_wait_time)


def _deduplicate_ocra1_events(times, values):
    """Remove repeated DAC codes from a complete axis, retaining its endpoints.

    Work on a temporary view: a later append can insert a different value
    between two currently equal codes, making the latter a required restore.
    """
    times, values = np.asarray(times), np.asarray(values)
    if len(times) < 2:
        return times, values
    if np.any(times[1:] <= times[:-1]):
        order = np.argsort(times, kind="stable")
        times, values = times[order], values[order]
        same_time = times[1:] == times[:-1]
        if np.any(same_time & (values[1:] != values[:-1])):
            raise ValueError("Conflicting OCRA1 DAC values on one axis at the same time")
        unique = np.r_[True, ~same_time]
        times, values = times[unique], values[unique]
    keep = np.r_[True, values[1:] != values[:-1]]
    keep[-1] = True  # The final event also anchors sequence duration.
    return times[keep], values[keep]


def dict2bin(
    sd,
    initial_bufs=np.zeros(MARGA_BUFS, dtype=np.uint16),
    latencies=np.zeros(MARGA_BUFS, dtype=np.int32),
    trig_wait_time=0,
    *,
    ocra1_safe=False,
):
    """sd: sequence dictionary, consisting of something in the form of:

     {'tx0_i': ( np.array([100, 102, 304, 506]), np.array([1, 200, 65535, 20000]) ),
      'fhdo_vx': ( np.array([3000, 4500, 5900, 7000]), np.array([1, 2, 55555, 33333]) ),
      'fhdo_vy': ( np.array([10000, 12000, 14000, 16000]), np.array([1, 2, 55555, 33333]) ) }

    etc. Same binary format as in the CSV file.

    ocra1_safe: for OCRA1_5761 DAC samples, omit repeated codes after all
    additions and reject updates that overlap the shared SPI busy interval.

    latencies: inherent buffer latencies to take into
    account. Latencies are primarily relevant to the gradients, but
    can be adjusted to suit various other external hardware effects
    like slow RF amps, very long cables etc

    trig_wait_time: nonzero values create a trigger instruction with an adjustable wait time in cycles.
    """

    initial_bufs = _q_gate_initial_state(initial_bufs)
    if 'q_gate' in sd:
        validate_q_gate(*sd['q_gate'])

    col_arr = ['clock cycles', 'tx0_i', 'tx0_q', 'tx1_i', 'tx1_q', 'fhdo_vx', 'fhdo_vy', 'fhdo_vz', 'fhdo_vz2',
               'ocra1_vx', 'ocra1_vy', 'ocra1_vz', 'ocra1_vz2', 'rx0_rate', 'rx1_rate',
               'rx0_rate_valid', 'rx1_rate_valid', 'rx0_rst_n', 'rx1_rst_n', 'rx0_en', 'rx1_en',
               'tx_gate', 'rx_gate', 'trig_out', 'leds',
               'lo0_freq', 'lo1_freq', 'lo2_freq', 'lo0_rst', 'lo1_rst', 'lo2_rst',
                # TODO: these two rows aren't yet in the CSV and thus aren't tested by test_marga_model.py
               'rx0_lo', 'rx1_lo', 
               # rx gain control
               'rxgain_write', 'rxgain_sel', 'rxgain_reg',
               # vibration reference reg and gates
               'vib_reg', 'vib_pinc_high_valid', 'vib_poff_high_valid', 'vib_pinc_valid', 'vib_poff_valid', 'vib_amp_valid', 'vib_rst',
               'q_gate',
               ]

    # Both compiler paths consume the same complete, quantized DAC streams.
    # Never deduplicate the caller's arrays in place: later appends may need
    # an event which is redundant in the current sequence.
    ocra1_safe = ocra1_safe and grad_board == "ocra1_5761"
    if ocra1_safe:
        sd = {key: (_deduplicate_ocra1_events(*values)
                    if key in ("ocra1_vx", "ocra1_vy", "ocra1_vz", "ocra1_vz2")
                    else values) for key, values in sd.items()}

    if USE_ARRAY_COMPILER and USE_BDATA_FAST in (1, 3):
        from compile_arrays import ordered_events
        events = ordered_events(sd, col_arr, col2buf, initial_bufs, latencies, grad_board,
                                ocra1_safe=ocra1_safe)
        if events is not None:
            tick("dict2bin.array_changelist_ready")
            result = bdata_fast(events, initial_bufs, MARGA_BUFS, COUNTER_MAX, trig_wait_time)
            tick("dict2bin.array_instruction_generation")
            print("Generated {:d} changelist".format(len(events)))
            return result

    changelist = []
    changelist_grad = []
    tick("dict2bin.start_changelist_and_gard_generation")
    for k, vals in sd.items(): # iterate over dictionary keys
        col_idx = col_arr.index(k)
        changelist_grad_local = []
        buf_idces, values, masks = col2buf(col_idx, vals[1]) # single element or array of values
        t_corr = vals[0] - latencies[buf_idces[0]]
        for bi, vv, m in zip(buf_idces, values, masks):
            for t, v in zip(t_corr, vv):
                change = t, bi, v, m
                if bi in grad_data_bufs:
                    changelist_grad_local.append(change)
                else:
                    changelist.append(change)

        # needed to keep coupled LSB/MSB pairs together in case
        # multiple events occur on different channels simultaneously
        if len(changelist_grad_local) != 0:
            changelist_grad_local.sort(key=lambda change: change[0])
            changelist_grad += changelist_grad_local
    # tick("dict2bin.end_changelist_and_gard_generation")
    return cl2bin(changelist, changelist_grad, initial_bufs, trig_wait_time,
                  ocra1_safe=ocra1_safe)


def cl2bin(
    changelist,
    changelist_grad,
    initial_bufs=np.zeros(MARGA_BUFS, dtype=np.uint16),
    trig_wait_time=0,
    *,
    ocra1_safe=False,
):
    """Central compilation function. Accepts two changelists:

    changelist : for all the direct-buffer outputs (TX, most configurable
    parameters, etc)

    changelist_grad : for the outputs used to control hardware with non-trivial internal timing behaviour
    (currently only the gradient boards)

    initial_bufs: non-default initial values to program the buffers to

    trig_wait_time: nonzero values will add a trigger instruction at the start
    of execution, with an adjustable trigger wait (number of clock cycles to
    wait for a trigger event before giving up and proceeding as if
    triggered). Value must be 24-bit (i.e. < 16,777,215, or ~100ms) for the
    trigger-timeout mode. NOTE: the number has a small offset; if a nonzero
    value is used (e.g. 1) the actual number of cycles before a trigger event
    will be registered and execution will proceed is around 4-5. If a negative
    number is used, then the trigger instruction will block forever until a
    trigger is received.
    """

    # Process the grad changelist, depending on what GPA is being used etc
    # Sort in pairs of changes, because otherwise channels can get mixed up
    changelist_grad_paired = [
        [k, m] for k, m in zip(changelist_grad[::2], changelist_grad[1::2])
    ]
    sortfn = lambda change: change[0]
    # changelist_grad.sort(key=sortfn) # sort by time
    sortfn_paired = lambda change: change[0][0]
    changelist_grad_paired.sort(key=sortfn_paired)  # sort by time
    changelist_grad = [
        k for sl in changelist_grad_paired for k in sl
    ]  # https://stackabuse.com/python-how-to-flatten-list-of-lists/
    # tick("cl2bin.end_grad_changelist_sorting")
    t_last = [None, None] if ocra1_safe else [0, 0]  # [LSB, MSB]
    spi_div = (initial_bufs[0] & 0xFC) >> 2
    # 24 serial bits plus input pipeline and return to IDLE (ocra1_iface.sv).
    spi_interval = 24 * (int(spi_div) + 1) + 5
    group_time = previous_broadcast = None
    group_axis = previous_axis = None
    changelist_grad_shifted = []
    num_chgs = [0, 0]  # [LSB, MSB]
    grad_vals = [initial_bufs[1], initial_bufs[2]]  # [LSB, MSB] current output data
    grad_vals_old = [0, 0]  # [LSB, MSB] previous output data

    for c in changelist_grad:
        t = c[0]
        debug_print("t: ", t, " t_last: ", t_last, "num_chgs: ", num_chgs, " c: ", c)
        idx = c[1] - 1  # 0 for LSB, 1 for MSB
        msb = idx == 1
        data = c[2]
        # if data == grad_vals[idx]: # no actual change to buffer output
        #     continue # skip this change
        # else:
        #     grad_vals_old[idx] = grad_vals[idx]
        #     grad_vals[idx] = data # update the last known buffer value

        if t == t_last[idx]:
            num_chgs[idx] += 1
            # assume the changes in changelist_grad are paired with LSBs/MSBs matching each other's grad channels stored sequentially,
            # and that for each event, the MSB update is first
            if grad_board == "ocra1" or grad_board == "ocra1_5761":  # simultaneous with another grad update
                if msb:
                    # MSB buffer and not the first grad event on this timestep
                    if num_chgs[1]:
                        # turn broadcast off if this isn't the first grad event on this timestep
                        data = data & ~np.uint16(0x0100)
                        # return LSB back to old values, since this one is now done in the past
                        # revert the last known buffer values
                        grad_vals[:] = grad_vals_old
                # else:
                #     if data == grad_vals[idx]: # no actual change to buffer output compared to earlier LSB at this timestep
                #         continue # skip this change

                # move non-broadcast events back in time, so that synchronisation will be done in ocra1_iface core
                changelist_grad_shifted.append((c[0] - num_chgs[idx], c[1], data, c[3]))
                num_chgs[idx] += 1
            elif grad_board == "gpa-fhdo":
                # don't do anything; currently will cause an error
                # later since multiple events can't happen at the same
                # time for GPA-FHDO
                changelist_grad_shifted.append(c)
        else:
            if not ocra1_safe and t - t_last[idx] < 24 * (1 + spi_div) + 2:
                warnings.warn(
                    "Gradient updates are too frequent for selected SPI divider. Missed samples are likely!",
                    MarGradWarning,
                )

            # if data == grad_vals[idx]: # no actual change to buffer output
            #     continue # skip this change

            t_last[idx] = t
            grad_vals[idx] = data  # update the last known buffer value
            changelist_grad_shifted.append(c)
            num_chgs = [0, 0]

        if ocra1_safe and msb:
            axis = ("X", "Y", "Z", "Z2")[(int(data) >> 9) & 3]
            if t != group_time:
                previous_broadcast, previous_axis = group_time, group_axis
                group_time, group_axis = t, axis
            # Check the actual preload time, including t-1/t-3/t-5 for
            # simultaneous axes, against the preceding group's broadcast.
            actual_time = changelist_grad_shifted[-1][0]
            if previous_broadcast is not None and actual_time - previous_broadcast < spi_interval:
                raise ValueError(
                    f"OCRA1 gradient updates too close: {previous_axis} broadcast at "
                    f"{previous_broadcast} -> {axis} write at {actual_time} FPGA cycles; "
                    f"gap {actual_time - previous_broadcast}, required {spi_interval} "
                    f"cycles (SPI divider {spi_div})."
                )

    changelist += changelist_grad_shifted
    changelist.sort(key=sortfn)  # sort by time

    # Track removed instruction events, but only warn when the number exceeds a minimum
    removed_instruction_warnings = []
    if USE_BDATA_FAST and len(changelist) > 20000:
        _ = bdata_fast(changelist[:1], initial_bufs, MARGA_BUFS, COUNTER_MAX, trig_wait_time) # run once to compile and cache the function
        tick("cl2bin.bdata_[fast_compile]")
        bdata_fast_results = bdata_fast(changelist, initial_bufs, MARGA_BUFS, COUNTER_MAX, trig_wait_time) # run once to compile and cache the function
        tick("cl2bin.end_bdata_[fast]_instruction_generation")
        print("Generated {:d} changelist".format(len(changelist))) 
        if USE_BDATA_FAST == 1 or USE_BDATA_FAST == 3:
            return bdata_fast_results
    # Process and combine the change list into discrete sets of operations at each time, i.e. an output list
    def cl2ol(changelist):
        current_bufs = initial_bufs.copy()
        current_time = changelist[0][0]
        unique_times = []
        unique_changes = []
        change_masks = np.zeros(MARGA_BUFS, dtype=np.uint16)
        changed = np.zeros(MARGA_BUFS, dtype=bool)

        def close_timestep(time):
            ch_idces = np.where(changed)[0]
            # buf_time_offsets = np.zeros(MARGA_BUFS, dtype=int32)
            buf_time_offsets = 0
            unique_changes.append(
                [time, ch_idces, current_bufs[ch_idces], buf_time_offsets]
            )
            change_masks[:] = np.zeros(MARGA_BUFS, dtype=np.uint16)
            changed[:] = np.zeros(MARGA_BUFS, dtype=bool)

        for time, buf, val, mask in changelist:
            if time != current_time:
                close_timestep(current_time)
                current_time = time
            buf_diff = (current_bufs[buf] ^ val) & mask
            assert (
                buf_diff & change_masks[buf] == 0
            ), "Tried to set a buffer to two values at once"
            if buf_diff == 0:
                if buf not in (1, 2):
                    # gradient buffers will have unneeded instructions
                    # all the time, so not worth warning the user for
                    # those
                    removed_instruction_warnings.append(
                        "Instruction at tick {:d}, buffer {:d}, value 0x{:04x}, mask 0x{:04x} will have no effect. Skipping...".format(
                            time, buf, val, mask
                        )
                    )
                continue

            val_masked = val & mask
            old_val_unmasked = current_bufs[buf] & ~mask
            new_val = old_val_unmasked | val_masked
            change_masks[buf] |= mask
            current_bufs[buf] = new_val
            changed[buf] = True

        close_timestep(current_time)
        return unique_changes

    changes = cl2ol(changelist)

    # warn about all the removed instructions if there are more than a maximum number
    # if len(removed_instruction_warnings) > max_removed_instructions:
    #     for riw in removed_instruction_warnings:
    #         warnings.warn(riw, MarRemovedInstructionWarning)
    #     warnings.warn(
    #         f"NOTE: Fewer than {max_removed_instructions} removed-instruction warnings will not be printed -- keep this in mind when searching for the root cause."
    #     )

    # Process time offsets
    for ch, ch_prev in zip(reversed(changes[1:]), reversed(changes[:-1])):
        # does the current timestep need to output more data than can
        # fit into the time gap since the previous timestep?
        timestep = np.int32(ch[0] - ch_prev[0])
        timediff = np.int32(ch[1].size - timestep)
        # if timestep < ch[1].size: # not enough time

        if timediff > 0:
            ch_prev[0] -= timediff  # move prev. event into the past
            ch_prev[3] = timediff  # make prev. event's buffers output in its future

    # convert to differential timesteps
    last_time = 0
    for ch in changes:
        ch0 = ch[0]
        ch[0] = ch0 - last_time
        last_time = ch0

    # Interpretation of each element of changes list:
    # [time when all instructions for this change will have completed,
    #  buffers that need to be changed,
    #  values to set the buffers to,
    #  the delay until the buffers will output their values]

    ### Write out instructions

    # Write out initial buffer values
    bdata = []
    addr = 0
    states = initial_bufs
    # set initial buffer values in reversed order, so that grad board is enabled
    # last of all (to avoid spurious initial transfer)
    for k, ib in enumerate(reversed(initial_bufs)):
        bdata.append(instb(MARGA_BUFS - 1 - k, k, ib))

    # for nonzero trigger waits, create a trigger instruction
    if trig_wait_time < 0:
        bdata.append(insta(ITRIGFOREVER, 0))
    elif trig_wait_time > 0:
        bdata.append(insta(ITRIG, trig_wait_time))

    last_buf_time_left = np.zeros(MARGA_BUFS, dtype=np.int32)
    buf_time_left = np.zeros(MARGA_BUFS, dtype=np.int32)
    # buf_empty_time = np.zeros(MARGA_BUFS, dtype=np.int32)
    debug_print("changes:")
    for k in changes:
        debug_print(k)

    for event in changes:
        b_instrs = event[1].size
        dtime = event[0]

        # soak up any extra time which is in excess of what the instructions need to execute synchronously
        excess_dtime = dtime - b_instrs
        excess_dtime_tmp = excess_dtime
        while excess_dtime_tmp > 2:  # delay of 3 or more cycles needed
            # delay for the time instruction
            wait_time = min(excess_dtime_tmp, COUNTER_MAX + 3)
            bdata.append(insta(IWAIT, wait_time - 3))
            excess_dtime_tmp -= wait_time
            debug_print("i wait ", wait_time - 3)
        if excess_dtime_tmp:  # final delay of 1 or 2 cycles
            for k in range(dtime - b_instrs):
                debug_print("i nop")
                bdata.append(insta(INOP, 0))

        # time left after delays from nops or waits
        # dtime_eff could be increased later with a more advanced
        # compiler, to make the buffers bear more of the internal
        # delays
        # dtime_eff = b_instrs

        # count down the times until each channel buffer will be empty
        buf_time_left -= excess_dtime
        buf_time_left[buf_time_left < 0] = 0
        this_time_offset = event[3]
        debug_print(
            f"--- dtime {dtime:2d}, this_time_offset: {this_time_offset:2d}, b_instrs: {b_instrs:2d}, lbtl: ",
            last_buf_time_left[5:9],
        )
        for m, (ind, dat) in enumerate(zip(event[1], event[2])):
            execution_delay = b_instrs - m - 1  # + time - 2
            btli = buf_time_left[ind]
            buf_empty = btli <= m
            # buffer empty for this instruction; need an appropriate delay only for sync
            # (check against m since with successive cycles, remaining buffers will empty out)
            if buf_empty:
                extra_delay = execution_delay + this_time_offset
                buf_time_left[ind] = this_time_offset + b_instrs
            else:
                # buffer already not empty on this cycle
                extra_delay = this_time_offset - btli + b_instrs - 1
                buf_time_left[ind] += extra_delay + 1

            debug_print(
                "bti={:d} btli={:d} m={:d} empty={:d} edel={:d} instb i {:d} del {:d} dat {:d}".format(
                    buf_time_left[ind],
                    btli,
                    m,
                    buf_empty,
                    execution_delay,
                    ind,
                    extra_delay,
                    dat,
                )
            )
            bdata.append(instb(ind, extra_delay, dat))

        buf_time_left -= b_instrs  # take into account execution time of this timestep

    # Finish sequence
    bdata.append(insta(IFINISH, 0))
    tick("cl2bin.end_bdata_[normal]_instruction_generation")
    if USE_BDATA_FAST == 2:
        diff = np.flatnonzero(bdata != bdata_fast_results)
        print(len(diff), "differences at indices:", diff)   
    return bdata


CIC_SLOWEST_RATE_NEAREST_POW2 = 1 << np.ceil(np.log2(CIC_SLOWEST_RATE)).astype(int)


def cic_words(rate, set_cic_shift=False):
    # Calculate the data words to transfer to the CIC for a given rate

    # FLoating-point calculation
    assert np.all(
        (CIC_FASTEST_RATE <= rate) & (rate <= CIC_SLOWEST_RATE)
    ), "RX rate outside valid range"
    gain_factor_log2 = CIC_STAGES * np.log2(CIC_SLOWEST_RATE_NEAREST_POW2 / rate)
    gain_shift = np.int32(gain_factor_log2)  # rounded down
    a = (1 << CIC_RATE_DATAWIDTH) | gain_shift
    b = (0 << CIC_RATE_DATAWIDTH) | rate
    excess_factor = 2 ** (gain_factor_log2 - gain_shift)
    # b = (2 << rate_datawidth) | int(factor_excess * (1 << (rate_datawidth - 1)) ) # TODO: tell Benjamin about assumed 1 - i.e. save a bit for multiplicand by assuming it's between 1 and 2

    if set_cic_shift:
        return (a, b), excess_factor
    else:
        return (b,), excess_factor


if __name__ == "__main__":
    csv2bin("/tmp/marga.csv")
