"""Array representation of the legacy large-sequence changelist pipeline.

Keep the stable ordering at all three sorts, including repeated timestamps.
The instruction generator is unchanged. Unsupported inputs and SPI warnings
return to the original compiler so its diagnostics and small-program path stay
available. No floating-point arithmetic or fastmath is used here.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _shift_gradients(events, ocra, spi_div, ocra1_safe=False):
    last = np.zeros(2, dtype=np.int64)
    seen = np.zeros(2, dtype=np.bool_)
    counts = np.zeros(2, dtype=np.int64)
    warned = False
    have_group = have_previous = False
    group_time = previous_broadcast = 0
    spi_interval = 24 * (spi_div + 1) + 5
    for i in range(events.shape[0]):
        t = events[i, 0]
        index = events[i, 1] - 1
        if t == last[index] and (not ocra1_safe or seen[index]):
            counts[index] += 1
            if ocra:
                if index == 1 and counts[1]:
                    events[i, 2] &= 0xFEFF
                events[i, 0] = t - counts[index]
                counts[index] += 1
        else:
            if not ocra1_safe and t - last[index] < 24 * (1 + spi_div) + 2:
                warned = True
            last[index] = t
            seen[index] = True
            counts[0] = 0
            counts[1] = 0
        if ocra1_safe and index == 1:
            if not have_group or t != group_time:
                previous_broadcast, have_previous = group_time, have_group
                group_time, have_group = t, True
            if have_previous and events[i, 0] - previous_broadcast < spi_interval:
                # Re-run the untouched legacy path for its exact ValueError,
                # including the source/target axis and preload timing.
                return True
    return warned


def ordered_events(sd, columns, col2buf, initial_bufs, latencies, grad_board, *, ocra1_safe=False):
    """Return the exact legacy sorted int64 events, or None for legacy fallback."""
    if grad_board not in ('ocra1', 'ocra1_5761', 'gpa-fhdo'):
        return None
    # Legacy accepts additional input types. Restrict acceleration to the
    # integer arrays produced by Device.flo2int, without changing those cases.
    if np.asarray(latencies).dtype.kind not in 'iu':
        return None
    payloads = []
    total = direct_count = gradient_count = 0
    for key, (times, values) in sd.items():
        times, values = np.asarray(times), np.asarray(values)
        if times.ndim != 1 or values.ndim != 1 or times.dtype.kind not in 'iu':
            return None
        if times.dtype.kind == 'u' and times.dtype.itemsize == 8:
            return None
        buffers, words, masks = col2buf(columns.index(key), values)
        corrected = times - latencies[buffers[0]]
        if corrected.dtype.kind != 'i':
            return None
        is_grad = int(buffers[0]) in (1, 2)
        size = min(len(corrected), words.shape[-1])
        count = len(buffers) * size
        payloads.append((corrected[:size], buffers, words[:, :size], masks, is_grad))
        total += count
        if is_grad:
            gradient_count += count
        else:
            direct_count += count
    if total <= 20000:
        return None
    events = np.empty((total, 4), dtype=np.int64)
    # Direct events precede every gradient event before the final stable sort.
    direct_pos, grad_pos = 0, direct_count
    for times, buffers, words, masks, is_grad in payloads:
        count = len(times)
        begin = grad_pos if is_grad else direct_pos
        end = begin + len(buffers) * count
        for j in range(len(buffers)):
            dest = events[begin+j*count:begin+(j+1)*count]
            dest[:, 0] = times
            dest[:, 1] = buffers[j]
            dest[:, 2] = words[j]
            dest[:, 3] = masks[j]
        if is_grad:
            local = events[begin:end]
            # Match [all MSBs, all LSBs] then stable time-sort, including ties.
            events[begin:end] = local[np.argsort(local[:, 0], kind='stable')]
            grad_pos = end
        else:
            direct_pos = end
    if gradient_count:
        pairs = events[direct_count:].reshape(-1, 2, 4)
        pairs[:] = pairs[np.argsort(pairs[:, 0, 0], kind='stable')]
        warned = _shift_gradients(events[direct_count:], grad_board != 'gpa-fhdo',
                                 (int(initial_bufs[0]) & 0xFC) >> 2, ocra1_safe)
        if warned:
            return None
    return events[np.argsort(events[:, 0], kind='stable')]
