"""
Useful utility functions for cleaning a PSRCHIVE archive.

Patrick Lazarus, Feb. 14, 2012

------------------------------------------------------
"""
import warnings
import multiprocessing

import numpy as np
import scipy.optimize
import scipy.linalg

from coast_guard import config
from coast_guard import errors

def get_subint_weights(ar):
    """Return the summed weight of each sub-int (summed over channels)."""
    return ar.get_weights().sum(axis=1)


def get_chan_weights(ar):
    """Return the summed weight of each channel (summed over sub-ints)."""
    return ar.get_weights().sum(axis=0)


def comprehensive_stats(data, axis, **kwargs):
    """The comprehensive scaled stats that are used for
        the "Surgical Scrub" cleaning strategy.

        Inputs:
            data: A 3-D numpy array.
            axis: The axis that should be used for computing stats.
            chanthresh: The threshold (in number of sigmas) a
                profile needs to stand out compared to others in the
                same channel for it to be removed.
                (Default: use value defined in config files)
            subintthresh: The threshold (in number of sigmas) a profile
                needs to stand out compared to others in the same
                sub-int for it to be removed.
                (Default: use value defined in config files)
            stat_aggregation: How the four scaled diagnostics (std, mean,
                peak-to-peak, max FFT amplitude) are combined into one score
                per (sub-int, channel) cell. 'mean' (the original MeerGuard
                behaviour) averages them; 'median' (coast_guard's original
                behaviour) takes their median instead, which is less swayed
                by any single diagnostic running hot. Ignored (the existing
                'aggressive' max-of-diagnostics behaviour wins) if aggressive
                is True. (Default: 'mean')
            gaussian_mad_scaling: Passed through to channel_scaler/
                subint_scaler -- see those functions. (Default: True)

        Output:
            stats: A 2-D numpy array of stats.
    """
    chanthresh = kwargs.pop('chanthresh', config.cfg.clean_chanthresh)
    subintthresh = kwargs.pop('subintthresh', config.cfg.clean_subintthresh)
    aggressive = kwargs.pop('aggressive', False)
    stat_aggregation = kwargs.pop('stat_aggregation', 'mean')
    if stat_aggregation not in ('mean', 'median'):
        raise ValueError("stat_aggregation must be 'mean' or 'median', "
                         "got %r." % (stat_aggregation,))

    diagnostic_functions = [
            np.ma.std, \
            np.ma.mean, \
            np.ma.ptp, \
            lambda data, axis: np.ma.max(np.abs(np.fft.rfft(\
                                data-np.expand_dims(np.ma.mean(data, axis=axis), axis=axis), \
                                    axis=axis)), axis=axis),
            ]
    # Compute diagnostics
    diagnostics = []
    for func in diagnostic_functions:
        diagnostics.append(func(data, axis=2))

    # Now step through data and identify bad profiles
    scaled_diagnostics = []
    for diag in diagnostics:
        chan_scaled = np.abs(channel_scaler(diag, **kwargs))/chanthresh
        subint_scaled = np.abs(subint_scaler(diag, **kwargs))/subintthresh
        scaled_diagnostics.append(np.max((chan_scaled, subint_scaled), axis=0))

    if aggressive:
        # max of 5 diagnostics (unaffected by stat_aggregation -- aggressive
        # has always meant "worst single diagnostic wins", and that intent
        # should not quietly change depending on this new, orthogonal flag)
        test_results = np.max(scaled_diagnostics, axis=0)
    elif stat_aggregation == 'median':
        # median of 4 diagnostics (matches original coast_guard)
        test_results = np.median(scaled_diagnostics, axis=0)
    else:
        # average of 4 diagnostics (original MeerGuard default)
        test_results = np.mean(scaled_diagnostics, axis=0)

    return test_results


def channel_scaler(array2d, **kwargs):
    """For each channel detrend and scale it.

        Keyword arguments:
            gaussian_mad_scaling: If True (the original MeerGuard default),
                scale the robust MAD by 1.4826 so it is consistent with the
                standard deviation of a normal distribution. If False
                (original coast_guard's behaviour), use the raw MAD
                unscaled. (Default: True)
    """
    # Grab key-word arguments. If not present use default configs.
    orders = kwargs.pop('chan_order', config.cfg.chan_order)
    breakpoints = kwargs.pop('chan_breakpoints', config.cfg.chan_breakpoints)
    numpieces = kwargs.pop('chan_numpieces', config.cfg.chan_numpieces)
    gaussian_mad_scaling = kwargs.pop('gaussian_mad_scaling', True)
    mad_scale_factor = 1.4826 if gaussian_mad_scaling else 1.0
    if breakpoints is None:
        breakpoints = [[]]*len(orders)
    if numpieces is None:
        numpieces = [None]*len(orders)
    if not (len(orders) == len(breakpoints) == len(numpieces)):
        # zip() below silently truncates to the shortest sequence, dropping
        # detrend passes. Warn so the mismatch is not silent.
        warnings.warn("chan_order/chan_breakpoints/chan_numpieces have "
                      "mismatched lengths (%d/%d/%d); only the first %d "
                      "detrend pass(es) will run."
                      % (len(orders), len(breakpoints), len(numpieces),
                         min(len(orders), len(breakpoints), len(numpieces))),
                      errors.CoastGuardWarning)

    scaled = np.empty_like(array2d)
    nchans = array2d.shape[1]
    for ichan in np.arange(nchans):
        detrended = array2d[:,ichan]
        for order, brkpnts, numpcs in zip(orders, breakpoints, numpieces):
            detrended = iterative_detrend(detrended, order=order, \
                                            bp=brkpnts, numpieces=numpcs)
        median = np.ma.median(detrended)
        mad = np.ma.median(np.abs(detrended-median))
        scaled[:, ichan] = (detrended-median)/(mad * mad_scale_factor)
    return scaled


def _piecewise_mad_scale(detrended, numpieces, min_points=16,
                         gaussian_mad_scaling=True):
    """Scale a 1D detrended residual to robust sigma using a per-segment
        median/MAD instead of a single global one.

        The residual is split into 'numpieces' roughly-equal segments using
        the same np.linspace scheme as detrend(), and each segment is
        centred on its own median and divided by its own MAD (scaled by
        1.4826, unless gaussian_mad_scaling is False). This keeps the
        definition of "sigma" local in frequency, so a channel is judged
        against the noise floor of its own sub-band rather than the whole
        band. On wideband receivers, where the off-pulse RMS varies strongly
        with Tsys, this avoids inflating the apparent significance of
        channels in high-Tsys sub-bands.

        Segments too sparse or degenerate to give a stable MAD fall back to
        the global median/MAD of the whole residual:
          * fewer than 'min_points' unmasked samples, or
          * a zero MAD (all-equal or heavily-masked segment).

        Inputs:
            detrended: A 1D (optionally masked) array of detrended residuals.
            numpieces: The number of frequency segments to split into.
            min_points: The minimum number of unmasked samples for a segment
                to use its own median/MAD. (Default: 16)
            gaussian_mad_scaling: If True (default), scale the MAD by 1.4826
                to be consistent with the standard deviation of a normal
                distribution. If False, use the raw MAD unscaled.

        Output:
            scaled: A 1D masked array of the residual in units of robust
                sigma. Masked entries of the input remain masked.
    """
    mad_scale_factor = 1.4826 if gaussian_mad_scaling else 1.0
    detrended = np.ma.masked_array(detrended,
                                   mask=np.ma.getmaskarray(detrended))
    # Global fall-back statistics (used for sparse/degenerate segments).
    global_median = np.ma.median(detrended)
    global_mad = np.ma.median(np.abs(detrended - global_median))

    scaled = np.ma.masked_array(np.empty(detrended.shape, dtype=float),
                                mask=np.ma.getmaskarray(detrended).copy())
    # Same segmentation scheme as detrend()'s numpieces splitting.
    isplit = np.linspace(0, detrended.size, numpieces + 1, endpoint=1)
    edges = np.round(isplit).astype(int)
    for start, stop in zip(edges[:-1], edges[1:]):
        seg = detrended[start:stop]
        if np.ma.count(seg) < min_points:
            # Too few unmasked points for a stable local MAD.
            median, mad = global_median, global_mad
        else:
            median = np.ma.median(seg)
            mad = np.ma.median(np.abs(seg - median))
            if mad == 0:
                # Degenerate segment; local MAD would divide by zero.
                median, mad = global_median, global_mad
        scaled[start:stop] = (detrended[start:stop] - median)/(mad * mad_scale_factor)
    return scaled


def subint_scaler(array2d, **kwargs):
    """For each sub-int detrend and scale it.

        By default each sub-int's detrended spectrum is scaled to robust
        sigma using a single median/MAD taken over the whole band. On
        wideband receivers the off-pulse RMS varies strongly with frequency
        (Tsys), so a single global MAD inflates the apparent significance of
        high-Tsys channels and systematically over-flags them. Passing
        piecewise_scale=True instead computes the median/MAD per frequency
        segment, using the same segmentation as the piecewise detrend, so the
        scaling granularity matches the detrend and each channel is judged
        against its own sub-band.

        Keyword arguments:
            subint_order, subint_breakpoints, subint_numpieces: as for the
                frequency-direction detrend.
            piecewise_scale: If True, scale to sigma using a per-segment
                (piecewise) median/MAD rather than a single global MAD.
                (Default: False, i.e. original global behaviour.)
            subint_mad_numpieces: Number of frequency segments to use for the
                piecewise MAD. If None, the finest (last) subint_numpieces
                value is used so the scaling lines up with the finest detrend
                pass. Only used when piecewise_scale is True. (Default: None)
            gaussian_mad_scaling: If True (the original MeerGuard default),
                scale the robust MAD by 1.4826 so it is consistent with the
                standard deviation of a normal distribution. If False
                (original coast_guard's behaviour), use the raw MAD
                unscaled. Applies to both the global and piecewise paths.
                (Default: True)
    """
    # Grab key-word arguments. If not present use default configs.
    orders = kwargs.pop('subint_order', config.cfg.subint_order)
    breakpoints = kwargs.pop('subint_breakpoints', config.cfg.subint_breakpoints)
    numpieces = kwargs.pop('subint_numpieces', config.cfg.subint_numpieces)
    # Piecewise-MAD scaling controls. Default to the backward-compatible
    # global-MAD behaviour when these are absent.
    piecewise_scale = kwargs.pop('piecewise_scale', False)
    mad_numpieces = kwargs.pop('subint_mad_numpieces', None)
    gaussian_mad_scaling = kwargs.pop('gaussian_mad_scaling', True)
    mad_scale_factor = 1.4826 if gaussian_mad_scaling else 1.0
    if breakpoints is None:
        breakpoints = [[]]*len(orders)
    if numpieces is None:
        numpieces = [None]*len(orders)
    if not (len(orders) == len(breakpoints) == len(numpieces)):
        # zip() below silently truncates to the shortest sequence, dropping
        # detrend passes. Warn so the mismatch is not silent.
        warnings.warn("subint_order/subint_breakpoints/subint_numpieces have "
                      "mismatched lengths (%d/%d/%d); only the first %d "
                      "detrend pass(es) will run."
                      % (len(orders), len(breakpoints), len(numpieces),
                         min(len(orders), len(breakpoints), len(numpieces))),
                      errors.CoastGuardWarning)

    # Resolve the segmentation for the piecewise MAD. When not given, default
    # to the finest (last) detrend granularity so the scaling segments line up
    # with the finest detrend pass. A value <= 1 means "one global segment",
    # which reduces exactly to the original global-MAD behaviour.
    if mad_numpieces is None:
        last_numpieces = numpieces[-1] if len(numpieces) else None
        mad_numpieces = last_numpieces if last_numpieces is not None else 1

    scaled = np.empty_like(array2d)
    nsubs = array2d.shape[0]
    for isub in np.arange(nsubs):
        detrended = array2d[isub,:]
        for order, brkpnts, numpcs in zip(orders, breakpoints, numpieces):
            detrended = iterative_detrend(detrended, order=order, \
                                            bp=brkpnts, numpieces=numpcs)
        if piecewise_scale and mad_numpieces > 1:
            # Local (per-segment) median/MAD, matching the piecewise detrend.
            scaled[isub,:] = _piecewise_mad_scale(detrended, mad_numpieces,
                                gaussian_mad_scaling=gaussian_mad_scaling)
        else:
            # Single global median/MAD over the whole band (original path).
            median = np.ma.median(detrended)
            mad = np.ma.median(np.abs(detrended-median))
            scaled[isub,:] = (detrended-median)/(mad * mad_scale_factor)
    return scaled


def get_robust_std(data, weights, trimfrac=0.1):
    """Return a robust estimate of the standard deviation of 'data'.

        The estimate is based on the median absolute deviation (MAD) of the
        unmasked (weighted) data, scaled by 1.4826 to be consistent with the
        standard deviation for normally distributed data.

        Inputs:
            data: The data array.
            weights: A boolean array; False entries are masked out.
            trimfrac: Unused. (Default: 0.1)

        Output:
            std: The robust standard-deviation estimate.
    """
    mdata = np.ma.masked_where(np.bitwise_not(weights), data)
    unmasked = mdata.compressed()
    mad = np.median(np.abs(unmasked-np.median(unmasked)))
    return 1.4826*mad


def fit_poly(ydata, xdata, order=1):
    """Fit a polynomial to data using scipy.linalg.lstsq().

        Inputs:
            ydata: A 1D array to be detrended.
            xdata: A 1D array of x-values to use
            order: Order of polynomial to use (Default: 1)

        Outputs:
            x: An array of polynomial order+1 coefficients
            poly_ydata: A array of y-values of the polynomial evaluated
                at the input xvalues.
    """
    # Convert inputs to masked arrays
    # Note these arrays still reference the original data/arrays
    xmasked = np.ma.asarray(xdata)
    ymasked = np.ma.asarray(ydata)
    if not np.ma.count(ymasked):
        # No unmasked values!
        raise ValueError("Cannot fit polynomial to data. " \
                        "There are no unmasked values!")
    ycomp = ymasked.compressed()
    xcomp = xmasked.compressed()

    powers = np.arange(order+1)

    A = np.repeat(xcomp, order+1)
    A.shape = (xcomp.size, order+1)
    A = A**powers

    x, resids, rank, s = scipy.linalg.lstsq(A, ycomp)

    # Generate decompressed detrended array
    A = np.repeat(xmasked.data, order+1)
    A.shape = (len(xmasked.data), order+1)
    A = A**powers

    poly_ydata = np.dot(A, x).squeeze()

    return x, poly_ydata

def detrend(ydata, xdata=None, order=1, bp=None, numpieces=None):
    """Detrend 'data' using a polynomial of given order.

        Inputs:
            ydata: A 1D array to be detrended.
            xdata: A 1D array of x-values to use
                (Default: Use indices at xdata).
            order: Order of polynomial to use (Default: 1)
            bp: Breakpoints. Break the input data into segments
                that are detrended independently. The values
                listed here determine the indices where new
                segments start. The data will be split into
                len(bp)+1 segments. (Default: do not break input data)
            numpieces: Automatically determine breakpoints by splitting
                input data into roughly equal parts. This option, if provided,
                will override 'bp'. (Default: treat data as 1 piece).

        Output:
            detrended: a 1D array.
    """
    if bp is None:
        bp = []
    ymasked = np.ma.masked_array(ydata, mask=np.ma.getmaskarray(ydata))
    if xdata is None:
        xdata = np.ma.masked_array(np.arange(ydata.size), mask=np.ma.getmaskarray(ydata))
    detrended = ymasked.copy()

    if numpieces is None:
        edges = [0]+bp+[len(ydata)]
    else:
        # Determine indices to split at based on desired numbers of pieces
        isplit = np.linspace(0, len(ydata), numpieces+1, endpoint=1)
        edges = np.round(isplit).astype(int)
    for start, stop in zip(edges[:-1], edges[1:]):
        if not np.ma.count(ymasked[start:stop]):
            # No unmasked values, skip this segment.
            # It will be masked in the output anyway.
            continue
        x, poly_ydata = fit_poly(ymasked[start:stop], xdata[start:stop], order)
        detrended.data[start:stop] -= poly_ydata
    if np.ma.isMaskedArray(ydata):
        return detrended
    else:
        return detrended.data


def iterative_detrend(ydata, thresh=5, reset_mask=True, *args, **kwargs):
    """Detrend 'ydata' iteratively, masking outliers between iterations.

        Outliers (points more than 'thresh' MADs from the median) are
        masked and the data re-detrended until the mask stops changing.

        Inputs:
            ydata: A 1D array to be detrended.
            thresh: Outlier threshold in units of the median absolute
                deviation. (Default: 5)
            reset_mask: If True, restore the input's original mask on the
                returned array. (Default: True)
            args, kwargs: Additional arguments passed to detrend().

        Output:
            detrended: The detrended (masked) 1D array.
    """
    origmask = np.ma.getmaskarray(ydata)
    ymasked = np.ma.masked_array(ydata, mask=origmask)
    if not np.ma.count(ymasked):
        # No un-masked values
        return ymasked
    detrended = ymasked.copy()
    # mask outliers based on median and median absolute deviation
    median = np.ma.median(detrended)
    mad = np.ma.median(np.abs(detrended-median))
    detrended = np.ma.masked_where((detrended<(median-thresh*mad)) | \
                                        (detrended>(median+thresh*mad)), \
                                        detrended)
    while ymasked.count():
        # detrend
        detrended = detrend(ymasked, *args, **kwargs)
        # mask outliers based on median and median absolute deviation
        median = np.ma.median(detrended)
        mad = np.ma.median(np.abs(detrended-median))
        detrended = np.ma.masked_where((detrended<(median-thresh*mad)) | \
                                            (detrended>(median+thresh*mad)), \
                                            detrended)
        if np.all(detrended.mask==ymasked.mask):
            ymasked = detrended.copy()
            break
        else:
            ymasked = detrended.copy()
    if reset_mask:
        ymasked.mask = origmask
    return ymasked

def get_profile(data):
    """Return the profile obtained by summing 'data' over its first axis."""
    return np.sum(data, axis=0)


def scale_subints(data, kernel_size=5, subintweights=None):
    """Scale sub-int data by subtracting a running median of neighbours.

        Inputs:
            data: A 1D array of per-sub-int values.
            kernel_size: The number of neighbouring sub-ints (centred on
                each point) used to compute the median. (Default: 5)
            subintweights: A boolean array marking which sub-ints are good.
                (Default: treat all sub-ints as good)

        Output:
            scaled: The scaled 1D array.
    """
    scaled = np.empty(len(data))
    if subintweights is None:
        subintweights = np.ones(len(data), dtype=bool)
    else:
        subintweights = np.asarray(subintweights).astype(bool)
    for ii in range(len(data)):
        lobin = ii-int(kernel_size/2)
        if lobin < 0:
            lobin=None

        hibin = ii+int(kernel_size/2)+1
        if hibin > len(data):
            hibin=None
        neighbours = np.asarray(data[lobin:hibin])
        neighbour_weights = subintweights[lobin:hibin]
        scaled[ii] = data[ii] - np.median(neighbours[neighbour_weights])
    return scaled


def scale_chans(data, nchans=16, chanweights=None):
    """ Find the median of each subband and subtract it from
        the data.

        Inputs:

            data: The channel data to scale.
            nchans: The number of channels to combine together for
                each subband (Default: 16)
    """
    scaled = np.empty(len(data))
    if chanweights is None:
        chanweights = np.ones(len(data), dtype=bool)
    else:
        chanweights = np.asarray(chanweights).astype(bool)
    for lochan in range(0, len(data), nchans):
        subscaled = np.asarray(data[lochan:lochan+nchans])
        subweights = chanweights[lochan:lochan+nchans]

        median = np.median(subscaled[subweights])
        subscaled[subweights] -= median
        subscaled[~subweights] = 0
        scaled[lochan:lochan+nchans] = subscaled
    return scaled


def get_frequencies(ar):
    """Return an array of the centre frequencies of each channel.

        Input:
            ar: The psrchive archive object.

        Output:
            freqs: A 1D array of channel centre frequencies (MHz).
    """
    integ = ar.get_first_Integration()
    nchan = ar.get_nchan()
    freqs = np.empty(nchan)
    for ichan in range(nchan):
        freqs[ichan] = integ.get_Profile(0, ichan).get_centre_frequency()
    return freqs

def apply_weights(data, weights):
    """Multiply data by its per-sub-int/channel weights.

        Inputs:
            data: A 3D array (nsub x nchan x nbin).
            weights: A 2D array (nsub x nchan) of weights.

        Output:
            data: The weighted data array.
    """
    nsubs, nchans, nbins = data.shape
    for isub in range(nsubs):
        data[isub] = data[isub]*weights[isub,...,np.newaxis]
    return data


def fft_rotate(data, bins):
    """Return data rotated by 'bins' places to the left. The
        rotation is done in the Fourier domain using the Shift Theorem.

        Inputs:
            data: A 1-D numpy array to rotate.
            bins: The (possibly fractional) number of bins to rotate by.

        Outputs:
            rotated: The rotated data.
    """
    # Use floor division so the phasor length matches the rfft output for
    # both even- and odd-length inputs (rfft returns data.size//2 + 1 bins).
    freqs = np.arange(data.size//2+1, dtype=np.float64)
    phasor = np.exp(complex(0.0, 2.0*np.pi) * freqs * bins / float(data.size))
    # Pass n=data.size so odd-length arrays are reconstructed at their
    # original length (irfft otherwise assumes an even-length signal).
    return np.fft.irfft(phasor*np.fft.rfft(data), n=data.size)

def check_template_nchan(template, data_nchan):
    """Warn if a 2D (per-channel) template's channel count does not match the
        data being cleaned.

        remove_profile_inplace() indexes a 2D template by data channel
        (template[ichan]), so a template with a different number of channels
        than the data is mis-aligned -- or, if it has more channels, silently
        uses only the first 'data_nchan' of them. A 1D template is broadcast to
        every channel and is always fine, so no warning is issued for it.

        Inputs:
            template: The template array (1D (nbin,) or 2D (nchan x nbin)).
            data_nchan: The number of channels in the data being cleaned.

        Output:
            None - Emits a CoastGuardWarning on a 2D channel-count mismatch.
    """
    if np.ndim(template) <= 1:
        return
    template_nchan = np.shape(template)[0]
    if template_nchan != data_nchan:
        warnings.warn(
            "2D template has %d channels but the data has %d. A 2D template is "
            "indexed by data channel, so it must have the same number of "
            "channels as the data; frequency-dependent subtraction may be "
            "mis-aligned." % (template_nchan, data_nchan),
            errors.CoastGuardWarning)


def bscrunch_phase(data, factor):
    """Downsample (bin-average) the last axis of 'data' -- the phase-bin
        axis -- by an integer factor, like psrchive's own bscrunch
        (averaging contiguous groups of bins, not summing, so the result
        stays on the same intensity scale as the input).

        If 'data' is a masked array, a group containing any unmasked bins
        is averaged over just those (numpy.ma's usual behaviour: a result
        is masked only if every bin in its group was masked) -- so a
        per-bin on-pulse mask that only partially overlaps a group still
        keeps that group's off-pulse content, rather than the whole group
        being discarded or contaminated by the on-pulse bins in it.

        Inputs:
            data: An array (..., nbin), plain or masked.
            factor: The integer number of original bins to average into
                each output bin. Must evenly divide nbin.

        Output:
            downsampled: An array (..., nbin // factor).
    """
    nbin = data.shape[-1]
    if factor < 1 or nbin % factor != 0:
        raise ValueError("bscrunch factor (%r) must be a positive integer "
                         "divisor of the profile's nbin (%d)."
                         % (factor, nbin))
    new_shape = data.shape[:-1] + (nbin // factor, factor)
    reshaped = data.reshape(new_shape)
    if np.ma.isMaskedArray(data):
        return np.ma.mean(reshaped, axis=-1)
    return np.mean(reshaped, axis=-1)


def bscrunch_onpulse_mask(onpulse_mask, factor):
    """Downsample a boolean on/off-pulse mask (True for on-pulse) by the
        same integer factor as bscrunch_phase -- but conservatively, via a
        logical OR rather than an average: a downsampled bin counts as
        on-pulse if ANY of its constituent original bins did, so a
        downsampled *off*-pulse region never ends up including genuine
        on-pulse content just because it only partially overlapped one
        downsampling group.

        Inputs:
            onpulse_mask: A boolean array (..., nbin), True for on-pulse
                bins.
            factor: The integer number of original bins per downsampled
                bin. Must evenly divide nbin.

        Output:
            downsampled: A boolean array (..., nbin // factor).
    """
    onpulse_mask = np.asarray(onpulse_mask, dtype=bool)
    nbin = onpulse_mask.shape[-1]
    if factor < 1 or nbin % factor != 0:
        raise ValueError("bscrunch factor (%r) must be a positive integer "
                         "divisor of the profile's nbin (%d)."
                         % (factor, nbin))
    new_shape = onpulse_mask.shape[:-1] + (nbin // factor, factor)
    return onpulse_mask.reshape(new_shape).any(axis=-1)


def protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0,
                                 gaussian_mad_scaling=True, flagged_mask=None,
                                 min_subints=4):
    """Identify (sub-int, channel) cells whose channel carries bright enough
        on-pulse signal that they are likely to be genuine (if imperfectly
        template-subtracted) source signal, not RFI -- so that mask_mode=
        'protect' can exempt them from zero-weighting even if
        comprehensive_stats flagged them as anomalous.

        Judged **per channel, pooled over sub-ints** -- not cell by cell.
        A single thin channel's single sub-int often doesn't have enough S/N
        for the pulsar to stand out above the noise (or mild RFI) on its own,
        even when it is a perfectly genuine, bright source: judging each
        cell in isolation would almost never trigger, which defeats the
        point. The pulsar, unlike most RFI, repeats at the same on-pulse
        phase every rotation, so sub-ints can be coherently stacked (summed)
        to recover S/N without blurring the frequency-direction (channel)
        resolution that mask_mode='protect' exists to preserve in the first
        place (e.g. for a 2D, per-channel template of a scattered source).

        'flagged_mask', when given, excludes sub-ints that comprehensive_stats
        already flagged as anomalous in that channel from the stack used to
        judge it -- otherwise the very RFI this function is trying to tell
        apart from signal could dominate the stack it is judged against.
        Channels with fewer than 'min_subints' clean sub-ints left are not
        protected at all (there isn't enough clean data to judge them, and a
        channel contaminated in nearly every sub-int is a case for a
        different mechanism -- e.g. whole-channel zapping -- not this one).

        Inputs:
            data: A (nsub, nchan, nbin) (optionally masked) array of
                template-subtracted residuals, as scored by
                comprehensive_stats (i.e. after remove_profile_inplace, with
                already-dead profiles masked).
            onpulse_mask: A 1D boolean array (nbin,) that is True for
                on-pulse bins and False for off-pulse bins -- e.g.
                masked_template.mask from SurgicalScrubCleaner._clean().
            thresh: The threshold, in robust sigma above the channel's
                (stacked) off-pulse baseline, that the stacked on-pulse peak
                must exceed to protect that channel's flagged cells.
                (Default: 8.0 -- deliberately conservative; see the
                design-spec note that this needs tuning against real data
                before being relied on unattended.)
            gaussian_mad_scaling: If True (default), scale the off-pulse MAD
                by 1.4826 to be consistent with the standard deviation of a
                normal distribution, matching the rest of the pipeline. If
                False, use the raw MAD unscaled.
            flagged_mask: An optional (nsub, nchan) boolean array (e.g.
                avg_test_results>=1), True where comprehensive_stats already
                flagged that cell. Sub-ints flagged in a channel are left
                out of that channel's stack. (Default: None, i.e. use every
                sub-int.)
            min_subints: The minimum number of not-already-flagged,
                not-fully-masked sub-ints a channel needs before this
                function will attempt to judge it at all. (Default: 4)

        Output:
            protect: A (nsub, nchan) boolean array, True for every sub-int in
                a channel judged to carry genuine bright on-pulse signal
                (callers only act on this where a cell is also flagged).
    """
    onpulse_mask = np.asarray(onpulse_mask, dtype=bool)
    if not onpulse_mask.any() or onpulse_mask.all():
        # Degenerate on/off-pulse split (e.g. an all-flat template) -- there
        # is no meaningful "off-pulse baseline" to compare against, so
        # nothing can be confidently protected.
        warnings.warn("protect_bright_onpulse_cells: on-pulse mask selects "
                      "none or all of the profile's bins; no cells will be "
                      "protected.", errors.CoastGuardWarning)
        return np.zeros(data.shape[:2], dtype=bool)

    mad_scale_factor = 1.4826 if gaussian_mad_scaling else 1.0
    nsub, nchan, nbin = data.shape
    data = np.ma.masked_array(data, mask=np.ma.getmaskarray(data))
    if flagged_mask is None:
        flagged_mask = np.zeros((nsub, nchan), dtype=bool)
    else:
        flagged_mask = np.asarray(flagged_mask, dtype=bool)

    protect = np.zeros((nsub, nchan), dtype=bool)
    fully_masked = np.ma.getmaskarray(data).all(axis=2)  # (nsub, nchan)
    for ichan in range(nchan):
        usable = (~flagged_mask[:, ichan]) & (~fully_masked[:, ichan])
        if np.count_nonzero(usable) < min_subints:
            # Not enough clean sub-ints in this channel to judge it.
            continue
        # Coherent (summed) stack: the pulsar is at the same on-pulse phase
        # every rotation, so this adds up its S/N across sub-ints, while any
        # already-flagged (likely RFI) sub-ints were already excluded above.
        stacked = np.ma.sum(data[usable, ichan, :], axis=0)
        offpulse = stacked[~onpulse_mask]
        onpulse = stacked[onpulse_mask]
        if np.ma.count(offpulse) == 0 or np.ma.count(onpulse) == 0:
            continue
        off_median = np.ma.median(offpulse)
        off_mad = np.ma.median(np.abs(offpulse - off_median))
        if off_mad == 0:
            # Degenerate (e.g. all-zero) off-pulse region -- can't form a
            # meaningful sigma, so don't claim a (spurious, divide-by-zero)
            # significance for this channel.
            continue
        off_sigma = off_mad * mad_scale_factor
        on_peak = np.ma.max(np.abs(onpulse - off_median))
        significance = on_peak / off_sigma
        if significance > thresh:
            # Channel-wide verdict: protect every sub-int in this channel.
            # Callers only ever consult this for cells already flagged, so
            # this does not itself exempt anything that wasn't flagged.
            protect[:, ichan] = True
    return protect


# Standard cold-plasma dispersion constant: for frequencies in MHz and a
# dispersion measure in pc/cm^3, this gives a delay in milliseconds.
# (The commonly-quoted "4.148808 ms" form of this constant uses GHz
# frequencies instead -- this is the equivalent MHz-based value, chosen here
# to match clean_utils.get_frequencies()'s MHz output directly.)
DISPERSION_CONSTANT_MS_MHZ = 4.148808e3


def dispersion_delay_ms(dm, freq_mhz, ref_freq_mhz):
    """Return the cold-plasma dispersion delay (in ms) of 'freq_mhz' relative
        to 'ref_freq_mhz', for a given dispersion measure.

        Delta_t = D * dm * (freq_mhz^-2 - ref_freq_mhz^-2), using the
        standard dispersion constant D = 4148.808 ms*MHz^2*pc^-1*cm^3. The
        result is positive for freq_mhz below ref_freq_mhz (when dm > 0) --
        lower frequencies are delayed more by the cold plasma, the same sign
        convention used throughout pulsar dedispersion.

        Inputs:
            dm: Dispersion measure (pc/cm^3). A residual DM (the correction
                this fork searches for) is typically a small fraction of a
                pc/cm^3; this function does not care either way -- it is
                just the standard dispersion law.
            freq_mhz: Frequency, or an array of frequencies, in MHz.
            ref_freq_mhz: The reference frequency (MHz) the delay is
                measured relative to. A scalar.

        Output:
            delay_ms: The delay in milliseconds, the same shape as
                freq_mhz.
    """
    freq_mhz = np.asarray(freq_mhz, dtype=float)
    return DISPERSION_CONSTANT_MS_MHZ * dm * (freq_mhz**-2 - float(ref_freq_mhz)**-2)


def dispersion_delay_bins(dm, freq_mhz, ref_freq_mhz, period_s, nbin):
    """Convert dispersion_delay_ms() to (possibly fractional) profile bins,
        in the same "bins" convention fft_rotate()/remove_profile_inplace()
        use for 'phs' everywhere else in this module -- i.e. this already
        folds in the 2*pi/period_s conversion the design spec describes in
        terms of radians.

        Inputs:
            dm, freq_mhz, ref_freq_mhz: As for dispersion_delay_ms().
            period_s: The archive's folding period, in seconds.
            nbin: The number of profile phase bins.

        Output:
            delay_bins: The delay in (possibly fractional) bins, the same
                shape as freq_mhz.
    """
    delay_s = dispersion_delay_ms(dm, freq_mhz, ref_freq_mhz) * 1.0e-3
    return delay_s / float(period_s) * nbin


def fit_rotation_dm(profile_2d, template, freqs_mhz, ref_freq_mhz, period_s,
                    search_range, amp_guess=None, phase_guess=None):
    """Jointly fit a single global phase offset, a single amplitude, and a
        single residual dispersion measure (DeltaDM) against a channel-
        resolved (but time-scrunched) profile -- the core, Archive-free math
        behind SurgicalScrubCleaner's rotation_fit_dm=True.

        The model for channel ichan's phase offset is
        'global_phase + dispersion_delay_bins(delta_dm, freqs_mhz[ichan], ...)'
        -- i.e. one achromatic phase shift shared by every channel, plus a
        continuous, analytically-shaped per-channel delay that only has one
        free parameter (delta_dm) governing every channel's correction at
        once. This deliberately replaces fitting each channel's phase
        independently: a residual DM error is *not* an arbitrary per-channel
        drift, it is exactly the same cold-plasma dispersion law as the
        archive's own dedispersion, just with a much smaller residual DM --
        so fitting the one number that matters pools the S/N of the whole
        band into pinning it down, rather than diluting it across many
        small, independent, locally-noisy fits.

        The search over delta_dm is a bounded 1-D scalar minimisation (not a
        blind, unbounded DM search): at each trial delta_dm, the existing
        2-parameter (amplitude, global_phase) least-squares fit is re-run
        against the per-channel-delayed template, and the trial minimising
        the total residual power is kept.

        Inputs:
            profile_2d: A (nchan, nbin) array -- the time-scrunched (and
                ideally weight-aware: already-zero-weighted sub-ints
                excluded) profile, channel-resolved. NOT further summed over
                channels -- the whole point is that DeltaDM's effect is
                only visible with channel resolution.
            template: The 1D (nbin,) or 2D (nchan, nbin) template.
            freqs_mhz: A 1D (nchan,) array of this archive's channel centre
                frequencies, in MHz (e.g. clean_utils.get_frequencies(ar)).
            ref_freq_mhz: The reference frequency (MHz) delta_dm's delay is
                measured relative to (the choice is arbitrary -- it only has
                to be used consistently between this fit and whatever later
                applies delta_dm to rotate each channel's template row).
            period_s: The archive's folding period, in seconds.
            search_range: The search is bounded to
                [-search_range, +search_range] pc/cm^3 around zero -- this
                is a *residual* DM correction, not a blind DM determination,
                so an unbounded search is neither necessary nor safe. Must
                be positive.
            amp_guess, phase_guess: Optional initial guesses for the inner
                fit. If either is None, both are derived from the
                band-summed (over channels) profile and template, the same
                dot-product/peak-alignment heuristic used elsewhere in this
                module. (Default: None, i.e. derive both.)

        Output:
            (amp, global_phase, delta_dm): The best-fit amplitude (on the
                scale of 'profile_2d', not generally meaningful on its own --
                the real per-cell/per-channel amplitude fit happens
                downstream in remove_profile_inplace), the best-fit global
                phase offset in bins, and the best-fit residual DM in
                pc/cm^3 -- or None if the template is degenerate (all-zero)
                or the fit failed.
    """
    if search_range <= 0:
        raise ValueError("search_range must be positive, got %r." % (search_range,))

    profile_2d = np.asarray(profile_2d, dtype=float)
    nchan, nbin = profile_2d.shape
    freqs_mhz = np.asarray(freqs_mhz, dtype=float)
    if freqs_mhz.shape[0] != nchan:
        raise ValueError("freqs_mhz length (%d) does not match profile_2d's "
                         "channel count (%d)." % (freqs_mhz.shape[0], nchan))

    def itemplate(ichan):
        return template[ichan, :] if np.ndim(template) > 1 else template

    if not any(np.any(itemplate(ichan)) for ichan in range(nchan)):
        return None

    if amp_guess is None or phase_guess is None:
        band_profile = profile_2d.sum(axis=0)
        band_template = np.sum([itemplate(ichan) for ichan in range(nchan)], axis=0)
        denom = np.dot(band_template, band_template)
        if denom == 0:
            return None
        amp_guess = np.dot(band_template, band_profile) / denom
        phase_guess = -(np.argmax(band_profile) - np.argmax(band_template))

    inner_fit = _make_rotation_dm_inner_fit(
            profile_2d, itemplate, freqs_mhz, ref_freq_mhz, period_s,
            nchan, nbin, amp_guess, phase_guess)

    def objective(trial_dm):
        fit = inner_fit(trial_dm)
        return fit[2] if fit is not None else np.inf

    result = scipy.optimize.minimize_scalar(
            objective, bounds=(-search_range, search_range), method='bounded')
    best_fit = inner_fit(result.x)
    if best_fit is None:
        return None
    best_amp, best_phase, _ = best_fit
    return best_amp, best_phase, result.x


def _make_rotation_dm_inner_fit(profile_2d, itemplate, freqs_mhz, ref_freq_mhz,
                                period_s, nchan, nbin, amp_guess, phase_guess):
    """Build the (amp, global_phase) inner-fit closure fit_rotation_dm() and
        scan_rotation_dm_objective() both use, at a fixed trial delta_dm.

        Factored out so the diagnostic scan below is guaranteed to evaluate
        the exact same objective fit_rotation_dm()'s bounded search does --
        not a reimplementation that could quietly drift out of sync with it.
    """
    def residuals(trial_dm, amp, phase):
        delay_bins = dispersion_delay_bins(trial_dm, freqs_mhz, ref_freq_mhz,
                                           period_s, nbin)
        res = np.empty((nchan, nbin))
        for ichan in range(nchan):
            rotated = fft_rotate(itemplate(ichan), phase + delay_bins[ichan])
            res[ichan] = amp*rotated - profile_2d[ichan]
        return res.ravel()

    def inner_fit(trial_dm):
        err = lambda x: residuals(trial_dm, x[0], x[1])
        params, status = scipy.optimize.leastsq(err, [amp_guess, phase_guess])
        if status not in (1, 2, 3, 4):
            return None
        cost = np.sum(err(params)**2)
        return params[0], params[1], cost

    return inner_fit


def scan_rotation_dm_objective(profile_2d, template, freqs_mhz, ref_freq_mhz,
                               period_s, search_range, npoints=41,
                               amp_guess=None, phase_guess=None):
    """Diagnostic: evaluate fit_rotation_dm()'s exact objective (total
        residual power from the same 2-parameter amp/global_phase inner fit)
        on an evenly-spaced grid of trial delta_dm across
        [-search_range, +search_range], instead of letting
        scipy.optimize.minimize_scalar's bounded search pick just one point.

        Use this when fit_rotation_dm()'s result looks suspicious -- e.g. it
        lands exactly on (or within numerical noise of) +/-search_range
        regardless of how wide search_range is, which means the bounded
        search never found an interior minimum and is simply walking the
        objective downhill to the edge of whatever box you gave it. Plotting
        or printing this scan's (trial_dm, cost) pairs shows directly
        whether the landscape has a real interior minimum the solver missed
        (e.g. because of a local-optimum trap -- see the design doc's Open
        risks), is genuinely monotonic across the whole range (consistent
        with either a units/scale bug making the real signal's delta_dm
        fall far outside any reasonable search_range, or the fit chasing
        per-channel noise rather than real structure), or is essentially
        flat (consistent with a real residual DM too small to resolve at
        this archive's bin resolution).

        Inputs: same as fit_rotation_dm(), plus:
            npoints: Number of evenly-spaced trial delta_dm values to
                evaluate across [-search_range, +search_range]. [default: 41]

        Output:
            A list of (trial_dm, cost, amp, global_phase) tuples, one per
            grid point, in increasing trial_dm order. 'cost' is np.inf at
            any point where the inner least-squares fit itself failed
            (should be rare -- the same fixed starting guess is reused at
            every grid point, exactly as fit_rotation_dm() does). Returns
            an empty list if the template is degenerate (all-zero) or
            amp_guess/phase_guess could not be derived.
    """
    if search_range <= 0:
        raise ValueError("search_range must be positive, got %r." % (search_range,))

    profile_2d = np.asarray(profile_2d, dtype=float)
    nchan, nbin = profile_2d.shape
    freqs_mhz = np.asarray(freqs_mhz, dtype=float)
    if freqs_mhz.shape[0] != nchan:
        raise ValueError("freqs_mhz length (%d) does not match profile_2d's "
                         "channel count (%d)." % (freqs_mhz.shape[0], nchan))

    def itemplate(ichan):
        return template[ichan, :] if np.ndim(template) > 1 else template

    if not any(np.any(itemplate(ichan)) for ichan in range(nchan)):
        return []

    if amp_guess is None or phase_guess is None:
        band_profile = profile_2d.sum(axis=0)
        band_template = np.sum([itemplate(ichan) for ichan in range(nchan)], axis=0)
        denom = np.dot(band_template, band_template)
        if denom == 0:
            return []
        amp_guess = np.dot(band_template, band_profile) / denom
        phase_guess = -(np.argmax(band_profile) - np.argmax(band_template))

    inner_fit = _make_rotation_dm_inner_fit(
            profile_2d, itemplate, freqs_mhz, ref_freq_mhz, period_s,
            nchan, nbin, amp_guess, phase_guess)

    trial_dms = np.linspace(-search_range, search_range, npoints)
    scan = []
    for trial_dm in trial_dms:
        fit = inner_fit(trial_dm)
        if fit is None:
            scan.append((trial_dm, np.inf, None, None))
        else:
            amp, phase, cost = fit
            scan.append((trial_dm, cost, amp, phase))
    return scan


def fit_pooled_channel_amplitude(pooled_profile, rotated_template):
    """Fit a single scalar amplitude for a (already rotated) template
        against an already sub-int-pooled profile, on the same per-subint
        scale as a single sub-int's own profile.

        This is the core, Archive-free math behind remove_profile_inplace's
        amp_fit_mode='pooled': rather than fitting each (isub, ichan) cell's
        amplitude independently (as remove_profile1d does), one amplitude is
        fit per channel, from that channel's profiles pooled across every
        usable sub-int, and that single amplitude is then used to subtract
        the template from every sub-int in the channel. Intended for a
        channel too thin/low-S/N for a reliable per-subint amplitude fit, on
        a source whose amplitude is not expected to vary sub-int to sub-int.

        Crucially, 'pooled_profile' must be the *mean* (not the sum) of the
        usable sub-ints' profiles: averaging reduces per-sample noise
        variance (recovering the S/N a per-subint fit lacks) while leaving
        the fitted amplitude on the same scale as a single sub-int's -- a
        fit against the raw sum would instead return (true_amp * nsub),
        which would then be wildly over-subtracted if applied to every
        individual sub-int. (Averaging nsub iid-noise profiles that share
        amplitude 'a' is also the maximum-likelihood combined estimate of
        'a' here: the joint least-squares amplitude over all nsub profiles
        reduces exactly to the single-profile fit against their mean.)

        Inputs:
            pooled_profile: A 1D (nbin,) array -- the *mean*, across usable
                sub-ints, of a single channel's profiles.
            rotated_template: A 1D (nbin,) array -- that channel's template,
                already rotated by the fitted phase.

        Output:
            amp: The best-fit scalar amplitude, on the same per-subint scale
                as 'rotated_template' and a single sub-int's own profile, or
                None if the template is degenerate (all-zero) or the
                least-squares fit failed.
    """
    if not np.any(rotated_template):
        return None
    denom = np.dot(rotated_template, rotated_template)
    amp_guess = np.dot(rotated_template, pooled_profile) / denom
    err = lambda amp: amp*rotated_template - pooled_profile
    params, status = scipy.optimize.leastsq(err, [amp_guess])
    if status not in (1, 2, 3, 4):
        return None
    return params[0]


def remove_profile1d(prof, isub, ichan, template, phs, return_params=False):
    """Fit and subtract a (rotated, scaled) template from a single profile.

        Inputs:
            prof: The 1D profile data.
            isub: The sub-int index (returned for bookkeeping).
            ichan: The channel index (returned for bookkeeping).
            template: The 1D template profile.
            phs: The phase (in bins) by which to rotate the template.
            return_params: If True, also return the fit parameters.
                (Default: False)

        Outputs:
            (isub, ichan): The input indices.
            residual: The profile with the fitted template removed (zeros
                if the fit failed, None if the template was degenerate).
            params: (only if return_params) The best-fit amplitude(s), or
                None if the template was degenerate.
    """
    if not np.any(template):
        
        warnings.warn("All-zero template for (isub=%d, ichan=%d); no fit "
                            "possible, zero-weighting this profile."
                            % (isub, ichan), errors.CoastGuardWarning)
        if return_params:
            return (isub, ichan), None, None
        else:
            return (isub, ichan), None

    rotated_template = fft_rotate(template, phs)

    #safer than median estimation method
    denom = np.dot(rotated_template, rotated_template)
    amp_guess = np.dot(rotated_template, prof) / denom

    err = lambda amp: amp*rotated_template - prof
    params, status = scipy.optimize.leastsq(err, [amp_guess])

    if status not in (1,2,3,4):
        warnings.warn("Bad status for least squares fit when " \
                            "removing profile", errors.CoastGuardWarning)
        if return_params:
            return (isub, ichan), np.zeros_like(prof), params
        else:
            return (isub, ichan), np.zeros_like(prof)
    else:
        if return_params:
            return (isub, ichan), err(params), params
        else:
            return (isub, ichan), err(params)


def remove_profile(data, nsubs, nchans, template, nthreads=None):
    """Remove a template profile from every sub-int/channel of 'data'.

        Inputs:
            data: A 3D array (nsub x nchan x nbin) modified in place.
            nsubs: The number of sub-ints.
            nchans: The number of channels.
            template: The 1D template profile to remove.
            nthreads: Number of worker processes to use. If >1 the work is
                parallelised. (Default: use value from config files)

        Output:
            data: The data array with the profile removed.
    """
    if nthreads is None:
        nthreads = config.cfg.nthreads
    if nthreads == 1:
        for isub, ichan in np.ndindex(nsubs, nchans):
            data[isub, ichan] = remove_profile1d(data[isub, ichan], \
                                            isub, ichan, template)[1]
    else:
        pool = multiprocessing.Pool(processes=nthreads)
        results = []
        for isub, ichan in np.ndindex(nsubs, nchans):
            results.append(pool.apply_async(remove_profile1d, \
                            args=(data[isub, ichan], isub, ichan, template)))
        pool.close()
        pool.join()
        for result in results:
            result.successful()
            (isub, ichan), prof = result.get()
            data[isub, ichan] = prof
    return data


def remove_profile1d_inplace(prof, isub, ichan, template):
    """Fit and subtract an (unrotated) scaled template from a profile.

        Inputs:
            prof: The 1D profile data.
            isub: The sub-int index (returned for bookkeeping).
            ichan: The channel index (returned for bookkeeping).
            template: The 1D template profile.

        Outputs:
            (isub, ichan): The input indices.
            residual: The profile with the fitted template removed, or
                None if the fit failed.
    """
    #err = lambda (amp, phs): amp*fft_rotate(template, phs) - prof
    #params, status = scipy.optimize.leastsq(err, [1, 0])
    err = lambda amp: amp*template - prof
    params, status = scipy.optimize.leastsq(err, [1])
    if status not in (1,2,3,4):
        warnings.warn("Bad status for least squares fit when " \
                            "removing profile", errors.CoastGuardWarning)
        return (isub, ichan), None
    else:
        return (isub, ichan), err(params)


def remove_profile_inplace(ar, template, phs, nthreads=1, amp_fit_mode='per_cell'):
    """Remove a template profile from an archive in place.

        For each sub-int/channel the template (a 1D profile, or a 2D array
        indexed by channel) is fitted and subtracted. Profiles whose fit
        fails are zero-weighted.

        Inputs:
            ar: The (P-scrunched) psrchive archive object, modified in
                place.
            template: The template profile. Either 1D (nbin) or 2D
                (nchan x nbin).
            phs: The phase (in bins) by which to rotate the template.
                Either a scalar (the same rotation applied to every
                channel -- today's default behaviour) or a 1D (nchan,)
                array giving each channel its own rotation (e.g. from
                rotation_fit_dm=True's global-phase-plus-per-channel-
                dispersion-delay model).
            nthreads: Number of worker processes to use. If >1 the work is
                parallelised. Ignored when amp_fit_mode='pooled'.
                (Default: 1)
            amp_fit_mode: 'per_cell' (default; original behaviour) fits each
                (isub, ichan) cell's amplitude independently, against that
                cell's own profile. 'pooled' fits ONE amplitude per channel,
                from that channel's profiles averaged across every currently
                nonzero-weighted sub-int, and uses that single amplitude to
                subtract the template from every sub-int in the channel --
                see fit_pooled_channel_amplitude(). Intended for a channel
                too thin/low-S/N for a reliable per-subint fit, on a source
                whose amplitude is not expected to vary sub-int to sub-int.
                Because this runs before comprehensive_stats has flagged
                anything, it cannot exclude RFI-contaminated sub-ints from
                the stack the way protect_bright_onpulse_cells can -- it
                only excludes sub-ints already zero-weighted (e.g. by an
                earlier cleaner, or an earlier pass of this same cleaner),
                so running with iterations>=2 lets a later pooled fit
                benefit from an earlier pass's RFI flagging. (Default:
                'per_cell')

        Outputs:
            None - The archive is modified in place.
    """
    if amp_fit_mode not in ('per_cell', 'pooled'):
        raise ValueError("amp_fit_mode must be 'per_cell' or 'pooled', "
                         "got %r." % (amp_fit_mode,))
    # 'phs' may be a single scalar (one rotation for every channel, today's
    # default) or a 1D per-channel array (rotation_fit_dm=True) -- resolve
    # once here so the rest of this function can just ask for channel
    # ichan's own phase.
    phs_is_scalar = (np.ndim(phs) == 0)
    def _phs_for_chan(ichan):
        return phs if phs_is_scalar else phs[ichan]

    data = ar.get_data()[:,0,:,:] # Select first polarization channel
                                  # archive is P-scrunched, so this is
                                  # total intensity, the only polarization
                                  # channel
    if amp_fit_mode == 'pooled':
        nsub, nchan, nbin = data.shape
        weights = ar.get_weights()  # (nsub, nchan)
        for ichan in range(nchan):
            if len(np.shape(template)) > 1:
                itemplate = template[ichan, :]
            else:
                itemplate = template
            rotated_template = fft_rotate(itemplate, _phs_for_chan(ichan))
            usable = weights[:, ichan] > 0
            if not np.any(usable):
                # Every sub-int in this channel is already zero-weighted
                # (e.g. by an earlier cleaner/pass) -- nothing to pool.
                continue
            # Mean (not sum) across usable sub-ints: this keeps the fitted
            # amplitude on the same per-subint scale as rotated_template --
            # see fit_pooled_channel_amplitude()'s docstring for why summing
            # instead would over-subtract every sub-int by a factor of
            # (number of usable sub-ints).
            pooled = data[usable, ichan, :].mean(axis=0)
            amp = fit_pooled_channel_amplitude(pooled, rotated_template)
            if amp is None:
                warnings.warn("Pooled amplitude fit failed for channel "
                              "%d (degenerate template or bad least "
                              "squares status); zero-weighting every "
                              "sub-int in this channel." % ichan,
                              errors.CoastGuardWarning)
                for isub in range(nsub):
                    ar.get_Profile(int(isub), 0, int(ichan)).set_weight(0)
                continue
            for isub in range(nsub):
                prof = ar.get_Profile(int(isub), 0, int(ichan))
                prof.get_amps()[:] = amp*rotated_template - data[isub, ichan, :]
        return

    if nthreads is None:
        nthreads = config.cfg.nthreads
    if nthreads == 1:
        for isub, ichan in np.ndindex(ar.get_nsubint(), ar.get_nchan()):
            if len(np.shape(template)) > 1:  # multiple frequencies, take ichan slice
                itemplate = template[ichan, :]  # assuming template is (nchan x nbin)
            else:
                itemplate = template
            amps = remove_profile1d(data[isub, ichan], isub, ichan, itemplate,
                                    _phs_for_chan(ichan))[1]
            prof = ar.get_Profile(isub, 0, ichan)
            if amps is None:
                prof.set_weight(0)
            else:
                prof.get_amps()[:] = amps
    else:
        pool = multiprocessing.Pool(processes=nthreads)
        results = []
        for isub, ichan in np.ndindex(ar.get_nsubint(), ar.get_nchan()):
            if len(np.shape(template)) > 1:  # multiple frequencies, find closest
                itemplate = template[ichan, :]  # assuming template is (nsubint x nchan)
            else:
                itemplate = template
            results.append(pool.apply_async(remove_profile1d, \
                            args=(data[isub, ichan], isub, ichan, itemplate,
                                  _phs_for_chan(ichan))))
        pool.close()
        pool.join()
        for result in results:
            result.successful()
            (isub, ichan), amps = result.get()
            prof = ar.get_Profile(isub, 0, ichan)
            if amps is None:
                prof.set_weight(0)
            else:
                prof.get_amps()[:] = amps


def zero_weight_subint(ar, isub):
    """Set the weight of sub-int 'isub' to zero (de-weight it entirely)."""
    #numpy2-safe:
    subint = ar.get_Integration(int(np.asarray(isub).item()))
    subint.uniform_weight(0.0)

def zero_weight_chan(ar, ichan):
    """Set the weight of channel 'ichan' to zero in every sub-int."""
    #numpy2-safe:
    ichan = int(np.asarray(ichan).item())
    for isub in range(ar.get_nsubint()):
        subint = ar.get_Integration(int(isub))
        subint.set_weight(ichan, 0.0)

def write_psrsh_script(arf, outfn=None):
    """Write a psrsh script that applies the same weighting
        as in the given ArchiveFile.

        Inputs:
            arf: An ArchiveFile object
            outfn: The name of the file to write to.
                (default: return psrsh commands as a single string)

        Outputs:
            outfn: The name of the file written.
    """
    lines = ["#!/usr/bin/env psrsh",
             "",
             "# Run with psrsh -e <ext> <script.psh> <archive.ar>",
             ""]
    # First write zapped channels
    zapped_chans = (get_chan_weights(arf.get_archive())==0)
    ma = np.ma.array(zapped_chans, mask=~zapped_chans)
    if any(zapped_chans):
        line = "zap chan "
        for interval in np.ma.flatnotmasked_contiguous(ma):
            lo = interval.start
            hi = interval.stop-1
            if lo==hi:
                line += "%d " % lo
            elif lo < hi:
                line += "%d-%d " % (lo, hi)
            else:
                raise ValueError("Interval start (%d) > end (%d)" % (lo, hi))
        lines.append(line)
    # Now write zapped subints
    zapped_ints = (get_subint_weights(arf.get_archive())==0)
    ma = np.ma.array(zapped_ints, mask=~zapped_ints)
    if any(zapped_ints):
        line = "zap subint "
        for interval in np.ma.flatnotmasked_contiguous(ma):
            lo = interval.start
            hi = interval.stop-1
            if lo==hi:
                line += "%d " % lo
            elif lo < hi:
                line += "%d-%d " % (lo, hi)
            else:
                raise ValueError("Interval start (%d) > end (%d)" % (lo, hi))
        lines.append(line)
    # Now write zapped pairs
    zapped = arf.get_archive().get_weights()==0
    nsub, nchan = zapped.shape
    npairs = 0
    line = "zap such "
    for isub in range(nsub):
        if zapped_ints[isub]:
            continue
        for ichan in range(nchan):
            if zapped_chans[ichan]:
                continue
            if zapped[isub, ichan]:
                line += "%d,%d " % (isub, ichan)
                npairs += 1
    if npairs:
        lines.append(line)
    if outfn is None:
        return "\n".join(lines)
    else:
        # Write file
        with open(outfn, 'w') as ff:
            ff.write("\n".join(lines))
