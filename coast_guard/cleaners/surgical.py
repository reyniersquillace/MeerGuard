"""
The 'surgical' cleaner (surgical scrub).

De-weights individual profiles (sub-int/channel cells) whose off-pulse
residuals stand out relative to others in the same channel or sub-int,
after removing a (optionally supplied) template profile.
------------------------------------------------------
"""
import warnings

import numpy as np
from coast_guard import config
from coast_guard import cleaners
from coast_guard import clean_utils
from coast_guard import errors
from coast_guard.cleaners import config_types
from coast_guard import utils
from scipy.optimize import leastsq
from scipy.signal import savgol_filter

# for the template, would be better to have it elsewhere and just get the numpy array here
import psrchive

class SurgicalScrubCleaner(cleaners.BaseCleaner):
    """Cleaner that de-weights outlier profiles using multiple statistics.
    """
    name = 'surgical'
    description = 'De-weight profiles that stand out compared to others ' \
                    'in the same subint/channel using multiple stats.'


    def _set_config_params(self):
        """Define the configurable parameters for this cleaner and set
            them to the values from the 'surgical_default_params' config.
        """
        self.configs.add_param('chanthresh', config_types.FloatVal, \
                         aliases=['cthresh'], \
                         help='The threshold (in number of sigmas) a ' \
                                'profile needs to stand out compared to ' \
                                'others in the same channel for it to ' \
                                'be removed.')
        self.configs.add_param('subintthresh', config_types.FloatVal, \
                         aliases=['sthresh'], \
                         help='The threshold (in number of sigmas) a ' \
                                'profile needs to stand out compared to ' \
                                'others in the same sub-int for it to ' \
                                'be removed.')
        self.configs.add_param('chan_order', config_types.IntList, \
                        aliases=['corder', 'chanorder'], \
                        help='The order of polynomial to remove from piecewise ' \
                                'segements of each channel. Multiple values ' \
                                'will cause channels to be detrended multiple ' \
                                'times in sequence, each time with the next ' \
                                'parameter.')
        self.configs.add_param('chan_breakpoints', config_types.IntListList, \
                        aliases=['cbp', 'chanbreakpoints', 'chanbp'], \
                        nullable=True, \
                        help='The breakpoints to use for defining piecewise ' \
                            'segments of each channel when detrending. ' \
                            'Multiple values will cause channels to be ' \
                            'detrended multiple times in sequence, each ' \
                            'time with the next list of breakpoints.')
        self.configs.add_param('chan_numpieces', config_types.IntList, \
                        aliases=['cnp', 'channumpieces', 'channp'], \
                        help='The number of equally sized peices to use for ' \
                            'defining piecewise segments of each channel when '
                            'detrending. Multiple values will cause channels ' \
                            'to be detrended multiple times in sequence, each ' \
                            'time with the next parameter.')
        self.configs.add_param('subint_order', config_types.IntList, \
                        aliases=['sorder', 'subintorder'], \
                        help='The order of polynomial to remove from piecewise ' \
                                'segements of each sub-int. Multiple values ' \
                                'will cause sub-ints to be detrended multiple ' \
                                'times in sequence, each time with the next ' \
                                'parameter.')
        self.configs.add_param('subint_breakpoints', config_types.IntListList, \
                        aliases=['sbp', 'subintbreakpoints', 'subintbp'], \
                        nullable=True, \
                        help='The breakpoints to use for defining piecewise ' \
                            'segments of each sub-int when detrending. ' \
                            'Multiple values will cause sub-ints to be ' \
                            'detrended multiple times in sequence, each ' \
                            'time with the next list of breakpoints.')
        self.configs.add_param('subint_numpieces', config_types.IntList, \
                        aliases=['snp', 'subintnumpieces', 'subintnp'], \
                        help='The number of equally sized peices to use for ' \
                            'defining piecewise segments of each sub-int when '
                            'detrending. Multiple values will cause sub-ints ' \
                            'to be detrended multiple times in sequence, each ' \
                            'time with the next parameter.')
        self.configs.add_param('template', config_types.StrVal,
                               aliases=[],
                               nullable=True,
                               help="Filename for a template to use instead of self-standard")
        self.configs.add_param('plot', config_types.BoolVal,
                               aliases=['plot'],
                               nullable=True,
                               help="Boolean to choose whether to plot figures for debugging purposes")
        self.configs.add_param('aggressive', config_types.BoolVal,
                               aliases=['aggressive'],
                               nullable=True,
                               help="Whether to use more aggressive cleaning algorithms. When True, "
                                    "RFI is flagged by the maximum of the diagnostic tests rather "
                                    "than their average. The accompanying aggressive thresholds "
                                    "(chanthresh=5.0, subintthresh=5.0, badchantol=0.8, badsubtol=0.8) "
                                    "are wired in by clean_archive.py unless overridden on the command line.")
        self.configs.add_param('iterations', config_types.IntVal,
                               aliases=['iterations', 'iter'],
                               nullable=True,
                               help="Number of iterations to run the surgical cleaner [default = 1]")
        self.configs.add_param('piecewise_scale', config_types.BoolVal,
                               aliases=['piecewise_scale'],
                               nullable=True,
                               help="If True, scale the frequency-direction "
                                    "statistics to sigma using a per-segment "
                                    "(piecewise) median/MAD that matches the "
                                    "piecewise detrend, instead of a single "
                                    "global MAD across the whole band. This "
                                    "avoids over-flagging channels in high-Tsys "
                                    "sub-bands on wideband receivers. "
                                    "[default = False]")
        self.configs.add_param('subint_mad_numpieces', config_types.IntVal,
                               aliases=['subint_mad_numpieces'],
                               nullable=True,
                               help="Number of frequency segments to use for "
                                    "the piecewise MAD scaling (only used when "
                                    "piecewise_scale is True). If None, the "
                                    "finest subint_numpieces value is used. "
                                    "[default = None]")
        self.configs.add_param('mask_mode', config_types.StrVal,
                               aliases=['mask_mode'],
                               nullable=True,
                               help="How the on-pulse region (from the template) is "
                                    "handled when computing comprehensive_stats. "
                                    "'exclude' (original MeerGuard behaviour): drop "
                                    "on-pulse bins from the statistics entirely, so "
                                    "RFI landing in-phase with the pulse is invisible "
                                    "to them. 'off' (original coast_guard behaviour): "
                                    "score the full profile, on-pulse bins included. "
                                    "'protect': score the full profile like 'off', but "
                                    "exempt cells whose on-pulse amplitude exceeds "
                                    "protect_thresh from zero-weighting even if flagged, "
                                    "on the theory that they're more likely genuine "
                                    "(if imperfectly subtracted) source signal than "
                                    "RFI. [default = 'exclude']")
        self.configs.add_param('protect_thresh', config_types.FloatVal,
                               aliases=['protect_thresh'],
                               nullable=True,
                               help="Only used when mask_mode='protect'. The threshold "
                                    "(in robust sigma above a channel's sub-int-stacked "
                                    "off-pulse baseline) a channel's stacked on-pulse "
                                    "amplitude must exceed for its flagged cells to be "
                                    "exempted from zero-weighting. Judged per channel, "
                                    "pooled over sub-ints -- see protect_min_subints -- "
                                    "not per cell, since a single thin channel's single "
                                    "sub-int often doesn't have enough S/N for even a "
                                    "genuinely bright pulsar to stand out on its own. "
                                    "Deliberately conservative by default -- tune against "
                                    "real data before relying on it unattended. "
                                    "[default = 8.0]")
        self.configs.add_param('protect_min_subints', config_types.IntVal,
                               aliases=['protect_min_subints'],
                               nullable=True,
                               help="Only used when mask_mode='protect'. The minimum "
                                    "number of not-already-flagged sub-ints a channel "
                                    "needs before protect_thresh's pooled check is even "
                                    "attempted for it. Channels with fewer clean sub-ints "
                                    "than this are never protected -- there isn't enough "
                                    "clean data to tell signal from RFI, and a channel "
                                    "contaminated in nearly every sub-int is a case for "
                                    "whole-channel zapping, not this check. "
                                    "[default = 4]")
        self.configs.add_param('stat_aggregation', config_types.StrVal,
                               aliases=['stat_aggregation'],
                               nullable=True,
                               help="How the four comprehensive_stats diagnostics "
                                    "(std, mean, peak-to-peak, max FFT amplitude) are "
                                    "combined into one score per cell. 'mean' (original "
                                    "MeerGuard behaviour) or 'median' (original "
                                    "coast_guard behaviour). Ignored if 'aggressive' is "
                                    "True (aggressive's existing max-of-diagnostics "
                                    "behaviour takes precedence either way). "
                                    "[default = 'mean']")
        self.configs.add_param('gaussian_mad_scaling', config_types.BoolVal,
                               aliases=['gaussian_mad_scaling'],
                               nullable=True,
                               help="Whether channel_scaler/subint_scaler scale the "
                                    "robust MAD by 1.4826 (True, original MeerGuard "
                                    "behaviour, consistent with a normal distribution's "
                                    "standard deviation) or leave it as a raw, unscaled "
                                    "MAD (False, original coast_guard behaviour). "
                                    "[default = True]")
        self.configs.add_param('amp_fit_mode', config_types.StrVal,
                               aliases=['amp_fit_mode'],
                               nullable=True,
                               help="How the template's amplitude is fit before being "
                                    "subtracted from each profile. 'per_cell' (original "
                                    "MeerGuard behaviour): fit each (isub, ichan) cell's "
                                    "amplitude independently, against that cell's own "
                                    "profile. 'pooled': fit ONE amplitude per channel, "
                                    "from that channel's profiles averaged across every "
                                    "currently nonzero-weighted sub-int, and use that "
                                    "single amplitude for every sub-int's subtraction in "
                                    "the channel. Intended for a channel too thin/low-S/N "
                                    "for a reliable per-subint fit, on a source whose "
                                    "amplitude is not expected to vary sub-int to sub-int "
                                    "-- the same stacking idea as mask_mode='protect', "
                                    "applied to the fit itself rather than to judging "
                                    "cells afterwards. Because this runs before "
                                    "comprehensive_stats has flagged anything, it can "
                                    "only exclude sub-ints already zero-weighted by an "
                                    "earlier cleaner or an earlier pass of this one -- "
                                    "running with iterations>=2 lets a later pooled fit "
                                    "benefit from an earlier pass's RFI flagging. "
                                    "[default = 'per_cell']")
        self.configs.add_param('stat_bscrunch', config_types.IntVal,
                               aliases=['stat_bscrunch'],
                               nullable=True,
                               help="Phase-bin downsampling factor used ONLY when "
                                    "computing comprehensive_stats' off-pulse statistics "
                                    "(and mask_mode='protect''s pooled on-pulse check) -- "
                                    "never for the template amplitude fit, which is "
                                    "already a matched filter that doesn't benefit from "
                                    "coarser binning. Trades phase resolution for reduced "
                                    "per-bin noise, which can help broadband-but-weak "
                                    "contamination clear chanthresh/subintthresh, at the "
                                    "cost of smearing away narrow, few-bin RFI spikes -- "
                                    "run the 'hotbins' cleaner (which targets exactly "
                                    "those) alongside this, not instead of it. Must "
                                    "evenly divide the archive's nbin. CAUTION: a "
                                    "real-data A/B test found this feature currently "
                                    "reduces recovered S/N rather than improving it, "
                                    "likely because it surfaces uncorrected DM-drift "
                                    "residual near the pulse (see rotation_fit_dm) as "
                                    "if it were broadband RFI. Not recommended for "
                                    "real data until this is root-caused. "
                                    "[default = 1, i.e. no downsampling]")
        self.configs.add_param('rotation_source', config_types.StrVal,
                               aliases=['rotation_source'],
                               # NOT nullable: BaseConfigType.get_param_value
                               # treats a (case-insensitive) "none" string as
                               # the null sentinel when nullable=True, which
                               # would collide with 'none' as one of this
                               # param's three legitimate values. A concrete
                               # default ('fit') is always set below, so this
                               # param never actually needs to hold Python
                               # None at runtime.
                               help="How the template is rotated into phase with the "
                                    "data before the amplitude fit/subtraction. 'fit' "
                                    "(original MeerGuard/coast_guard behaviour): fit a "
                                    "single global phase (and amplitude) offset against "
                                    "the band-integrated profile; pair with "
                                    "rotation_fit_dm=True to also fit a per-channel "
                                    "residual-DM correction. 'none': no rotation at "
                                    "all (coast_guard's architecture -- combine with "
                                    "mask_mode=off to reproduce coast_guard exactly). "
                                    "'predicted': phase 3, ephemeris-predicted "
                                    "rotation -- not yet implemented, raises "
                                    "NotImplementedError. [default = 'fit']")
        self.configs.add_param('rotation_fit_dm', config_types.BoolVal,
                               aliases=['rotation_fit_dm'],
                               nullable=True,
                               help="Only meaningful when rotation_source='fit'. If "
                                    "True, extend the global phase+amplitude fit with "
                                    "a third free parameter, a single residual "
                                    "dispersion measure (DeltaDM), fit jointly against "
                                    "the full archive's channel-resolved "
                                    "(time-scrunched) data -- see "
                                    "clean_utils.fit_rotation_dm(). The resulting "
                                    "continuous, analytic per-channel delay is then "
                                    "applied to rotate each channel's own template row "
                                    "individually before the amplitude "
                                    "fit/subtraction, correcting for DM drift left "
                                    "over from an out-of-date dedispersion DM. "
                                    "Requires rotation_dm_search_range. "
                                    "[default = False]")
        self.configs.add_param('rotation_dm_search_range', config_types.FloatVal,
                               aliases=['rotation_dm_search_range'],
                               nullable=True,
                               help="Only used when rotation_fit_dm=True. The "
                                    "DeltaDM search is bounded to "
                                    "[-rotation_dm_search_range, "
                                    "+rotation_dm_search_range] pc/cm^3 around zero "
                                    "-- this is a residual-DM correction, not a blind "
                                    "DM search, so an unbounded search is neither "
                                    "necessary nor safe. No universal default exists "
                                    "(how far the real DM can plausibly have drifted "
                                    "from the nominal ephemeris value is dataset-"
                                    "dependent) -- must be set explicitly when "
                                    "rotation_fit_dm=True. [default = None]")
        self.configs.add_param('rotation_dm_diagnostic', config_types.BoolVal,
                               aliases=['rotation_dm_diagnostic'],
                               nullable=True,
                               help="Only used when rotation_fit_dm=True. If True, "
                                    "also print the raw inputs to fit_rotation_dm() "
                                    "(channel count, frequency range, reference "
                                    "frequency, folding period) and a diagnostic "
                                    "scan of its objective (total residual power) "
                                    "across an evenly-spaced grid of trial DeltaDM "
                                    "values spanning rotation_dm_search_range -- see "
                                    "clean_utils.scan_rotation_dm_objective(). Meant "
                                    "for sanity-checking a fit result that looks "
                                    "wrong (e.g. one that lands exactly on "
                                    "+/-rotation_dm_search_range regardless of how "
                                    "wide that range is), not for routine use -- it "
                                    "re-runs the inner amp/phase fit ~40 extra times. "
                                    "[default = False]")
        # Establish safe (feature-off) defaults for the optional piecewise
        # and fork params *before* parsing surgical_default_params. A
        # receiver/custom config that overrides surgical_default_params need
        # not list these keys; if it omits them they stay at these defaults
        # (rather than raising KeyError when read in _clean), and if it sets
        # them the override below wins.
        self.parse_config_string('piecewise_scale=False,subint_mad_numpieces=None,'
                                 'mask_mode=exclude,protect_thresh=8.0,'
                                 'protect_min_subints=4,'
                                 'stat_aggregation=mean,gaussian_mad_scaling=True,'
                                 'amp_fit_mode=per_cell,stat_bscrunch=1,'
                                 'rotation_source=fit,rotation_fit_dm=False,'
                                 'rotation_dm_search_range=None,'
                                 'rotation_dm_diagnostic=False')
        self.parse_config_string(config.cfg.surgical_default_params)


    def _clean(self, ar):
        """Surgically scrub RFI from 'ar' in-place.

            For each iteration: clone and pre-process the archive, remove a
            template profile (self-derived or from a supplied template file),
            compute robust per-cell statistics over the off-pulse residuals,
            and zero-weight the sub-int/channel cells flagged as RFI on the
            original archive.

            Input:
                ar: The archive object to clean.

            Outputs:
                None - The archive is cleaned in-place.
        """
        # 'plot' always has a default (plot=None in surgical_default_params),
        # so determine it once, before the iteration loop.
        if self.configs.plot is None:
            plot = False
        else:
            plot = self.configs.plot

        # Fail loudly on an unrecognized mask_mode/stat_aggregation now,
        # rather than silently falling through to 'exclude'/'mean'-like
        # behaviour deep inside the per-cell loop below.
        if self.configs.mask_mode not in ('off', 'exclude', 'protect'):
            raise ValueError("mask_mode must be 'off', 'exclude', or "
                             "'protect', got %r." % (self.configs.mask_mode,))
        if self.configs.stat_aggregation not in ('mean', 'median'):
            raise ValueError("stat_aggregation must be 'mean' or 'median', "
                             "got %r." % (self.configs.stat_aggregation,))
        if self.configs.amp_fit_mode not in ('per_cell', 'pooled'):
            raise ValueError("amp_fit_mode must be 'per_cell' or 'pooled', "
                             "got %r." % (self.configs.amp_fit_mode,))
        if self.configs.stat_bscrunch < 1:
            raise ValueError("stat_bscrunch must be a positive integer, "
                             "got %r." % (self.configs.stat_bscrunch,))
        if self.configs.stat_bscrunch > 1 and \
                ar.get_nbin() % self.configs.stat_bscrunch != 0:
            raise ValueError("stat_bscrunch (%d) must evenly divide the "
                             "archive's nbin (%d)."
                             % (self.configs.stat_bscrunch, ar.get_nbin()))
        if self.configs.rotation_source not in ('none', 'fit', 'predicted'):
            raise ValueError("rotation_source must be 'none', 'fit', or "
                             "'predicted', got %r."
                             % (self.configs.rotation_source,))
        if self.configs.rotation_source == 'predicted':
            # Fail loudly rather than silently falling back to 'fit' --
            # phase 3, not implemented yet.
            raise NotImplementedError(
                "rotation_source='predicted' is phase 3 and not yet "
                "implemented.")
        if self.configs.rotation_fit_dm and self.configs.rotation_source != 'fit':
            raise ValueError(
                "rotation_fit_dm=True requires rotation_source='fit' (got "
                "rotation_source=%r)." % (self.configs.rotation_source,))
        if self.configs.rotation_fit_dm and self.configs.rotation_dm_search_range is None:
            raise ValueError(
                "rotation_dm_search_range must be set (pc/cm^3) when "
                "rotation_fit_dm=True -- no safe universal default exists.")

        if plot:
            try:
                import matplotlib.pyplot as plt
                import matplotlib
                matplotlib.use('Agg')  # use non-interactive backend
            except Exception as e:
                print(e)
                print("MeerGuard failed to import matplotlib: Diagnostic plotting unavailable")
                plot = False

        for ii in range(self.configs.iterations):
            print("Surgical cleaner iteration {0}".format(ii+1))

            patient = ar.clone()
            patient.pscrunch()
            patient.remove_baseline()

            # Remove profile from dedispersed data
            patient.dedisperse()
            print('Loading template')
            data = patient.get_data().squeeze()
            if self.configs.template is None:
                # Sum over all axes except last, which is phase bins
                template = np.apply_over_axes(np.sum, data, tuple(range(data.ndim - 1))).squeeze()
                # smooth data
                template = savgol_filter(template, 5, 1)
            else:
                template_ar = psrchive.Archive_load(self.configs.template)
                template_ar.pscrunch()
                template_ar.remove_baseline()
                template_ar.dedisperse()
                if len(template_ar.get_frequencies()) > 1 and len(template_ar.get_frequencies()) < len(patient.get_frequencies()):
                    print("Template channel number doesn't match data... f-scrunching!")
                    template_ar.fscrunch()

                template_data = template_ar.get_data().squeeze()
                print(f'Dimensions of input template: {template_data.shape}')

                if template_data.ndim > 2:
                    #throw error for incorrect template shape
                    raise ValueError(
                        "Template '{0}' has shape {1} after squeezing. "
                        "expected 1D (nbin,) or 2D (nchan x nbin)."
                        "Check that you've T-scrunched your template!!!"
                        .format(self.configs.template, template_data.shape,
                                template_data.shape[0])
                    )

                template_phs = np.apply_over_axes(np.sum, template_data,
                                                  tuple(range(template_data.ndim - 1))).squeeze()
                template = template_data if template_data.ndim > 1 else template_phs

                # A 2D template is indexed by data channel during subtraction,
                # so warn if its channel count does not match the data.
                clean_utils.check_template_nchan(template, patient.get_nchan())


            print('Estimating template and profile phase offset')
            # 'global_phase' is always a scalar -- the band-averaged, achromatic
            # rotation -- and is what Section 4's shared on/off-pulse baseline
            # window must be built from, even when rotation_fit_dm=True adds a
            # further per-channel correction on top of it. 'phs' is what
            # actually gets used for the per-channel template subtraction below:
            # a scalar in every mode except rotation_fit_dm=True, where it
            # becomes a 1D (nchan,) array (global_phase plus each channel's own
            # analytic dispersion-delay correction).
            delta_dm = None
            if self.configs.template is None or self.configs.rotation_source == 'none':
                # rotation_source='none': coast_guard's architecture -- no
                # rotation at all, even if a template was supplied.
                phs = 0
                global_phase = 0
            elif self.configs.rotation_fit_dm:
                print('Fitting a per-channel phase offset for residual DM '
                      'drift (rotation_fit_dm=True)')
                # Needs channel resolution (not the band-integrated 'profile'
                # used below) -- that is the whole point: DeltaDM's effect is
                # only visible across channels. Time-scrunch (weighted, so
                # already-dead sub-ints don't pollute the fit) but keep every
                # channel.
                chan_weights = patient.get_weights()  # (nsub, nchan)
                profile_2d = clean_utils.apply_weights(
                        data.copy(), chan_weights).sum(axis=0)  # (nchan, nbin)
                freqs_mhz = clean_utils.get_frequencies(patient)
                ref_freq_mhz = patient.get_centre_frequency()
                period_s = patient.get_Integration(0).get_folding_period()
                fit_template = template if len(np.shape(template)) > 1 else template_phs
                # Cheap, always printed: the raw numbers fit_rotation_dm()'s
                # answer depends on, so a wrong result can be sanity-checked
                # (e.g. an implausible period_s or frequency range) without
                # needing rotation_dm_diagnostic's more expensive scan below.
                print('rotation_fit_dm inputs: nchan={0}, freq range=[{1}, {2}] MHz, '
                      'ref_freq={3} MHz, period={4} s, nbin={5}, '
                      'search_range=+/-{6} pc/cm^3'.format(
                          len(freqs_mhz), round(float(np.min(freqs_mhz)), 3),
                          round(float(np.max(freqs_mhz)), 3), round(float(ref_freq_mhz), 3),
                          period_s, ar.get_nbin(), self.configs.rotation_dm_search_range))
                if self.configs.rotation_dm_diagnostic:
                    scan = clean_utils.scan_rotation_dm_objective(
                            profile_2d, fit_template, freqs_mhz, ref_freq_mhz,
                            period_s, self.configs.rotation_dm_search_range, npoints=41)
                    print('rotation_dm_diagnostic scan (trial_dm, cost):')
                    for trial_dm, cost, _amp, _phase in scan:
                        print('    {0: .6f}  {1}'.format(trial_dm, cost))
                dm_fit = clean_utils.fit_rotation_dm(
                        profile_2d, fit_template, freqs_mhz, ref_freq_mhz,
                        period_s, self.configs.rotation_dm_search_range)
                if dm_fit is None:
                    warnings.warn(
                        "rotation_fit_dm fit failed (degenerate template or "
                        "bad least-squares status); falling back to no "
                        "rotation (phs=0) for this iteration.",
                        errors.CoastGuardWarning)
                    phs = 0
                    global_phase = 0
                else:
                    _, global_phase, delta_dm = dm_fit
                    print('Fitted global phase offset = {0} bins, '
                          'Delta DM = {1} pc/cm^3'.format(
                              round(global_phase, 3), round(delta_dm, 6)))
                    chan_delay_bins = clean_utils.dispersion_delay_bins(
                            delta_dm, freqs_mhz, ref_freq_mhz, period_s,
                            ar.get_nbin())
                    # Per-channel array: global (achromatic) phase plus each
                    # channel's own continuous, analytic dispersion delay.
                    phs = global_phase + chan_delay_bins
            else:
                # rotation_source='fit', rotation_fit_dm=False -- unchanged
                # from pre-phase-2 MeerGuard: one global phase+amplitude fit
                # against the band-integrated profile.
                # Calculate phase offset of template in number of bins, using full obs
                # Get profile data of full obs
                profile = np.apply_over_axes(np.sum, data, tuple(range(data.ndim - 1))).squeeze()
                if np.shape(template_phs) != np.shape(profile):
                    print('template and profile have different numbers of phase bins')
                #err = (lambda (amp, phs, base): amp*clean_utils.fft_rotate(template_phs, phs) + base - profile)
                #err = lambda amp, phs: amp*clean_utils.fft_rotate(template_phs, phs) - profile
                err = lambda x: x[0]*clean_utils.fft_rotate(template_phs, x[1]) - profile
                amp_guess = np.median(profile)/np.median(template_phs)
                phase_guess = -(np.argmax(profile) - np.argmax(template_phs))
                #params, status = leastsq(err, [amp_guess, phase_guess, np.min(profile) - np.min(template_phs)])
                params, status = leastsq(err, [amp_guess, phase_guess])
                phs = params[1]
                global_phase = phs
                print('Template phase offset = {0}'.format(round(phs, 3)))

            print('Removing profile from patient')
            if plot:
                preop_patient = patient.clone()
            clean_utils.remove_profile_inplace(patient, template, phs,
                                               amp_fit_mode=self.configs.amp_fit_mode)

            print('Accessing weights and applying to patient')
            # re-set DM to 0
            # patient.dededisperse()

            # Get weights
            weights = patient.get_weights()
            # Get data (select first polarization - recall we already P-scrunched)
            data = patient.get_data()[:,0,:,:]
            weights[~data.any(axis=2)] = 0  # Make sure that any fully-zeroed profile is masked
            data = clean_utils.apply_weights(data, weights)
            if plot:
                preop_data = preop_patient.get_data()[:,0,:,:]
                preop_patient = []  # clear for the sake of memory
                preop_data = clean_utils.apply_weights(preop_data, weights)

            # Mask profiles where weight is 0
            mask_2d = np.bitwise_not(np.expand_dims(weights, 2).astype(bool))
            mask_3d = mask_2d.repeat(ar.get_nbin(), axis=2)
            data = np.ma.masked_array(data, mask=mask_3d)
            if plot:
                preop_data = np.ma.masked_array(preop_data, mask=mask_3d)

            print('Masking on-pulse region as determined from template')
            # consider residual only in off-pulse region
            if len(np.shape(template)) > 1:  # sum over frequencies
                print('Estimating on-pulse region by f-scrunching 2D template')
                template_ar.fscrunch()
                template_1D = np.apply_over_axes(np.sum, template_ar.get_data(), (0, 1)).squeeze()
            else:
                template_1D = template
            # Rotate template by apropriate amount. Deliberately uses
            # 'global_phase', not 'phs' -- Section 4 of the design spec: the
            # shared on/off-pulse window must come from only the band-averaged,
            # achromatic rotation, never rotation_fit_dm=True's further
            # per-channel correction (phs, when it differs from global_phase),
            # or the window itself would wobble per channel.
            template_rot = clean_utils.fft_rotate(template_1D, global_phase).squeeze()
            # masked_template = np.ma.masked_greater(template_rot, np.min(template_rot) + 0.01*np.ptp(template_rot))
            masked_template = np.ma.masked_greater(template_rot, np.median(template_rot))
            masked_std = np.ma.std(masked_template)
            # use this std of masked data as cutoff
            masked_template = np.ma.masked_greater(template_rot, np.median(template_rot) + masked_std)
            if plot:
                plt.figure(figsize=(10, 5))
                plt.subplot(1, 2, 1)
                plt.plot(np.apply_over_axes(np.sum, preop_data, tuple(range(data.ndim - 1))).squeeze(), alpha=1)
                # Do fit again to scale template
                subchan, err, params = clean_utils.remove_profile1d(np.apply_over_axes(np.sum, preop_data, (0, 1)).squeeze(), 0, 0, template_rot, 0, return_params=True)
                # plt.plot(params[0]*template_rot + params[1], alpha=0.5)
                # plt.plot(params[0]*masked_template + params[1], 'k')
                plt.plot(params[0]*template_rot, alpha=0.5)
                plt.plot(params[0]*masked_template, 'k')
                plt.legend(('Pre-op data', 'Scaled and rotated template', 'Masked template'))
            # Loop through chans and subints to mask on-pulse phase bins.
            # mask_mode='exclude' (original MeerGuard): on-pulse bins are
            # dropped from comprehensive_stats entirely, same as always.
            # mask_mode='off'/'protect' (original coast_guard-style): the
            # full profile is scored, on-pulse bins included -- only
            # already-fully-zeroed profiles stay masked. 'protect' differs
            # from 'off' only in a later, separate step (protecting flagged
            # cells from zero-weighting), not in what comprehensive_stats
            # sees here.
            apply_onpulse_mask = (self.configs.mask_mode == 'exclude')
            for ii in range(0, np.shape(data)[0]):
                for jj in range(0, np.shape(data)[1]):
                    if data.mask[ii, jj, :].any():
                        # Mask all bins in this profile
                        data.mask[ii, jj, :] = True
                        continue
                    if apply_onpulse_mask:
                        data.mask[ii, jj, :] = masked_template.mask
            if plot:
                plt.subplot(1, 2, 2)
                plt.plot(np.apply_over_axes(np.ma.sum, data, tuple(range(data.ndim - 1))).squeeze())
                plt.title("Residual data")
                plt.savefig('data_and_template.png')
                plt.close()

            print('Calculating robust statistics to determine where RFI removal is required')
            # RFI-ectomy must be recommended by average of tests, or a single test if aggressive option is used.
            # DJR: The stats are mean, peak-to-peak, standard deviation, and max value of FFT

            # stat_bscrunch only affects what feeds comprehensive_stats (and,
            # below, mask_mode='protect''s pooled check) -- never the
            # amplitude fit/subtraction above, which is already a matched
            # filter that gains nothing from coarser phase bins. 'data'
            # itself (full resolution) is untouched and is still what gets
            # written back/weighted.
            if self.configs.stat_bscrunch > 1:
                stat_data = clean_utils.bscrunch_phase(data, self.configs.stat_bscrunch)
                stat_onpulse_mask = clean_utils.bscrunch_onpulse_mask(
                        masked_template.mask, self.configs.stat_bscrunch)
            else:
                stat_data = data
                stat_onpulse_mask = masked_template.mask

            avg_test_results = clean_utils.comprehensive_stats(stat_data, axis=2, \
                                        chanthresh=self.configs.chanthresh, \
                                        subintthresh=self.configs.subintthresh, \
                                        chan_order=self.configs.chan_order, \
                                        chan_breakpoints=self.configs.chan_breakpoints, \
                                        chan_numpieces=self.configs.chan_numpieces, \
                                        subint_order=self.configs.subint_order, \
                                        subint_breakpoints=self.configs.subint_breakpoints, \
                                        subint_numpieces=self.configs.subint_numpieces, \
                                        piecewise_scale=self.configs.piecewise_scale, \
                                        subint_mad_numpieces=self.configs.subint_mad_numpieces, \
                                        aggressive=self.configs.aggressive, \
                                        stat_aggregation=self.configs.stat_aggregation, \
                                        gaussian_mad_scaling=self.configs.gaussian_mad_scaling \
                                        )
            if plot:
                plt.pcolormesh(avg_test_results.squeeze().transpose())
                plt.xlabel('Time')
                plt.ylabel('Frequency')
                plt.clim([0, 1])
                plt.colorbar()
                plt.title('Average test result, saturated at 1')
                plt.savefig('avg_test_results.png')
                plt.close()

            flagged_mask = (avg_test_results >= 1)
            flagged_cells = np.argwhere(flagged_mask)
            if self.configs.mask_mode == 'protect':
                print('Checking flagged channels for bright, sub-int-stacked on-pulse signal to protect')
                protect_mask = clean_utils.protect_bright_onpulse_cells(
                        stat_data, stat_onpulse_mask,
                        thresh=self.configs.protect_thresh,
                        gaussian_mad_scaling=self.configs.gaussian_mad_scaling,
                        flagged_mask=flagged_mask,
                        min_subints=self.configs.protect_min_subints)
                flagged_cells = [(isub, ichan) for (isub, ichan) in flagged_cells
                                if not protect_mask[isub, ichan]]

            print('Applying RFI masking weights to archive')
            for (isub, ichan) in flagged_cells:
                # Be sure to set weights on the original archive, and
                # not the clone we've been working with.
                integ = ar.get_Integration(int(isub))
                integ.set_weight(int(ichan), 0.0)

Cleaner = SurgicalScrubCleaner
