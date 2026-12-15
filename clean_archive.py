#!/usr/bin/env python

"""
Command-line entry point for running MeerGuard on a single PSRCHIVE archive.

Loads an archive, applies the surgical and bandwagon cleaners with
user-specified thresholds, and writes out the cleaned archive.
"""

# For python3 and python2 compatibility
from __future__ import (absolute_import, division,
                        print_function, unicode_literals)

# Import CoastGuard
from coast_guard import cleaners
from coast_guard import config

import argparse
import psrchive as ps
import os

def apply_rcvrstd_cleaner(ar):
    """This function applies the cleaner specified by a config file for the receiver."""

    print("Applying the receiver cleaner")
    rcvrstd_cleaner = cleaners.load_cleaner('rcvrstd')
    rcvrstd_cleaner.run(ar)


def _parse_phase_fraction_pairs(s):
    """Parse a "lo:hi;lo:hi" string of phase *fractions* (0-1) into a list
        of (lo, hi) float tuples, e.g. for --hotbins-onpulse.
    """
    pairs = []
    for part in s.split(';'):
        lostr, histr = part.split(':')
        lo, hi = float(lostr), float(histr)
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError("Invalid phase-fraction range %r: expected "
                             "0 <= lo < hi <= 1." % (part,))
        pairs.append((lo, hi))
    return pairs


def apply_hotbins_cleaner(ar, threshold=None, fscrunchfirst=None,
                          tscrunchfirst=None, onpulse_phase=None):
    """Apply the hotbins cleaner to an archive in place.

        Replaces individual profile phase-bins that stand out (in sigma,
        from a robust off-pulse median/MAD baseline) with white noise.
        This catches narrow, few-bin RFI spikes -- exactly the kind of
        contamination the surgical cleaner's whole-profile statistics
        (comprehensive_stats) are not designed to find, and that
        stat_bscrunch's phase-bin downsampling (see apply_surgical_cleaner)
        would actively smear away. Running this first, before surgical,
        means surgical's own statistics aren't skewed by a few leftover
        bin-scale spikes either.

        Inputs:
            ar: The psrchive Archive object to clean.
            threshold: Sigma threshold (above the off-pulse MAD-based
                baseline) for a bin to be replaced. If None, left to the
                (default or -C) config. (Default: None, i.e. 5.0)
            fscrunchfirst: If set (True/False), force hotbins to find hot
                bins from frequency-scrunched data and replace them in
                every channel. Requires non-dedispersed data. If None, left
                to config. (Default: None, i.e. False)
            tscrunchfirst: If set (True/False), force hotbins to find hot
                bins from time-scrunched data and replace them in every
                sub-int. If None, left to config. (Default: None, i.e.
                False)
            onpulse_phase: A list of (lo, hi) phase *fractions* (0-1)
                marking the on-pulse region(s) to protect from hot-bin
                replacement. hotbins has no concept of a template -- without
                this, it treats the ENTIRE profile (on-pulse bins included)
                as fair game, which will happily replace a bright pulsar's
                real on-pulse bins with noise. Converted to bin indices
                using this archive's own get_nbin(), so the same fractions
                are safe to reuse across archives with different nbin. If
                None, hotbins runs with no on-pulse protection at all.
                (Default: None)

        Outputs:
            None - The archive is cleaned in place.
    """
    print("Applying the hotbins cleaner")
    print("\t threshold = {0}".format(threshold))
    print("\t onpulse (phase fractions) = {0}".format(onpulse_phase))

    hotbins_cleaner = cleaners.load_cleaner('hotbins')
    param_parts = []
    if threshold is not None:
        param_parts.append("threshold={0}".format(threshold))
    if fscrunchfirst is not None:
        param_parts.append("fscrunchfirst={0}".format(fscrunchfirst))
    if tscrunchfirst is not None:
        param_parts.append("tscrunchfirst={0}".format(tscrunchfirst))
    if onpulse_phase is not None:
        nbin = ar.get_nbin()
        bin_pairs = ["{0}:{1}".format(int(round(lo * nbin)), int(round(hi * nbin)))
                    for (lo, hi) in onpulse_phase]
        param_parts.append("onpulse={0}".format(";".join(bin_pairs)))
    if param_parts:
        hotbins_cleaner.parse_config_string(",".join(param_parts))
    hotbins_cleaner.run(ar)


def apply_surgical_cleaner(ar, tmp, cthresh=None, sthresh=None, plot=False, aggressive=False,
                           iterations=1, piecewise_scale=False, mask_mode=None,
                           protect_thresh=None, protect_min_subints=None,
                           stat_aggregation=None, gaussian_mad_scaling=None,
                           amp_fit_mode=None, stat_bscrunch=None,
                           rotation_source=None, rotation_fit_dm=False,
                           rotation_dm_search_range=None,
                           rotation_dm_diagnostic=False):

    """Apply the surgical cleaner to an archive in place.

        Inputs:
            ar: The psrchive Archive object to clean.
            tmp: Path to the (optionally 2D) template file to use.
            cthresh: Channel threshold in sigma. (Default: None, i.e. deferred
                to -C/--config if given, else 7.0/5.0 per --aggressive)
            sthresh: Sub-int threshold in sigma. (Default: None, i.e. deferred
                to -C/--config if given, else 7.0/5.0 per --aggressive)
            plot: If True, produce diagnostic plots. (Default: False)
            aggressive: If True, use more aggressive cleaning thresholds
                and algorithms. (Default: False)
            iterations: Number of times to run the surgical cleaner.
                (Default: 1)
            piecewise_scale: If True, force per-segment (piecewise) MAD
                scaling of the frequency-direction statistics on. If False,
                the setting is left to the (default or -C) config, so this
                does not switch off a config that enables it. (Default: False)
            mask_mode: 'off', 'exclude', or 'protect'. If None, left to the
                (default or -C) config. (Default: None, i.e. 'exclude')
            protect_thresh: Sigma threshold for mask_mode='protect'. If
                None, left to the (default or -C) config. (Default: None,
                i.e. 8.0)
            protect_min_subints: Minimum clean sub-ints per channel for
                mask_mode='protect' to attempt its pooled check. If None,
                left to the (default or -C) config. (Default: None, i.e. 4)
            stat_aggregation: 'mean' or 'median'. If None, left to the
                (default or -C) config. (Default: None, i.e. 'mean')
            gaussian_mad_scaling: If set (True/False), force the 1.4826
                Gaussian-MAD scaling on/off. If None, left to the (default
                or -C) config. (Default: None, i.e. True)
            amp_fit_mode: 'per_cell' or 'pooled'. If None, left to the
                (default or -C) config. (Default: None, i.e. 'per_cell')
            stat_bscrunch: If set (an integer > 1), run a SECOND surgical
                pass after the normal one, identical in every other setting,
                but with comprehensive_stats computed on phase-bin-averaged
                ("bscrunched") data -- trading phase resolution for reduced
                per-bin noise, to catch broadband-but-weak contamination
                that doesn't clear chanthresh/subintthresh at full
                resolution. This deliberately smears away narrow, few-bin
                RFI, so it's meant to run alongside (not instead of)
                apply_hotbins_cleaner, which catches exactly that. CAUTION:
                a real-data A/B test found this currently reduces S/N rather
                than improving it (see surgical.py's stat_bscrunch config
                help) -- not recommended for real data yet. If None, only
                the one normal-resolution pass runs (today's behaviour).
                (Default: None)
            rotation_source: 'none', 'fit', or 'predicted'. If None, left to
                the (default or -C) config. (Default: None, i.e. 'fit')
            rotation_fit_dm: If True, only meaningful with rotation_source=
                'fit' (the default): also fit a single residual dispersion
                measure (DeltaDM) jointly with the global phase, against the
                full, channel-resolved, time-scrunched archive, and apply
                the resulting per-channel delay before the amplitude
                fit/subtraction -- the fix for DM drift left over from an
                out-of-date dedispersion DM. Requires
                rotation_dm_search_range. (Default: False)
            rotation_dm_search_range: Half-width (pc/cm^3) for the
                rotation_fit_dm search, i.e. the search is bounded to
                [-rotation_dm_search_range, +rotation_dm_search_range]. No
                safe universal default -- required when rotation_fit_dm is
                True. (Default: None)
            rotation_dm_diagnostic: If True, only meaningful with
                rotation_fit_dm=True: also print the raw fit inputs (channel
                count, frequency range, reference frequency, folding period)
                and a diagnostic scan of the fit's objective across an
                evenly-spaced grid spanning rotation_dm_search_range -- for
                sanity-checking a fit result that looks wrong, e.g. one that
                lands exactly on +/-rotation_dm_search_range regardless of
                how wide that range is. Not for routine use -- it re-runs
                the inner amp/phase fit ~40 extra times. (Default: False)

        Outputs:
            None - The archive is cleaned in place.
    """
    print("Applying the surgical cleaner")
    print("\t channel threshold = {0}".format(cthresh))
    print("\t  subint threshold = {0}".format(sthresh))
    print("\t  iterations = {0}".format(iterations))

    surgical_cleaner = cleaners.load_cleaner('surgical')
    param_parts = [
        "template={0}".format(tmp),
        "plot={0}".format(plot),
        "aggressive={0}".format(aggressive),
        "iterations={0}".format(iterations),
    ]
    if cthresh is not None:
        param_parts.append("chanthresh={0}".format(cthresh))
    if sthresh is not None:
        param_parts.append("subintthresh={0}".format(sthresh))
    if piecewise_scale:
        # Only force it on; when the flag is absent leave the config's value
        # untouched (so -C UWL, which enables it, is not overridden to off).
        param_parts.append("piecewise_scale=True")
    # mask_mode/protect_thresh/stat_aggregation/gaussian_mad_scaling all
    # default to None here (rather than a hardcoded value) so an absent
    # flag leaves the (default or -C receiver) config's value alone, same
    # as piecewise_scale's "only force on" convention above.
    if mask_mode is not None:
        param_parts.append("mask_mode={0}".format(mask_mode))
    if protect_thresh is not None:
        param_parts.append("protect_thresh={0}".format(protect_thresh))
    if protect_min_subints is not None:
        param_parts.append("protect_min_subints={0}".format(protect_min_subints))
    if stat_aggregation is not None:
        param_parts.append("stat_aggregation={0}".format(stat_aggregation))
    if gaussian_mad_scaling is not None:
        param_parts.append("gaussian_mad_scaling={0}".format(gaussian_mad_scaling))
    if amp_fit_mode is not None:
        param_parts.append("amp_fit_mode={0}".format(amp_fit_mode))
    if rotation_source is not None:
        param_parts.append("rotation_source={0}".format(rotation_source))
    if rotation_fit_dm:
        # "Only force on" convention, same as piecewise_scale above -- the
        # default (False) is left to the config unless explicitly requested.
        param_parts.append("rotation_fit_dm=True")
    if rotation_dm_search_range is not None:
        param_parts.append("rotation_dm_search_range={0}".format(rotation_dm_search_range))
    if rotation_dm_diagnostic:
        # "Only force on" convention, same as rotation_fit_dm above.
        param_parts.append("rotation_dm_diagnostic=True")
    surgical_parameters = ",".join(param_parts)
    surgical_cleaner.parse_config_string(surgical_parameters)
    surgical_cleaner.run(ar)

    if stat_bscrunch is not None:
        print("Applying a second surgical pass with stat_bscrunch={0} "
              "(off-pulse statistics computed on {0}x phase-bin-averaged "
              "data, to catch broadband contamination too weak to clear "
              "chanthresh/subintthresh at full phase resolution)".format(
                  stat_bscrunch))
        # Reuses the same cleaner (and all the settings just parsed above);
        # only stat_bscrunch changes for this second pass.
        surgical_cleaner.parse_config_string(
                "stat_bscrunch={0}".format(stat_bscrunch))
        surgical_cleaner.run(ar)


def apply_bandwagon_cleaner(ar, badchantol=None, badsubtol=None):
    """Apply the bandwagon cleaner to an archive in place.

        This de-weights whole sub-ints/channels once the fraction of
        already-masked profiles they contain exceeds the given tolerances.

        Inputs:
            ar: The psrchive Archive object to clean.
            badchantol: The fraction of bad channels tolerated before a
                sub-int is completely masked. (Default: 0.95)
            badsubtol: The fraction of bad sub-ints tolerated before a
                channel is completely masked. (Default: 0.95)

        Outputs:
            None - The archive is cleaned in place.
    """
    print("Applying the bandwagon cleaner")
    print("\t channel threshold = {0}".format(badchantol))
    print("\t  subint threshold = {0}".format(badsubtol))

    bandwagon_cleaner = cleaners.load_cleaner('bandwagon')
    param_parts = []
    if badchantol is not None:
        param_parts.append("badchantol={0}".format(badchantol))
    if badsubtol is not None:
        param_parts.append("badsubtol={0}".format(badsubtol))
    if param_parts:
        bandwagon_cleaner.parse_config_string(",".join(param_parts))
    bandwagon_cleaner.run(ar)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MeerGuard on input archive file")
    parser.add_argument("archive_paths", type=str, nargs='+')
    parser.add_argument("-T", "--template", type=str, dest="template_path", required=True,
              help="REQUIRED: Path to the 2D template file")
    parser.add_argument("-c", "--chanthresh", type=float, dest="chan_thresh", default=None,
              help="Channel threshold (in sigma) [default = 7.0 (5.0 with --aggressive)]")
    parser.add_argument("-s", "--subthresh", type=float, dest="subint_thresh", default=None,
              help="Subint threshold (in sigma) [default = 7.0 (5.0 with --aggressive)]")
    parser.add_argument("-bc", "--badchantol", type=float, dest="badchantol", default=None,
              help="Fraction of bad channels threshold [default = 0.95 (0.8 with --aggressive)]")
    parser.add_argument("-bs", "--badsubtol", type=float, dest="badsubtol", default=None,
              help="Fraction of bad subints threshold [default = 0.95 (0.8 with --aggressive)]")
    parser.add_argument("-o", "--outname", type=str, dest="output_name", default=None,
              help="Output archive name")
    parser.add_argument("-e", "--extension", type=str, dest="extension", default=None,
              help="Output file extension")
    parser.add_argument("-plot", "--plot", dest='plot', action='store_true', default=False)
    parser.add_argument("-O", "--outpath", type=str, dest="output_path", default=os.getcwd(),
              help="Output path [default = CWD]")
    parser.add_argument("-ag", "--aggressive", dest='aggressive', action='store_true', default=False,
              help="Whether to use more aggressive cleaning thresholds and algorithms")
    parser.add_argument("-i", "--iterations", type=int, dest="iterations", default=1,
              help="Number of iterations to run the surgical cleaner [default = 1]")
    parser.add_argument("-pw", "--piecewise", dest='piecewise_scale', action='store_true', default=False,
              help="Scale the frequency-direction statistics to sigma using a "
              "per-segment (piecewise) MAD that matches the piecewise detrend, "
              "instead of one global MAD across the whole band. Recommended for "
              "wideband receivers with a strong Tsys gradient (already on in the "
              "UWL config). [default = off]")
    parser.add_argument("-C", "--config", type=str, dest="config_path", default=None,
              help="Custom config file for misbehaving receivers. Inputting UHF or L will "
              "automatically load the MeerKAT config files for those receivers. Inputting "
              "UWL will automatically load the config file for the Murriyang ultrawide "
              "low frequency receiver.")
    parser.add_argument("-mm", "--mask-mode", dest='mask_mode', default=None,
              choices=['off', 'exclude', 'protect'],
              help="How the on-pulse region is handled when computing RFI statistics. "
              "'exclude': drop on-pulse bins entirely (original MeerGuard default -- RFI "
              "in-phase with the pulse is invisible to the statistics). 'off': score the "
              "full profile, on-pulse bins included (original coast_guard behaviour). "
              "'protect': like 'off', but exempt bright on-pulse cells from zero-weighting "
              "(see --protect-thresh). [default = left to config, i.e. 'exclude']")
    parser.add_argument("-pt", "--protect-thresh", type=float, dest="protect_thresh", default=None,
              help="Sigma threshold for --mask-mode protect: a flagged channel's "
              "sub-int-stacked on-pulse amplitude must exceed this many sigma above its "
              "stacked off-pulse baseline for its flagged cells to be exempted from "
              "zero-weighting. [default = left to config, i.e. 8.0]")
    parser.add_argument("-pms", "--protect-min-subints", type=int, dest="protect_min_subints", default=None,
              help="Minimum number of not-already-flagged sub-ints a channel needs before "
              "--mask-mode protect's pooled check is attempted for it. "
              "[default = left to config, i.e. 4]")
    parser.add_argument("-sa", "--stat-aggregation", dest='stat_aggregation', default=None,
              choices=['mean', 'median'],
              help="How the four comprehensive_stats diagnostics are combined into one "
              "score per cell. 'mean' (original MeerGuard) or 'median' (original "
              "coast_guard). Ignored if --aggressive is given. "
              "[default = left to config, i.e. 'mean']")
    gms_group = parser.add_mutually_exclusive_group()
    gms_group.add_argument("--gaussian-mad-scaling", dest='gaussian_mad_scaling',
              action='store_true', default=None,
              help="Force the 1.4826 Gaussian-MAD scaling on (original MeerGuard "
              "behaviour). [default = left to config, i.e. on]")
    gms_group.add_argument("--no-gaussian-mad-scaling", dest='gaussian_mad_scaling',
              action='store_false', default=None,
              help="Force the 1.4826 Gaussian-MAD scaling off, using a raw, unscaled MAD "
              "(original coast_guard behaviour).")
    parser.add_argument("-afm", "--amp-fit-mode", dest='amp_fit_mode', default=None,
              choices=['per_cell', 'pooled'],
              help="How the template's amplitude is fit before being subtracted from "
              "each profile. 'per_cell' (original MeerGuard behaviour): fit each "
              "sub-int/channel cell's amplitude independently. 'pooled': fit ONE "
              "amplitude per channel from that channel's profiles averaged across every "
              "currently nonzero-weighted sub-int, and use it for every sub-int's "
              "subtraction in the channel -- for a channel too thin/low-S/N for a "
              "reliable per-subint fit, on a source whose amplitude shouldn't vary "
              "sub-int to sub-int. Pairs well with --iterations 2 or more, since a later "
              "pass's pooled fit can then exclude whatever an earlier pass already "
              "flagged and zero-weighted. [default = left to config, i.e. 'per_cell']")
    parser.add_argument("-sb", "--stat-bscrunch", type=int, dest="stat_bscrunch", default=None,
              help="Run a second surgical pass (after the normal one) with off-pulse "
              "statistics computed on phase-bin-averaged data, downsampled by this "
              "integer factor -- trades phase resolution for reduced per-bin noise, to "
              "catch broadband contamination too weak to clear chanthresh/subintthresh "
              "at full resolution. Must evenly divide the archive's nbin. Smears away "
              "narrow, few-bin RFI, so run alongside --hotbins (which catches that "
              "instead), not as a substitute for it. [default = off, i.e. one "
              "full-resolution pass only]")
    parser.add_argument("-hb", "--hotbins", dest='hotbins', action='store_true', default=False,
              help="Also run the 'hotbins' cleaner (before surgical), which replaces "
              "individual phase bins that stand out in sigma from a robust off-pulse "
              "baseline with white noise -- catches narrow, few-bin RFI spikes that "
              "surgical's whole-profile statistics aren't designed to find. REQUIRES "
              "--hotbins-onpulse unless your source is faint enough that its real "
              "on-pulse bins won't themselves look anomalous (hotbins has no template, "
              "so without an on-pulse exclusion it will happily replace bright genuine "
              "signal with noise). [default = off]")
    parser.add_argument("-hbop", "--hotbins-onpulse", type=str, dest="hotbins_onpulse", default=None,
              help="On-pulse phase region(s) to protect from --hotbins, as phase "
              "*fractions* (0-1, not bin indices -- converted per-archive using its own "
              "nbin) in \"lo:hi\" or \"lo:hi;lo:hi\" form, e.g. \"0.45:0.65\". Strongly "
              "recommended whenever --hotbins is used on a non-calibrator source.")
    parser.add_argument("-hbt", "--hotbins-thresh", type=float, dest="hotbins_thresh", default=None,
              help="Sigma threshold for --hotbins: a bin is replaced if it deviates from "
              "the robust off-pulse median by more than this many sigma. "
              "[default = left to config, i.e. 5.0]")
    parser.add_argument("--hotbins-fscrunchfirst", dest='hotbins_fscrunchfirst', default=None,
              action='store_true',
              help="--hotbins: find hot bins from frequency-scrunched data and replace "
              "them in every channel. Requires non-dedispersed data. "
              "[default = left to config, i.e. off]")
    parser.add_argument("--hotbins-tscrunchfirst", dest='hotbins_tscrunchfirst', default=None,
              action='store_true',
              help="--hotbins: find hot bins from time-scrunched data and replace them "
              "in every sub-int. [default = left to config, i.e. off]")
    parser.add_argument("-rs", "--rotation-source", dest='rotation_source', default=None,
              choices=['none', 'fit', 'predicted'],
              help="How the template is rotated into phase with the data before the "
              "amplitude fit/subtraction. 'fit' (default, original MeerGuard/"
              "coast_guard behaviour): fit a single global phase (and amplitude) "
              "offset against the band-integrated profile; pair with "
              "--rotation-fit-dm to also fit a per-channel residual-DM correction. "
              "'none': no rotation at all (coast_guard's architecture -- combine "
              "with -mm off to reproduce coast_guard exactly). 'predicted': phase 3, "
              "ephemeris-predicted rotation -- not yet implemented, raises. "
              "[default = left to config, i.e. 'fit']")
    parser.add_argument("-rdm", "--rotation-fit-dm", dest='rotation_fit_dm',
              action='store_true', default=False,
              help="Only meaningful with --rotation-source fit (the default). Also "
              "fit a single residual dispersion measure (DeltaDM) jointly with the "
              "global phase, against the full, channel-resolved, time-scrunched "
              "archive, and apply the resulting continuous per-channel delay to each "
              "channel's own template row before the amplitude fit/subtraction -- the "
              "fix for residual DM drift left over from an out-of-date dedispersion "
              "DM. Requires --rotation-dm-search-range. [default = off]")
    parser.add_argument("-rdmr", "--rotation-dm-search-range", type=float,
              dest="rotation_dm_search_range", default=None,
              help="Half-width (pc/cm^3, the search is bounded to +/- this value "
              "around zero) for the --rotation-fit-dm search. No safe universal "
              "default -- how far the real DM can plausibly have drifted from the "
              "nominal ephemeris value is dataset-dependent. Required when "
              "--rotation-fit-dm is given.")
    parser.add_argument("-rdmdiag", "--rotation-dm-diagnostic", dest='rotation_dm_diagnostic',
              action='store_true', default=False,
              help="Only meaningful with --rotation-fit-dm. Also print the raw fit "
              "inputs (channel count, frequency range, reference frequency, folding "
              "period) and a diagnostic scan of the fit's objective across an evenly-"
              "spaced grid spanning --rotation-dm-search-range -- use this to sanity-"
              "check a fit result that looks wrong, e.g. one that lands exactly on "
              "+/-rotation-dm-search-range regardless of how wide that range is. Not "
              "for routine use -- it re-runs the inner amp/phase fit ~40 extra times "
              "per cleaning iteration. [default = off]")

    args = parser.parse_args()
    archive_paths = args.archive_paths
    template_path = args.template_path
    chan_thresh = args.chan_thresh
    subint_thresh = args.subint_thresh
    badchantol = args.badchantol
    badsubtol = args.badsubtol
    output_name = args.output_name
    extension = args.extension
    plot = args.plot
    output_path = args.output_path
    aggressive = args.aggressive
    iterations = args.iterations
    piecewise_scale = args.piecewise_scale
    config_path = args.config_path
    mask_mode = args.mask_mode
    protect_thresh = args.protect_thresh
    protect_min_subints = args.protect_min_subints
    stat_aggregation = args.stat_aggregation
    gaussian_mad_scaling = args.gaussian_mad_scaling
    amp_fit_mode = args.amp_fit_mode
    stat_bscrunch = args.stat_bscrunch
    hotbins = args.hotbins
    hotbins_thresh = args.hotbins_thresh
    hotbins_fscrunchfirst = args.hotbins_fscrunchfirst
    hotbins_tscrunchfirst = args.hotbins_tscrunchfirst
    hotbins_onpulse = (_parse_phase_fraction_pairs(args.hotbins_onpulse)
                       if args.hotbins_onpulse is not None else None)
    rotation_source = args.rotation_source
    rotation_fit_dm = args.rotation_fit_dm
    rotation_dm_search_range = args.rotation_dm_search_range
    rotation_dm_diagnostic = args.rotation_dm_diagnostic

    if rotation_fit_dm and rotation_dm_search_range is None:
        parser.error("--rotation-fit-dm requires --rotation-dm-search-range.")

    #raise error if user tries to write multiple input files to one output name
    #have to use extension for that option
    if output_name is not None and len(archive_paths) > 1:
        parser.error(
        "-o cannot be used with multiple files. Your options are:"
        "1. Use the -e option to replace extensions on each file."
        "2. Use default output file names."
        "3. Run on one archive file at a time."
        )

    #make sure there's either -o or -e, not both
    if output_name is not None and extension is not None:
        parser.error(
            "-o and -e cannot be used together. "
            "Please make your mind up... :)"
        )
    # Resolve the cleaning thresholds. When --aggressive is given, any
    # threshold the user did NOT set explicitly on the command line falls
    # back to the documented aggressive value; otherwise it falls back to the
    # normal default. Explicit user overrides are preserved either way.

    if aggressive:
        threshold_defaults = {'chan_thresh': 5.0, 'subint_thresh': 5.0,
                              'badchantol': 0.8, 'badsubtol': 0.8}
    else:
        threshold_defaults = {'chan_thresh': 7.0, 'subint_thresh': 7.0,
                              'badchantol': 0.95, 'badsubtol': 0.95}


    defer_to_config = (config_path is not None) and not aggressive

    if chan_thresh is None and not defer_to_config:
        chan_thresh = threshold_defaults['chan_thresh']
    if subint_thresh is None and not defer_to_config:
        subint_thresh = threshold_defaults['subint_thresh']
    if badchantol is None and not defer_to_config:
        badchantol = threshold_defaults['badchantol']
    if badsubtol is None and not defer_to_config:
        badsubtol = threshold_defaults['badsubtol']

    #grab custom config values if sent in with -C
    if config_path is not None:

        if config_path in ('UHF', 'uhf'):
            config_path = os.path.join(config.base_config_dir, 'receivers', 'UHF_4K_MeerKAT.cfg')
        elif config_path in ('L', 'Lband', 'L-band'):
            config_path = os.path.join(config.base_config_dir, 'receivers', 'L-band_4K_MeerKAT.cfg')
        elif config_path in ('UWL', 'uwl'):
            config_path = os.path.join(config.base_config_dir, 'receivers', 'UWL_3K_Murriyang.cfg')
        elif config_path in ('HBA', 'hba'):
            config_path = os.path.join(config.base_config_dir, 'receivers', 'HBA_LOFAR.cfg')

        config_overrides = config.read_file(config_path, required=True)
        cfg_obj = config.cfg.get()
        for key, val in config_overrides.items():
            cfg_obj.set_override_config(key, val)

    for archive_path in archive_paths:
        print("Processing archive: {0}".format(archive_path))


        # Load an Archive file
        loaded_archive = ps.Archive_load(archive_path)
        archive_path_dir, archive_name = os.path.split(loaded_archive.get_filename())
        archive_name_pref, _ = os.path.splitext(archive_name)
        archive_name_suff = "".join(archive_name.split('.')[1:])

        # Renaming archive file with statistical thresholds
        if output_name is not None:
            out_name = output_name
        elif extension is not None:
            out_name = "{0}.{1}".format(archive_name_pref, extension)
        else:
            out_name = "{0}_ch{1}_sub{2}.ar".format(
                archive_name_pref,
                chan_thresh if chan_thresh is not None else "cfg",
                subint_thresh if subint_thresh is not None else "cfg")

        apply_rcvrstd_cleaner(loaded_archive)
        if hotbins:
            apply_hotbins_cleaner(loaded_archive, threshold=hotbins_thresh,
                                  fscrunchfirst=hotbins_fscrunchfirst,
                                  tscrunchfirst=hotbins_tscrunchfirst,
                                  onpulse_phase=hotbins_onpulse)
        apply_surgical_cleaner(loaded_archive, template_path, cthresh=chan_thresh, sthresh=subint_thresh,
                              plot=plot, aggressive=aggressive, iterations=iterations,
                              piecewise_scale=piecewise_scale, mask_mode=mask_mode,
                              protect_thresh=protect_thresh, protect_min_subints=protect_min_subints,
                              stat_aggregation=stat_aggregation,
                              gaussian_mad_scaling=gaussian_mad_scaling,
                              amp_fit_mode=amp_fit_mode, stat_bscrunch=stat_bscrunch,
                              rotation_source=rotation_source, rotation_fit_dm=rotation_fit_dm,
                              rotation_dm_search_range=rotation_dm_search_range,
                              rotation_dm_diagnostic=rotation_dm_diagnostic)
        apply_bandwagon_cleaner(loaded_archive, badchantol=badchantol, badsubtol=badsubtol)

        # Unload the Archive file
        out_name = os.path.join(output_path, out_name)
        print("Unloading the cleaned archive: {0}".format(out_name))
        loaded_archive.unload(str(out_name))  # need to typecast to str here because otherwise Python converts to a unicode string which the PSRCHIVE library can't parse
