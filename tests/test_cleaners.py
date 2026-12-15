"""Unit tests for coast_guard.cleaners registration and config plumbing.

These exercise cleaner registration, instantiation, and configuration-string
parsing. The actual RFI-excision logic (_clean methods) needs a live psrchive
Archive and is covered by integration tests, not here.

Note: importing this package pulls in coast_guard.cleaners.surgical which does
``import psrchive`` at module scope -- the conftest psrchive stub makes that
succeed.

Bug-fixes that require a live psrchive Archive are NOT unit-tested here (they
would need brittle mocks of the C-extension). They are exercised by integration
testing instead:
  * rcvrstd inclusive channel-interval zap (range(lochan, hichan + 1)).
  * bandwagon divide-by-zero guard for a fully-masked archive.
  * surgical fully-zeroed-profile detection (~data.any(axis=2)) and the
    per-cell mask assignment (data.mask[ii, jj, :] = True).
"""
import pytest

from coast_guard import cleaners
from coast_guard import errors
from coast_guard.cleaners import config_types


class TestRegistration:
    def test_registered_cleaners_list(self):
        assert set(cleaners.registered_cleaners) == \
            {'hotbins', 'surgical', 'rcvrstd', 'bandwagon'}

    def test_load_unknown_raises(self):
        with pytest.raises(errors.UnrecognizedValueError):
            cleaners.load_cleaner('does-not-exist')

    @pytest.mark.parametrize('name', ['hotbins', 'surgical', 'rcvrstd', 'bandwagon'])
    def test_load_returns_instance_with_matching_name(self, name):
        cleaner = cleaners.load_cleaner(name)
        assert isinstance(cleaner, cleaners.BaseCleaner)
        assert cleaner.name == name


class TestBaseCleaner:
    def test_clean_not_implemented(self):
        cleaner = cleaners.BaseCleaner()
        with pytest.raises(NotImplementedError):
            cleaner._clean(object())


class TestConfigurationsParsing:
    def test_parse_float_param(self):
        cleaner = cleaners.load_cleaner('bandwagon')
        cleaner.parse_config_string('badchantol=0.5,badsubtol=0.9')
        assert cleaner.configs['badchantol'] == pytest.approx(0.5)
        assert cleaner.configs['badsubtol'] == pytest.approx(0.9)

    def test_parse_via_attribute_access(self):
        cleaner = cleaners.load_cleaner('hotbins')
        cleaner.parse_config_string('threshold=7')
        # __getattr__ delegates to __getitem__
        assert cleaner.configs.threshold == pytest.approx(7.0)

    def test_parse_bool_and_intpairlist(self):
        cleaner = cleaners.load_cleaner('hotbins')
        cleaner.parse_config_string('fscrunchfirst=true,onpulse=10:20;30:40')
        assert cleaner.configs['fscrunchfirst'] is True
        assert cleaner.configs['onpulse'] == [(10, 20), (30, 40)]


class TestAddParam:
    def test_duplicate_name_raises(self):
        configs = cleaners.Configurations()
        configs.add_param('foo', config_types.IntVal)
        with pytest.raises(ValueError):
            configs.add_param('foo', config_types.IntVal)

    def test_non_configtype_raises(self):
        configs = cleaners.Configurations()

        class NotAConfigType:
            pass

        with pytest.raises(ValueError):
            configs.add_param('bar', NotAConfigType)

    def test_alias_normalisation(self):
        configs = cleaners.Configurations()
        configs.add_param('threshold', config_types.FloatVal, aliases=['thresh'])
        # Setting via the alias should populate the normalised key.
        configs['thresh'] = '3.5'
        assert configs['threshold'] == pytest.approx(3.5)


class TestConfigurationsToString:
    def test_to_string_round_trip(self):
        # Exercises Configurations.to_string(), which previously used the
        # Python-2-only dict.iteritems() and crashed on Python 3.
        configs = cleaners.Configurations()
        configs.add_param('alpha', config_types.IntVal)
        configs.add_param('beta', config_types.FloatVal)
        configs['alpha'] = '5'
        configs['beta'] = '2.5'
        # Sorted, normalised '<param>=<val>,...' string.
        assert configs.to_string() == 'alpha=5,beta=2.5'

    def test_str_delegates_to_to_string(self):
        configs = cleaners.Configurations()
        configs.add_param('alpha', config_types.IntVal)
        configs['alpha'] = '7'
        assert str(configs) == 'alpha=7'

    def test_cleaner_get_config_string(self):
        # BaseCleaner.get_config_string() routes through to_string(); make
        # sure a real cleaner's config serialises without error.
        cleaner = cleaners.load_cleaner('bandwagon')
        cfgstr = cleaner.get_config_string()
        assert 'badchantol=' in cfgstr
        assert 'badsubtol=' in cfgstr


class TestSurgicalPiecewiseConfigResolution:
    """Regression: the optional piecewise-scaling params must resolve even
    when a receiver/custom config overrides ``surgical_default_params``
    without listing them.

    Reproduces the ``-C UHF/UWL/L`` path: ``set_override_config`` replaces
    ``surgical_default_params`` with a receiver string that has no
    ``piecewise_scale``/``subint_mad_numpieces`` keys. Previously the cleaner
    never set them and reading them in ``_clean`` raised ``KeyError``; now they
    default to feature-off but a config may still enable them.
    """

    # A receiver-style config string WITHOUT the new piecewise keys.
    _RECEIVER = ("template=None,chan_breakpoints=None,chan_numpieces=1,"
                 "chan_order=1,chanthresh=5,subint_breakpoints=None,"
                 "subint_numpieces=8;16,subint_order=2;1,subintthresh=5,"
                 "plot=None")

    def _load_with_override(self, override_string):
        from coast_guard import config
        cfg = config.cfg.get()
        cfg.clear_overrides()
        cfg.set_override_config('surgical_default_params', override_string)
        try:
            return cleaners.load_cleaner('surgical')
        finally:
            cfg.clear_overrides()

    def test_defaults_when_config_omits_them(self):
        c = self._load_with_override(self._RECEIVER)
        # No KeyError, and the safe (feature-off) defaults are in place.
        assert c.configs.piecewise_scale is False
        assert c.configs.subint_mad_numpieces is None
        # The receiver's own params still took effect.
        assert c.configs.subint_numpieces == [8, 16]

    def test_config_can_enable_piecewise(self):
        c = self._load_with_override(
            self._RECEIVER + ",piecewise_scale=True,subint_mad_numpieces=16")
        assert c.configs.piecewise_scale is True
        assert c.configs.subint_mad_numpieces == 16

    def test_shipped_uwl_config_enables_piecewise(self):
        # The shipped UWL receiver config (loaded via -C UWL) should turn
        # piecewise MAD scaling on by default.
        import os
        from coast_guard import config
        uwl_path = os.path.join(config.base_config_dir, 'receivers',
                                'UWL_3K_Murriyang.cfg')
        overrides = config.read_file(uwl_path, required=True)
        c = self._load_with_override(overrides['surgical_default_params'])
        assert c.configs.piecewise_scale is True
        assert c.configs.subint_mad_numpieces == 16


class TestSurgicalMaskModeConfigResolution:
    """Regression: mask_mode/protect_thresh/stat_aggregation/
    gaussian_mad_scaling/rotation_source/rotation_fit_dm/
    rotation_dm_search_range/rotation_dm_diagnostic must resolve to
    MeerGuard-identical defaults
    even when a receiver/custom config overrides ``surgical_default_params``
    without listing them -- same KeyError hazard, and same fix, as
    TestSurgicalPiecewiseConfigResolution above.

    Note: rotation_fit_dm's actual *validation* (raising when
    rotation_source='predicted', or when rotation_fit_dm=True without
    rotation_dm_search_range set) happens inside _clean(), which needs a
    live psrchive Archive -- that is integration-test scope, not covered
    here (see the module docstring). Only config *resolution* (does the
    param come back with the right value/type) is unit-tested below.
    """

    _RECEIVER = ("template=None,chan_breakpoints=None,chan_numpieces=1,"
                 "chan_order=1,chanthresh=5,subint_breakpoints=None,"
                 "subint_numpieces=8;16,subint_order=2;1,subintthresh=5,"
                 "plot=None")

    def _load_with_override(self, override_string):
        from coast_guard import config
        cfg = config.cfg.get()
        cfg.clear_overrides()
        cfg.set_override_config('surgical_default_params', override_string)
        try:
            return cleaners.load_cleaner('surgical')
        finally:
            cfg.clear_overrides()

    def test_fresh_cleaner_defaults_reproduce_meerguard(self):
        # No config overrides at all -- the plain default.cfg path.
        c = cleaners.load_cleaner('surgical')
        assert c.configs.mask_mode == 'exclude'
        assert c.configs.protect_thresh == pytest.approx(8.0)
        assert c.configs.protect_min_subints == 4
        assert c.configs.stat_aggregation == 'mean'
        assert c.configs.gaussian_mad_scaling is True
        assert c.configs.amp_fit_mode == 'per_cell'
        assert c.configs.stat_bscrunch == 1
        assert c.configs.rotation_source == 'fit'
        assert c.configs.rotation_fit_dm is False
        assert c.configs.rotation_dm_search_range is None
        assert c.configs.rotation_dm_diagnostic is False

    def test_defaults_when_config_omits_them(self):
        c = self._load_with_override(self._RECEIVER)
        assert c.configs.mask_mode == 'exclude'
        assert c.configs.protect_thresh == pytest.approx(8.0)
        assert c.configs.protect_min_subints == 4
        assert c.configs.stat_aggregation == 'mean'
        assert c.configs.gaussian_mad_scaling is True
        assert c.configs.amp_fit_mode == 'per_cell'
        assert c.configs.stat_bscrunch == 1
        assert c.configs.rotation_source == 'fit'
        assert c.configs.rotation_fit_dm is False
        assert c.configs.rotation_dm_search_range is None
        assert c.configs.rotation_dm_diagnostic is False
        # The receiver's own params still took effect.
        assert c.configs.subint_numpieces == [8, 16]

    def test_config_can_override_each_new_param(self):
        c = self._load_with_override(
            self._RECEIVER + ",mask_mode=protect,protect_thresh=5.0,"
                             "protect_min_subints=2,"
                             "stat_aggregation=median,gaussian_mad_scaling=False,"
                             "amp_fit_mode=pooled,stat_bscrunch=4,"
                             "rotation_source=none,rotation_fit_dm=True,"
                             "rotation_dm_search_range=0.05,"
                             "rotation_dm_diagnostic=True")
        assert c.configs.mask_mode == 'protect'
        assert c.configs.protect_thresh == pytest.approx(5.0)
        assert c.configs.protect_min_subints == 2
        assert c.configs.stat_aggregation == 'median'
        assert c.configs.gaussian_mad_scaling is False
        assert c.configs.amp_fit_mode == 'pooled'
        assert c.configs.stat_bscrunch == 4
        assert c.configs.rotation_source == 'none'
        assert c.configs.rotation_fit_dm is True
        assert c.configs.rotation_dm_search_range == pytest.approx(0.05)
        assert c.configs.rotation_dm_diagnostic is True

    def test_shipped_uwl_config_keeps_meerguard_mask_defaults(self):
        # UWL's receiver config turns piecewise_scale on but says nothing
        # about mask_mode/stat_aggregation/gaussian_mad_scaling/amp_fit_mode/
        # stat_bscrunch/rotation_source/rotation_fit_dm/
        # rotation_dm_search_range -- those must still resolve to the
        # MeerGuard-identical defaults, not KeyError.
        import os
        from coast_guard import config
        uwl_path = os.path.join(config.base_config_dir, 'receivers',
                                'UWL_3K_Murriyang.cfg')
        overrides = config.read_file(uwl_path, required=True)
        c = self._load_with_override(overrides['surgical_default_params'])
        assert c.configs.mask_mode == 'exclude'
        assert c.configs.stat_aggregation == 'mean'
        assert c.configs.gaussian_mad_scaling is True
        assert c.configs.amp_fit_mode == 'per_cell'
        assert c.configs.stat_bscrunch == 1
        assert c.configs.rotation_source == 'fit'
        assert c.configs.rotation_fit_dm is False
        assert c.configs.rotation_dm_search_range is None
        assert c.configs.rotation_dm_diagnostic is False
