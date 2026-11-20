"""User-approved hollow whole-object exception to the 50% box-fill rule."""
import numpy as np
import pytest

from vision_ros2.text_evidence import _spanning_surface_exception, localized_candidate

H, W = 100, 200


def answer(**kw):
    a = dict(verdict='satisfied', feature_visibility='fully_visible', localization_kind='whole_object',
             candidate_match=True, candidate_association='one_identifiable_object',
             view_adequacy='adequate', target_identity=dict(status='supported'),
             target_bbox=[.1, .1, .9, .9])
    a.update(kw)
    return a


def hollow_outline():
    """An open-boat-like rim: thin outline spanning the box, ~10% fill."""
    m = np.zeros((H, W), bool)
    m[12:16, 22:178] = True; m[84:88, 22:178] = True
    m[12:88, 22:26] = True; m[12:88, 174:178] = True
    return m


def compact_patch():
    """Foreground patch occupying one corner of a box stretched over background."""
    m = np.zeros((H, W), bool)
    m[12:50, 22:90] = True
    return m


def check(a, surface):
    measured = localized_candidate(a, surface, minimum_support_fraction=.5)
    diag = dict(supported=True, reason='seeded_depth_component')
    return _spanning_surface_exception(a, surface, diag, measured)


def test_hollow_spanning_surface_is_accepted_and_labelled():
    a = answer(); r = check(a, hollow_outline())
    assert localized_candidate(a, hollow_outline(), minimum_support_fraction=.5)['supported'] is False
    assert r['supported'] is True and r['fill_exception'] == 'spanning_surface_whole_object'
    assert min(r['surface_span']) >= .65


def test_compact_patch_in_overlarge_box_is_rejected():
    r = check(answer(), compact_patch())
    assert r['supported'] is False and 'fill_exception' not in r


@pytest.mark.parametrize('field,value', [
    ('verdict', 'unknown'), ('feature_visibility', 'partial'), ('localization_kind', 'object_part'),
    ('candidate_match', False), ('candidate_association', 'ambiguous'), ('view_adequacy', 'inadequate'),
    ('target_identity', dict(status='unknown'))])
def test_exception_requires_every_model_condition(field, value):
    r = check(answer(**{field: value}), hollow_outline())
    assert r['supported'] is False


def test_unsupported_or_non_unique_surface_is_rejected():
    a = answer(); s = hollow_outline()
    measured = localized_candidate(a, s, minimum_support_fraction=.5)
    for diag in (dict(supported=False, reason='surface_seed_ambiguous'), dict(supported=True, reason='other')):
        assert _spanning_surface_exception(a, s, diag, measured)['supported'] is False


def test_surface_mostly_outside_box_is_rejected():
    # coverage < 0.5: most surface pixels lie outside the model box.
    s = np.zeros((H, W), bool); s[:, :] = True; s[10:90, 20:180] = False; s[12:16, 22:178] = True
    assert check(answer(), s)['supported'] is False
