"""Visible-part contract: a confirmed object too close/large to fit the view (flooded-original-spawn-19)."""
import numpy as np
import pytest

from vision_ros2.feature_grounding import localize_visible_part
from test_visible_part_contract import contract, partial

K = np.array([[100., 0, 100], [0, 100, 60], [0, 0, 1]])
KW = dict(world_frame='map', image_stamp_ns=123, depth_stamp_ns=123)


def close_hull(seed_depth=4.6, hull_depth=None):
    """200x120 view; a hull fills the top-left 80%x60% at 4-7 m; the mapped seed is a small patch on it."""
    depth = np.full((120, 200), 3.0)                      # foreground ground below the hull
    rows = np.arange(72)[:, None]
    # Planks/ribs: 0.3 m steps exceed the 0.15 m surface-growth step, so the seed's surface
    # cannot spread over the whole hull (the real failure mode).
    depth[:72, :160] = 4.0 + .3*(rows//6) if hull_depth is None else hull_depth
    seed = np.zeros_like(depth, bool); seed[10:40, 60:110] = True
    depth[10:40, 60:110] = seed_depth
    return seed, depth


def cropped(a):
    a.update(localization_kind='whole_object', feature_visibility='partial', target_bbox=[0., 0., .8, .6])
    return a


def test_cropped_confirmed_object_is_grounded_on_its_measured_seed_surface():
    seed, depth = close_hull()
    result = localize_visible_part(cropped(partial(contract())), seed, depth, K, np.eye(3), np.zeros(3), **KW)
    assert result['supported'] and result['fill_exception'] == 'cropped_visible_part'
    assert result['reason'] == 'measured_visible_part'
    assert result['feature_location']['supported_pixels'] >= 400


def test_foreground_patch_cannot_borrow_a_farther_object_identity():
    seed, depth = close_hull(seed_depth=1.5)              # seed far nearer than the boxed surface
    assert not localize_visible_part(cropped(partial(contract())), seed, depth, K, np.eye(3), np.zeros(3), **KW)['supported']


def test_seed_outside_the_identified_box_is_rejected():
    seed, depth = close_hull()
    a = cropped(partial(contract())); a['target_bbox'] = [.0, .0, .25, .6]   # box excludes most of the seed
    assert not localize_visible_part(a, seed, depth, K, np.eye(3), np.zeros(3), **KW)['supported']


def test_hollow_or_sparse_box_depth_is_not_a_cropped_surface():
    seed, depth = close_hull()
    depth[:72, :160][::2, :] = np.nan                     # box only ~50% measured
    assert not localize_visible_part(cropped(partial(contract())), seed, depth, K, np.eye(3), np.zeros(3), **KW)['supported']


@pytest.mark.parametrize('field,value', [('feature_visibility', 'fully_visible'), ('localization_kind', 'object_part')])
def test_exception_only_for_partial_whole_object(field, value):
    seed, depth = close_hull()
    a = cropped(partial(contract())); a[field] = value
    result = localize_visible_part(a, seed, depth, K, np.eye(3), np.zeros(3), **KW)
    assert result.get('fill_exception') != 'cropped_visible_part'


def test_unverified_identity_still_cannot_complete():
    seed, depth = close_hull()
    a = cropped(partial(contract())); a['target_identity']['status'] = 'unknown'
    assert not localize_visible_part(a, seed, depth, K, np.eye(3), np.zeros(3), **KW)['supported']
