"""Amendment 54: a verified object whose map outline mixes it with a neighbour (flooded-jackal-v2-21)."""
import numpy as np

from vision_ros2.decision_reason import decision_summary
from vision_ros2.feature_grounding import localize_visible_part
from test_visible_part_contract import contract, partial

K = np.array([[100., 0, 100], [0, 100, 60], [0, 0, 1]])
KW = dict(world_frame='map', image_stamp_ns=123, depth_stamp_ns=123)


def boat_and_tree(tree_seed_share=.55):
    """200x120 view. A boat (planks step 0.3 m, so it splits into pieces) fills the
    box at ~10 m; a narrow tree trunk at 8 m stands inside the box. The map outline
    covers part of one boat plank band and most of the trunk, so its own depth
    surface is ambiguous (the real v2-21 failure)."""
    depth = np.full((120, 200), 30.)                       # far background
    depth[:80, :160] = 10.0 + .3*(np.arange(80)[:, None]//20)  # boat bands at 10.0..10.9 m
    depth[:80, 120:135] = 8.0                               # tree trunk inside the box
    seed = np.zeros_like(depth, bool)
    trunk_rows = int(60*tree_seed_share)
    seed[0:trunk_rows, 120:135] = True                      # outline over the trunk
    seed[0:20, 60:80] = True                                # and over one boat band
    return seed, depth


def boxed(a, box=(0., 0., .8, .667)):
    a.update(localization_kind='whole_object', feature_visibility='partial', target_bbox=list(box))
    return a


def run(seed, depth, kind='object', answer=None):
    answer = answer or boxed(partial(contract()))
    return localize_visible_part(answer, seed, depth, K, np.eye(3), np.zeros(3), candidate_kind=kind, **KW)


def test_mixed_outline_is_grounded_on_the_largest_surface_holding_the_outline():
    seed, depth = boat_and_tree()
    result = run(seed, depth)
    assert result['supported'] and result['fill_exception'] == 'model_box_component'
    assert result['reason'] == 'measured_visible_part' and result['basis'] == 'visible_part_registered_depth'
    # Located on the boat band (10 m), not the trunk (8 m).
    assert 9.5 < result['feature_location']['z_m'] < 10.5
    assert result['model_box_component']['surfaces_holding_seed'] >= 2


def test_rule_is_not_applied_without_an_object_candidate_kind():
    seed, depth = boat_and_tree()
    assert not run(seed, depth, kind='surface')['supported']
    assert not run(seed, depth, kind=None)['supported']


def test_outline_mostly_outside_the_model_box_is_rejected():
    seed, depth = boat_and_tree()
    seed[:, :] = False; seed[85:115, 150:190] = True; seed[0:5, 60:70] = True   # mostly outside the box
    assert not run(seed, depth)['supported']


def test_surface_too_small_for_its_box_is_rejected():
    depth = np.full((120, 200), 30.); depth[:80, :160] = 10.0 + .3*(np.arange(160)[None, :]//4)  # 0.3 m steps every 4 px
    seed = np.zeros_like(depth, bool); seed[0:20, 60:64] = True
    assert not run(seed, depth)['supported']


def test_foreground_patch_cannot_borrow_a_farther_boxed_object():
    depth = np.full((120, 200), 30.); depth[:80, :160] = 10.0 + .3*(np.arange(80)[:, None]//20)
    seed = np.zeros_like(depth, bool); seed[10:40, 60:110] = True
    depth[10:40, 60:110] = 2.0                               # a near patch credited with the far boat
    assert not run(seed, depth)['supported']


def test_decision_reason_separates_outline_mismatch_from_not_seeing_the_target():
    seen = boxed(partial(contract()))
    mismatch = decision_summary(dict(seen, verdict='unknown', candidate_match=False, view_adequacy='inadequate'),
                                seen, dict(candidate_localization=dict(supported=False, reason='candidate_localization_mismatch')))
    assert mismatch['reason'] == 'rejected_outline_mismatch'
    wrong = dict(seen, target_identity=dict(status='contradicted', evidence='A doorway, not a boat.'),
                 observed_entity='building doorway')
    assert decision_summary(dict(wrong, verdict='unknown'), wrong, {})['reason'] == 'rejected_wrong_object'
    corrected = decision_summary(dict(seen, verdict='satisfied'), seen,
                                 dict(candidate_localization=dict(supported=True, fill_exception='model_box_component')))
    assert corrected['reason'] == 'accepted_outline_corrected'
