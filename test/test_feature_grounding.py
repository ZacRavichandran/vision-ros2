from copy import deepcopy
import numpy as np
import pytest

from vision_ros2.feature_grounding import localize_requested_feature, scene_entity_visible
from vision_ros2.text_evidence import candidate_view_prompt, normalize_text_boxes
from vision_ros2.vlm.ollama import verification_schema


def scene():
    seed = np.ones((40, 60), bool)
    depth = np.full(seed.shape, 2.)
    k = np.array([[200., 0., 30.], [0., 200., 20.], [0., 0., 1.]])
    answer = dict(localization_kind='object_part', verdict='satisfied', candidate_match=True,
        view_adequacy='adequate', target_identity=dict(status='supported', evidence='Visible feature'),
        parent_identity=dict(status='supported', evidence='Visible parent object'),
        feature_visibility='fully_visible', observed_entity='requested feature',
        parent_bbox=[0., 0., 1., 1.], target_bbox=[.3, .3, .7, .7])
    return answer, seed, depth, k


def call(answer, seed, depth, k, **kw):
    return localize_requested_feature(answer, seed, depth, k,
        kw.pop('rotation', np.eye(3)), np.zeros(3), world_frame='map',
        image_stamp_ns=123, depth_stamp_ns=kw.pop('depth_stamp_ns', 123), **kw)


def test_small_feature_is_anchored_by_parent_and_has_its_own_measured_location():
    answer, seed, depth, k = scene()
    # Only 16% of the parent patch lies in this feature, but its own pixels all
    # belong to the grounded parent. Reporting the parent centroid is incorrect.
    result = call(answer, seed, depth, k)
    assert result['supported'] and result['parent']['support_coverage'] == 1.
    assert result['feature_fraction'] == 1.
    location = result['feature_location']
    assert location['frame_id'] == 'map' and location['supported_pixels'] == 16*24
    shifted = call(answer, seed, depth, k, crop_origin=(12, 7))['feature_location']
    np.testing.assert_allclose([shifted['x_m']-location['x_m'], shifted['y_m']-location['y_m']], [.12, .07])


def test_sparse_parent_seed_requires_connected_parent_and_feature_surfaces():
    answer, _, depth, k = scene()
    seed = np.zeros(depth.shape, bool)
    seed[13:23, 22:32] = True  #100pixels,4.2% of the parent, all on one surface.
    result = call(answer, seed, depth, k)
    assert result['supported'] and result['parent']['support_fraction'] >= .5
    # A separate background doorway may not borrow the seed's parent identity.
    depth[12:28, 18:42] = 6.
    result = call(answer, seed, depth, k)
    assert not result['supported'] and result['reason'] == 'parent_surface_not_dominant'
    depth[:] = 2.
    seed[:] = False; seed[:2, :10] = True
    assert call(answer, seed, depth, k)['reason'] == 'parent_not_anchored'


@pytest.mark.parametrize('change', [
    dict(verdict='unknown'), dict(candidate_match=False), dict(view_adequacy='inadequate'),
    dict(feature_visibility='partial'), dict(observed_entity=''),
    dict(target_identity=dict(status='unknown', evidence='Unresolved')),
    dict(parent_identity=dict(status='supported', evidence='')),
    dict(localization_kind='whole_object'), dict(parent_bbox=[0., 0., .1, .1]),
    dict(target_bbox=[0., .2, .8, .8]), dict(target_bbox=[.2, .2, float('nan'), .8]),
])
def test_unresolved_semantics_clipping_or_unassociated_parent_cannot_approve(change):
    answer, seed, depth, k = scene()
    answer.update(change)
    assert not call(answer, seed, depth, k)['supported']


def test_dense_foreground_cannot_claim_a_separate_background_feature():
    answer, seed, depth, k = scene()
    depth[:, 38:] = 6.
    seed[:, 38:] = False
    # Foreground is the majority even in the interior box. Its unrelated
    # background component is independently supported by more than24 pixels.
    answer['target_bbox'] = [.1, .1, .9, .9]
    result = call(answer, seed, depth, k)
    assert not result['supported'] and result['reason'] == 'competing_feature_surface'
    answer['target_bbox'] = [.7, .2, .9, .8]
    assert not call(answer, seed, depth, k)['supported']


def test_missing_depth_calibration_and_bad_transform_fail_without_filling_holes():
    answer, seed, depth, k = scene()
    assert not call(answer, seed, np.full(depth.shape, np.nan), k)['supported']
    assert not call(answer, seed, depth, np.zeros((3, 3)))['supported']
    assert not call(answer, seed, depth, k, rotation=np.zeros((3, 3)))['supported']
    assert not call(answer, seed, depth, k, crop_origin=(0,))['supported']
    assert not call(answer, seed, depth, k, depth_stamp_ns=100_000_123)['supported']
    depth[15:18, 25:28] = np.nan
    result = call(answer, seed, depth, k)
    assert result['supported'] and result['feature_pixels'] == 16*24-9


def test_clipped_entity_guard_also_applies_to_whole_object_scene_context():
    answer, seed, _, _ = scene()
    answer.update(localization_kind='whole_object', target_bbox=[.517, 0., .762, .508])
    assert scene_entity_visible(answer, seed.shape)['reason'] == 'requested_entity_clipped'


def test_schema_and_coordinate_conversion_are_scoped_to_unsegmented_context():
    quality = dict(candidate_bbox=[.1, .1, .9, .9], touches_image_edge=False)
    normal = candidate_view_prompt(dict(crop_quality=quality), 1000)
    assert 'parent_bbox' not in verification_schema(normal)['properties']
    context = candidate_view_prompt(dict(crop_quality=dict(quality, uses_scene_context=True),
        depth_association='map_support_not_instance_identity'), 1000)
    schema = verification_schema(context)
    assert all(k in schema['required'] for k in ['parent_bbox', 'feature_visibility', 'localization_kind'])
    raw = dict(parent_bbox=[100, 100, 900, 900], target_bbox=[300, 300, 600, 600])
    original = deepcopy(raw)
    assert normalize_text_boxes(raw, 1000)['parent_bbox'] == [.1, .1, .9, .9]
    assert raw == original


def test_partial_requested_entity_cannot_establish_completion_or_suppress_clarification():
    from vision_ros2.text_evidence import association_clarification_needed, consistent_verification
    answer, seed, _, _ = scene()
    answer['feature_visibility'] = 'partial'
    assert association_clarification_needed(answer, seed)
    assert consistent_verification(answer)['verdict'] == 'unknown'
    assert answer['verdict'] == 'satisfied'  # Do not mutate the archived raw answer.
    answer['feature_visibility'] = 'fully_visible'
    assert not association_clarification_needed(answer, seed)
    assert consistent_verification(answer)['verdict'] == 'satisfied'


def test_context_prompt_distinguishes_parent_clipping_from_feature_visibility():
    quality = dict(candidate_bbox=[.1, 0., .9, .9], touches_image_edge=True,
                   uses_scene_context=True)
    context = candidate_view_prompt(dict(crop_quality=quality,
        depth_association='map_support_not_instance_identity'), 1000)
    assert 'a clipped parent does not establish that its feature is clipped' in context
    fields = list(verification_schema(context)['properties'])
    assert fields.index('observed_entity') < fields.index('parent_bbox') < fields.index('target_bbox')
    # Existing segmented-object requests keep their original field order.
    ordinary = verification_schema('MISSION_VERIFICATION_V2\nIs the valve open?')
    assert list(ordinary['properties'])[:2] == ['candidate_association', 'target_bbox']
