from copy import deepcopy
import math

import numpy as np
import pytest

from vision_ros2.view_centering import centering_hint


def capture(side='left'):
    answer = dict(verdict='unknown', candidate_match=True, localization_kind='whole_object',
        feature_visibility='partial', target_identity=dict(status='supported'),
        candidate_association='one_identifiable_object',
        target_bbox=[0, .2, .4, .8] if side == 'left' else [.6, .2, 1, .8])
    grounding = dict(bbox_xyxy=[0, 0, 200, 100],
                     candidate_localization=dict(supported=True))
    # Optical z faces body/world x; optical x points right (world -y).
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])
    return dict(answer=answer, grounding=grounding,
        candidate_mask=np.ones((100, 200), bool), depth=np.full((100, 200), 10.),
        intrinsics=[100, 0, 100, 0, 100, 50, 0, 0, 1], rotation=rotation,
        translation=[0, 0, 1], capture_pose=dict(frame_id='odom', position=[0, 0, 0],
            quaternion_xyzw=[0, 0, 0, 1]), world_frame='odom',
        image_stamp_ns=10_000_000_000, depth_stamp_ns=10_000_000_000)


@pytest.mark.parametrize('side,sign', [('left', 1), ('right', -1)])
def test_registered_pixels_supply_world_point_without_changing_verdict(side, sign):
    args = capture(side); before = deepcopy(args['answer'])
    hint = centering_hint(**args)
    assert hint['point_xyz'][0] == 10 and sign*hint['point_xyz'][1] > 0
    assert hint['supported_pixels'] == 4800
    assert hint['clipped_side'] == side and hint['camera_yaw_offset_rad'] == 0
    assert args['answer'] == before and args['answer']['verdict'] == 'unknown'


@pytest.mark.parametrize('bad', ['identity', 'association', 'part', 'interior', 'top',
    'full_width', 'full_visibility', 'satisfied', 'localization', 'candidate_match',
    'invalid_depth', 'sparse_depth', 'depth_time', 'body_frame', 'pose_missing',
    'bad_quaternion', 'bad_rotation', 'bad_intrinsics', 'nan_box', 'sparse_mask',
    'mask_size', 'crop_only_edge'])
def test_ineligible_or_mismatched_evidence_supplies_no_camera_advice(bad):
    a = capture()
    if bad == 'identity': a['answer']['target_identity']['status'] = 'unknown'
    if bad == 'association': a['answer']['candidate_association'] = 'ambiguous'
    if bad == 'part': a['answer']['localization_kind'] = 'object_part'
    if bad == 'interior': a['answer']['target_bbox'] = [.1, .2, .4, .8]
    if bad == 'top': a['answer']['target_bbox'][1] = 0
    if bad == 'full_width': a['answer']['target_bbox'][2] = 1
    if bad == 'full_visibility': a['answer']['feature_visibility'] = 'fully_visible'
    if bad == 'satisfied': a['answer']['verdict'] = 'satisfied'
    if bad == 'localization': a['grounding']['candidate_localization']['supported'] = False
    if bad == 'candidate_match': a['answer']['candidate_match'] = False
    if bad == 'invalid_depth': a['depth'][:] = np.nan
    if bad == 'sparse_depth': a['depth'][:] = 0; a['depth'][20, :23] = 10
    if bad == 'depth_time': a['depth_stamp_ns'] += 50_000_001
    if bad == 'body_frame': a['capture_pose']['frame_id'] = 'map'
    if bad == 'pose_missing': a['capture_pose'] = None
    if bad == 'bad_quaternion': a['capture_pose']['quaternion_xyzw'] = [0]*4
    if bad == 'bad_rotation': a['rotation'] *= 2
    if bad == 'bad_intrinsics': a['intrinsics'][0] = 0
    if bad == 'nan_box': a['answer']['target_bbox'][0] = float('nan')
    if bad == 'sparse_mask': a['candidate_mask'][:] = False
    if bad == 'mask_size': a['candidate_mask'] = np.ones((1, 1), bool)
    if bad == 'crop_only_edge':
        a['grounding']['bbox_xyxy'] = [10, 0, 190, 100]
        a['candidate_mask'] = np.ones((100, 180), bool)
    assert centering_hint(**a) is None


def test_nonforward_camera_mount_is_measured_instead_of_assumed():
    a = capture(); yaw = .4
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                   [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    a['rotation'] = rz @ a['rotation']
    hint = centering_hint(**a)
    assert hint['camera_yaw_offset_rad'] == pytest.approx(yaw)
    assert math.atan2(hint['point_xyz'][1], hint['point_xyz'][0])-yaw > 0


def mismatch_capture():
    a = capture()
    model = deepcopy(a['answer'])
    # vlm_node overrides after a seed/box localization mismatch.
    a['answer'].update(candidate_match=False, view_adequacy='inadequate', verdict='unknown')
    a['grounding']['candidate_localization'] = dict(supported=False, reason='candidate_localization_mismatch')
    a['model_answer'] = model
    return a


def test_clipped_whole_object_with_localization_mismatch_gets_bearing_only():
    a = mismatch_capture(); before = deepcopy(a['answer'])
    hint = centering_hint(**a)
    assert hint is not None and hint['localization_unresolved'] is True
    assert hint['basis'] == 'registered_depth_horizontal_clipping' and hint['clipped_side'] == 'left'
    # Never promotes: final answer untouched, still unknown and unmatched.
    assert a['answer'] == before and a['answer']['candidate_match'] is False
    assert centering_hint(**capture())['localization_unresolved'] is False


@pytest.mark.parametrize('bad', ['no_model', 'ambiguous', 'identity', 'part', 'full', 'reason',
                                 'satisfied', 'unverified', 'interior'])
def test_mismatch_exception_is_narrow(bad):
    a = mismatch_capture(); m = a['model_answer']
    if bad == 'no_model': a['model_answer'] = None
    if bad == 'ambiguous': m['candidate_association'] = 'ambiguous'
    if bad == 'identity': m['target_identity']['status'] = 'unknown'
    if bad == 'part': m['localization_kind'] = 'object_part'
    if bad == 'full': m['feature_visibility'] = 'fully_visible'
    if bad == 'reason': a['grounding']['candidate_localization']['reason'] = 'depth_unavailable'
    if bad == 'satisfied': a['answer']['verdict'] = 'satisfied'
    if bad == 'unverified': a['grounding']['identity_unverified'] = True
    if bad == 'interior': m['target_bbox'] = [.1, .2, .4, .8]
    assert centering_hint(**a) is None
