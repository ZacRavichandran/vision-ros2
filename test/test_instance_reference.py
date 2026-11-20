"""Navigation changes appearance; history must not transfer a vehicle identity."""
from copy import deepcopy

import numpy as np
import pytest

from vision_ros2.instance_reference import InstanceReferenceHistory
from vision_ros2.vehicle_instances import CandidateMatchError, association_score, select_instance


def record(count=2, stamp=100_000_000, angle=0., identity='session:0'):
    feature = np.zeros(192)
    feature[:2] = [np.cos(angle), np.sin(angle)]
    x, y = np.meshgrid(np.linspace(-.3, .3, 8), np.linspace(-.3, .3, 8))
    return dict(id=identity, stamp_ns=stamp, observations=count, confirmed=True,
                label='truck', appearance=feature.tolist(),
                points=np.c_[x.ravel(), y.ravel(), np.ones(x.size)].tolist(),
                bbox=[2, 2, 18, 18])


def publication(item, **overrides):
    return dict(dict(schema='bridge_vehicle_instances_v1', frame_id='warty/odom',
                     tracker_session='session', stamp_ns=item['stamp_ns'], instances=[item]), **overrides)


def example(capacity=256):
    history = InstanceReferenceHistory(capacity=capacity)
    anchor = record()
    spec = dict(object_id=2, frame_id='warty/odom', support_xy=[[0., 0.]], resolution=1.,
                vehicle_required=True, visual_instance_id=anchor['id'], visual_instance=anchor)
    for step in range(1, 4):
        item = record(2 + step, 100_000_000 + step * 200_000_000, step * .3)
        history.observe(publication(item), 1_000_000_000)
    return history, spec


def test_gradual_view_change_refreshes_reference_then_requires_fresh_capture_match():
    history, spec = example()
    current = record(6, 1_000_000_000, 1.2)
    assert association_score(current, spec['visual_instance']) is None
    with pytest.raises(CandidateMatchError, match='graph_instance_conflict'):
        select_instance(spec, [current])
    updated, diagnostic = history.refresh(spec, current['stamp_ns'])
    assert select_instance(updated, [current]) is current
    assert diagnostic['association_steps'] == 3
    assert diagnostic['reference_age_s'] == pytest.approx(.3)
    assert diagnostic['capture_association_required'] is True
    assert updated['visual_instance_id'] == spec['visual_instance_id']
    assert updated['support_xy'] == spec['support_xy']
    assert spec['visual_instance']['observations'] == 2  # Dispatch query stays immutable.


def test_refresh_never_bypasses_capture_appearance_or_adjacent_vehicle_ambiguity():
    history, spec = example()
    updated, _ = history.refresh(spec, 1_000_000_000)
    with pytest.raises(CandidateMatchError, match='graph_instance_conflict'):
        select_instance(updated, [record(6, 1_000_000_000, 1.5)])
    current = record(6, 1_000_000_000, 1.2)
    with pytest.raises(CandidateMatchError, match='multiple_supported_vehicles'):
        select_instance(updated, [current, deepcopy(current)])


@pytest.mark.parametrize('change', ['missing_update', 'broken_appearance', 'reset_session',
                                   'frame', 'different_id', 'unconfirmed_anchor', 'future_anchor'])
def test_unproven_identity_cannot_refresh(change):
    history, spec = example()
    if change == 'missing_update':
        history.records.popleft()
    elif change == 'broken_appearance':
        history.records[0]['appearance'] = record(angle=1.5)['appearance']
    elif change == 'reset_session':
        history.session = 'new-session'
    elif change == 'frame':
        spec['frame_id'] = 'other/odom'
    elif change == 'different_id':
        spec['visual_instance_id'] = 'session:1'
    elif change == 'unconfirmed_anchor':
        spec['visual_instance']['confirmed'] = False
    elif change == 'future_anchor':
        spec['visual_instance']['stamp_ns'] = 2_000_000_000
    updated, diagnostic = history.refresh(spec, 1_000_000_000)
    assert updated is spec and diagnostic['status'] == 'unchanged'


def test_temporary_occlusion_uses_existing_ttl_not_an_assertion_of_continuous_visibility():
    history, spec = example()
    updated, diagnostic = history.refresh(spec, 9_000_000_000)
    assert updated is not spec and diagnostic['reference_age_s'] == pytest.approx(8.3)
    assert select_instance(updated, [record(6, 9_000_000_000, 1.2)])
    expired, diagnostic = history.refresh(spec, 121_000_000_000)
    assert expired is spec and diagnostic['status'] == 'unchanged'


def test_future_observation_cannot_refresh_an_earlier_image():
    history, spec = example()
    future = record(6, 1_100_000_000, 1.2)
    history.observe(publication(future), 1_200_000_000)
    updated, diagnostic = history.refresh(spec, 1_000_000_000)
    assert updated['visual_instance']['observations'] == 5
    assert diagnostic['reference_stamp_ns'] == 700_000_000


def test_capacity_loss_and_duplicate_messages_cannot_fake_a_chain():
    history, spec = example(capacity=2)
    assert len(history.records) == 2
    latest = deepcopy(history.records[-1])
    assert history.observe(publication(latest), 1_000_000_000) is False
    assert history.refresh(spec, 1_000_000_000)[0] is spec


@pytest.mark.parametrize('field,value', [('points', [[0., 1., float('nan')]] * 12),
    ('appearance', [0.] * 192), ('observations', True), ('stamp_ns', 1),
    ('id', 'wrong-session:0'), ('descriptors', [[float('nan')] * 32] * 12)])
def test_bad_publication_does_not_replace_good_history(field, value):
    history, spec = example()
    bad = record(6, 900_000_000, 1.2)
    bad[field] = value
    with pytest.raises(ValueError):
        history.observe(publication(bad, stamp_ns=900_000_000), 1_000_000_000)
    assert history.last_stamp == 700_000_000
    assert history.refresh(spec, 1_000_000_000)[1]['status'] == 'refreshed'


def test_other_sessions_and_stale_publications_do_not_rebind_expected_vehicle():
    history, spec = example()
    other = record(2, 900_000_000, 1.2, 'new-session:0')
    with pytest.raises(ValueError):
        history.observe(publication(other, tracker_session='new-session'), 5_000_000_000)
    assert history.session == 'session'
    history.observe(publication(other, tracker_session='new-session'), 1_000_000_000)
    assert history.refresh(spec, 1_000_000_000)[0] is spec
