from copy import deepcopy
import numpy as np
import pytest
from vision_ros2.vehicle_instances import (InstanceTracker, association_score, body_axis,
    select_instance, instance_crop, plate_surface, observations)


def observation(shift=0., color=0):
    x,y=np.meshgrid(np.linspace(-1.5,1.5,25),np.linspace(-.15,.15,5))
    points=np.c_[x.ravel()+shift,y.ravel()+5,np.linspace(.4,1.4,x.size)]
    feature=np.zeros(192);feature[color]=1
    return dict(label='car',confidence=.9,points=points.tolist(),appearance=feature.tolist(),bbox=[0,0,100,80])


def test_tracks_need_shared_surface_and_appearance_not_nearest_centroid():
    tracker=InstanceTracker()
    first=tracker.update([observation()],1)[0]
    assert not first['confirmed']
    assert tracker.update([observation()],1)==[]
    same=tracker.update([observation(.04)],2)[0]
    assert same['id']==first['id'] and same['confirmed']
    other=tracker.update([observation(0.,1)],3)[0]
    assert other['id']!=first['id']
    moved=tracker.update([observation(5.)],4)[0]
    assert moved['id']!=first['id']


def test_identical_neighboring_cars_and_ambiguous_matches_stay_separate():
    a,b=observation(),observation(4.)
    tracker=InstanceTracker();first=tracker.update([a,b],1)
    second=tracker.update([deepcopy(b),deepcopy(a)],2)
    assert [x['id'] for x in second]==[first[1]['id'],first[0]['id']]
    assert all(x['confirmed'] for x in second)
    # Two masks claiming the SAME old track cannot both inherit it.
    duplicate=tracker.update([deepcopy(a),deepcopy(a)],3)
    assert len({x['id'] for x in duplicate})==2
    assert all(x['id']!=first[0]['id'] and not x['confirmed'] for x in duplicate)


def test_support_ambiguity_prevents_neighbor_substitution():
    spec=dict(support_xy=[[0.,5.]],resolution=1.)
    a=observation();b=observation(4.)
    assert select_instance(spec,[a,b]) is a
    with pytest.raises(ValueError):select_instance(spec,[a,deepcopy(a)])
    spec['visual_instance']=observation(0.,1)
    with pytest.raises(ValueError):select_instance(spec,[a,b])


def test_axis_needs_length_and_elongation_not_front_bumper():
    assert body_axis(observation()['points']) is not None
    short=np.array(observation()['points']);short[:,0]*=.4
    assert body_axis(short) is None


def test_plate_plane_normal_and_oblique_or_unreadable_views():
    depth=np.full((100,200),5.);mask=np.ones(depth.shape,bool)
    k=[1000,0,100,0,1000,50,0,0,1]
    r=np.array([[1,0,0],[0,0,1],[0,-1,0.]])
    answer=dict(plate_visible=True,plate_bbox=[.3,.4,.7,.6])
    surface=plate_surface(answer,[0,0,200,100],mask,depth,k,r,[0,0,1])
    assert surface['normal']==pytest.approx([0,-1,0],abs=1e-8)
    assert surface['readable_geometry'] and surface['capture_range_m']>4.9
    small=dict(plate_visible=True,plate_bbox=[.4,.45,.6,.55])
    assert not plate_surface(small,[0,0,200,100],mask,depth,k,r,[0,0,1])['readable_geometry']
    with pytest.raises(ValueError):plate_surface({},[0,0,200,100],mask,depth,k,r,[0,0,1])
    mask[:]=False
    with pytest.raises(ValueError):plate_surface(answer,[0,0,200,100],mask,depth,k,r,[0,0,1])
    mask[:]=True;depth[:,::2]=10
    with pytest.raises(ValueError):plate_surface(answer,[0,0,200,100],mask,depth,k,r,[0,0,1])


def test_crop_contains_one_segment_not_only_sparse_map_columns():
    rgb=np.zeros((20,40,3),np.uint8);rgb[:,:20]=50;rgb[:,20:]=200
    mask=np.zeros((20,40),bool);mask[2:18,2:18]=True
    crop,box=instance_crop(rgb,dict(mask=mask))
    assert box==[0,0,20,20] and np.all(crop==50)


def test_recorded_depth_shift_preserves_visual_identity_but_not_another_car():
    import json
    from pathlib import Path
    from dataclasses import replace
    from vision_ros2.vehicle_instances import InstanceConfig
    fixture=json.loads((Path(__file__).parent/'data/recorded_vehicle_correspondence.json').read_text())
    a,b,other=fixture['earlier'],fixture['later'],fixture['different_vehicle']
    # These consecutive detections fail strict 3D overlap in the actual recording.
    assert association_score(b,a,replace(InstanceConfig(),visual_match_distance_m=0)) is None
    assert association_score(b,a) is not None
    assert association_score(b,other) is None


def test_partial_surface_keeps_identity_without_covering_the_whole_car():
    full=observation();partial=deepcopy(full)
    partial['points']=full['points'][:30]
    tracker=InstanceTracker()
    first=tracker.update([full],1)[0]
    second=tracker.update([partial],2)[0]
    assert second['id']==first['id'] and second['confirmed']
    assert tracker.update([full],3)[0]['id']==first['id']
    partial['appearance']=observation(color=1)['appearance']
    assert association_score(partial,full) is None


def test_repeated_ambiguous_masks_do_not_accumulate_persistent_tracks():
    tracker=InstanceTracker();a=observation()
    tracker.update([a],1)
    for stamp in range(2,10):
        results=tracker.update([deepcopy(a),deepcopy(a)],stamp)
        assert all(not r['confirmed'] for r in results)
        assert len(tracker.tracks)==1
    assert tracker.update([a],10)[0]['confirmed']


def test_vehicle_inside_large_semantic_patch_is_not_rejected_for_patch_size():
    a=observation()
    spec=dict(support_xy=[[float(x),float(y)] for x in range(-3,4) for y in range(3,8)],resolution=1.)
    assert select_instance(spec,[a]) is a
    from vision_ros2.vehicle_instances import CandidateMatchError
    with pytest.raises(CandidateMatchError,match='multiple_supported_vehicles'):
        select_instance(spec,[a,deepcopy(a)])
    with pytest.raises(CandidateMatchError,match='no_supported_vehicle'):
        select_instance(spec,[])
