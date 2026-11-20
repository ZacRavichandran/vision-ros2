import numpy as np
import pytest
from types import SimpleNamespace
from vision_ros2.candidate_grounding import grounded_crop, depth_array, candidate_spec


def test_free_surface_wire_type_preserves_depth_gates_and_rejects_vehicle_identity():
    import json
    spec=dict(object_id=7,frame_id='map',candidate_kind='surface',support_xy=[[0.,0.]],resolution=1.)
    query=lambda value:'CANDIDATE_JSON='+json.dumps(value)
    assert candidate_spec(query(spec))['candidate_kind']=='surface'
    image=np.full((20,20,3),200,dtype=np.uint8)
    depth=np.ones((20,20));k=np.array([[10.,0.,10.],[0.,10.,10.],[0.,0.,1.]])
    _,meta=grounded_crop(image,depth,k,np.eye(3),[0.,0.,0.],spec,scene_context=True)
    assert meta['candidate_kind']=='surface' and meta['supported_pixels']==121
    with pytest.raises(ValueError):
        grounded_crop(image,depth*float('nan'),k,np.eye(3),[0.,0.,0.],spec)
    for invalid in (dict(spec,vehicle_required=True),dict(spec,visual_instance={'id':'boat'}),
                    dict(spec,candidate_kind='confirmed_landing')):
        with pytest.raises(ValueError): candidate_spec(query(invalid))


def test_scene_context_retains_original_rgb_and_exact_measured_seed():
    image=np.arange(100*100*3,dtype=np.uint8).reshape(100,100,3)
    depth=np.full((100,100),2.);k=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
    spec=dict(object_id=7,support_xy=[[.3,0]],resolution=.2)
    tight,meta,seed=grounded_crop(image,depth,k,np.eye(3),np.zeros(3),spec,return_mask=True)
    full,context,mask=grounded_crop(image,depth,k,np.eye(3),np.zeros(3),spec,
        return_mask=True,scene_context=True)
    np.testing.assert_array_equal(full,image)
    assert tight.shape[0]<full.shape[0] and tight.shape[1]<full.shape[1]
    x0,y0,x1,y1=meta['bbox_xyxy']
    np.testing.assert_array_equal(mask[y0:y1,x0:x1],seed)
    assert mask.sum()==seed.sum() and context['supported_pixels']==meta['supported_pixels']
    assert context['crop_quality']['uses_scene_context']
    assert context['depth_association']=='map_support_not_instance_identity'


def surface_scene():
    seed = np.zeros((40, 80), bool); seed[5:35, 5:30] = True
    depth = np.full(seed.shape, 2.)
    k = np.array([[200., 0, 40], [0, 200., 20], [0, 0, 1]])
    answer = dict(candidate_match=True, view_adequacy='adequate', target_bbox=[0, 0, 1, 1],
        target_identity=dict(status='supported'), text_observation=dict(bbox=[.5, .25, .65, .65]))
    return seed, depth, k, answer


def test_text_surface_extends_coarse_cells_only_over_measured_continuous_depth():
    from vision_ros2.candidate_grounding import candidate_surface_support
    from vision_ros2.text_evidence import ground_text_region
    seed, depth, k, answer = surface_scene()
    assert not ground_text_region(answer, seed)['supported']
    surface, diagnostic = candidate_surface_support(answer, seed, depth, k)
    assert diagnostic['supported'] and ground_text_region(answer, surface)['supported']
    depth[10:14, 40:44] = np.nan
    surface, _ = candidate_surface_support(answer, seed, depth, k)
    assert not surface[10:14, 40:44].any()  # RGB evidence is never invented by filling holes.


def test_text_surface_does_not_cross_neighbor_depth_or_localized_object_box():
    from vision_ros2.candidate_grounding import candidate_surface_support
    from vision_ros2.text_evidence import ground_text_region
    seed, depth, k, answer = surface_scene()
    depth[:, 35:] = 3.
    surface, _ = candidate_surface_support(answer, seed, depth, k)
    assert not surface[:, 35:].any() and not ground_text_region(answer, surface)['supported']
    # Even a coplanar neighboring object is excluded outside the localized box.
    depth[:] = 2.; answer['target_bbox'] = [0, 0, .45, 1]
    surface, _ = candidate_surface_support(answer, seed, depth, k)
    assert not surface[:, 36:].any() and not ground_text_region(answer, surface)['supported']
    answer['target_bbox'] = [.5, 0, 1, 1]
    assert not candidate_surface_support(answer, seed, depth, k)[0].any()


def test_text_surface_rejects_ambiguous_seed_and_uncertain_identity():
    from vision_ros2.candidate_grounding import candidate_surface_support
    seed, depth, k, answer = surface_scene()
    answer['target_identity']['status'] = 'unknown'
    assert not candidate_surface_support(answer, seed, depth, k)[0].any()
    answer['target_identity']['status'] = 'supported'
    seed[:] = False; seed[5:35, 5:20] = True; seed[5:35, 50:65] = True
    depth[:, 35:] = 3.
    surface, diagnostic = candidate_surface_support(answer, seed, depth, k)
    assert not surface.any() and diagnostic['reason'] == 'surface_seed_ambiguous'


def test_depth_crop_excludes_neighbor_and_needs_actual_support():
    image=np.full((20,20,3),200,dtype=np.uint8)
    depth=np.ones((20,20));k=np.array([[10,0,10],[0,10,10],[0,0,1.]])
    spec=dict(object_id=7,support_xy=[[0,0]],resolution=1.)
    crop,meta=grounded_crop(image,depth,k,np.eye(3),[0,0,0],spec)
    assert crop.shape[:2]==(15,15)
    assert meta['candidate_id']==7 and meta['supported_pixels']==121
    with pytest.raises(ValueError):grounded_crop(image,depth*float('nan'),k,np.eye(3),[0,0,0],spec)
    with pytest.raises(ValueError):grounded_crop(image,depth,k,np.eye(3),[99,0,0],spec)
    with pytest.raises(ValueError):grounded_crop(image,depth[:10],k,np.eye(3),[0,0,0],spec)


def test_rgb_and_missing_depth_holes_survive_while_support_stays_separate():
    from vision_ros2.candidate_grounding import candidate_rgb_crop
    rgb=np.arange(40*50*3,dtype=np.uint8).reshape(40,50,3)
    mask=np.zeros((40,50),bool);mask[10:30,10:40]=True;mask[17:22,20:25]=False
    crop,box,support,quality=candidate_rgb_crop(rgb,mask)
    x0,y0,x1,y1=box
    assert np.array_equal(crop,rgb[y0:y1,x0:x1])
    assert not support[18-y0,21-x0]
    assert not quality['rgb_masked'] and not quality['touches_image_edge']


def test_sparse_and_disconnected_candidates_are_reacquisition_not_verification():
    from vision_ros2.candidate_grounding import candidate_rgb_crop
    rgb=np.zeros((80,220,3),np.uint8)
    mask=np.zeros((80,220),bool);mask[0:10,0:20]=True;mask[70:80,200:220]=True
    with pytest.raises(ValueError,match='candidate_view_sparse'):
        candidate_rgb_crop(rgb,mask)
    mask=np.zeros((30,30),bool)
    for y,x in [(0,0),(20,0),(0,20),(20,20)]:mask[y:y+10,x:x+10]=True
    with pytest.raises(ValueError,match='candidate_view_fragmented'):
        candidate_rgb_crop(rgb[:30,:30],mask)


def test_ros_depth_padding_units_and_endianness():
    values=np.array([[1000,2000,123],[3000,0,123]],dtype='>u2')
    msg=SimpleNamespace(height=2,width=2,encoding='16UC1',step=6,data=values.tobytes(),is_bigendian=True)
    assert np.array_equal(depth_array(msg),[[1,2],[3,0]])
    msg.encoding='unknown'
    with pytest.raises(ValueError):depth_array(msg)


def test_invalid_or_absent_candidate_is_not_a_scene_query():
    with pytest.raises(ValueError):candidate_spec('MISSION_VERIFICATION_V2\n')
    with pytest.raises(ValueError):candidate_spec('CANDIDATE_JSON={"support_xy":[],"resolution":1}')


def test_synchronization_uses_recent_matching_pair_instead_of_latest_unmatched_rgb():
    from vision_ros2.candidate_grounding import synchronized_pair
    depth=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nanosec=0)))
    frames=[('matching',1_010_000_000),('too_new',1_100_000_000)]
    frame,selected=synchronized_pair(frames,[depth])
    assert frame[0]=='matching' and selected is depth
    with pytest.raises(ValueError):synchronized_pair([frames[1]],[depth])


def test_synchronization_waits_for_capture_time_transform_without_extrapolation():
    from vision_ros2.candidate_grounding import synchronized_pair
    depths=[SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nanosec=n)))
            for n in (0,100_000_000)]
    frames=[('ready',1_000_000_000),('ahead_of_tf',1_100_000_000)]
    ready=lambda rgb,depth:rgb[1]<=1_098_000_000
    frame,depth=synchronized_pair(frames,depths,accept_pair=ready)
    assert frame[0]=='ready' and depth is depths[0]
    with pytest.raises(ValueError,match='capture-time transforms'):
        synchronized_pair([frames[1]],depths,accept_pair=ready)
