"""Exercise the real verification callback without a model server or robot."""
import json
import time
from types import SimpleNamespace as S, MethodType
from unittest.mock import Mock, patch

import numpy as np
from vision_ros2.vlm_node import VLMInferNode


def setup_node(tmp_path, observations, localize=True, answers=None, scene_context=False, text_request=True,
               candidate=None, reference_history=None, query_transform=None):
    image=np.full((20,20,3),200,np.uint8)
    header=S(stamp=S(sec=1,nanosec=0),frame_id='camera')
    depth=S(header=header,height=20,width=20,encoding='32FC1',step=80,
            data=np.ones((20,20),np.float32).tobytes(),is_bigendian=False)
    info=S(header=header,width=20,height=20,k=[10,0,10,0,10,10,0,0,1])
    book=S(_robot_name='warty',_latest_img=image,
           _latest_frame=(image,1_000_000_000,time.monotonic(),'camera'),
           _latest_depth=depth,_camera_info=info)
    tf=S(header=S(frame_id='warty/odom'),transform=S(
        translation=S(x=0,y=0,z=0),rotation=S(x=0,y=0,z=0,w=1)))
    answer=dict(verdict='satisfied',candidate_match=True,view_adequacy='adequate',
                readable_text='123',evidence='Police markings and identification 123 are readable.',
                target_identity=dict(status='supported',evidence='POLICE on vehicle'),
                text_observation=dict(kind='identification_number',status='readable',transcription='123',bbox=[.1,.1,.9,.9]))
    if localize: answer['target_bbox']=[.1,.1,.9,.9]
    if scene_context:
        answer.update(localization_kind='whole_object', feature_visibility='fully_visible',
            observed_entity='marked vehicle', parent_bbox=None,
            parent_identity=dict(status='unknown', evidence=''))
    node=S(_robot_book_keepers=[book],_capture_dir=str(tmp_path),_vlm_config=('test',None,'cpu'),_backend='local',
           _instance_segmenter=Mock(return_value=[]),get_logger=Mock(),_inspection_scene_context=scene_context,
           _capture_tf=S(lookup_transform=Mock(return_value=tf)),
           _infer_serialized=Mock(return_value=json.dumps(answer)),
           get_clock=lambda:S(now=lambda:S(nanoseconds=1_000_000_000)))
    if answers is not None:
        node._infer_serialized.side_effect = [json.dumps(a) if isinstance(a,dict) else a for a in answers]
    node._verify_text_reading = MethodType(VLMInferNode._verify_text_reading, node)
    if reference_history is not None:
        node._instance_references = reference_history
    spec=dict(object_id=2,frame_id='warty/odom',support_xy=[[0,0]],resolution=1.,vehicle_required=True)
    if candidate is not None:
        spec = candidate
    query=('MISSION_VERIFICATION_V2\nCANDIDATE_JSON='+json.dumps(spec)+
           ('\nREQUIRE_READABLE_TEXT=true' if text_request else '')+
           '\nVerify only these visible target requirements: '+('police car and readable ID' if text_request else 'police car'))
    if query_transform is not None:
        query=query_transform(query)
    with patch('vision_ros2.vehicle_instances.observations',return_value=observations):
        response=VLMInferNode._query_scene(node,S(robot_name='warty',query=query),S())
    return node,response,query


def test_vehicle_reference_refresh_is_used_by_actual_verification_callback(tmp_path):
    from test_instance_reference import example, record
    history, spec = example()
    current = record(6, 1_000_000_000, 1.2)
    current['mask'] = np.ones((20, 20), bool)
    node, response, _ = setup_node(tmp_path, [current], text_request=False,
                                  candidate=spec, reference_history=history)
    assert response.success and node._infer_serialized.call_count == 1
    saved = json.loads(next(tmp_path.glob('*.json')).read_text())
    assert saved['instance_reference']['status'] == 'refreshed'
    assert saved['candidate_grounding']['instance_reference']['reference_observations'] == 5
    assert saved['candidate_grounding']['visual_instance_id'] == 'session:0'
    # Semantic evaluation is still required; a successful association is not approval.
    assert json.loads(response.answer)['target_identity']['status'] == 'supported'


def test_context_enabled_callback_preserves_source_image_and_measured_localization(tmp_path):
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False)
    assert response.success and node._infer_serialized.call_count==1
    np.testing.assert_array_equal(node._infer_serialized.call_args.args[1],np.full((20,20,3),200,np.uint8))
    answer=json.loads(response.answer)
    assert answer['verdict']=='satisfied'
    assert answer['grounding']['crop_quality']['uses_scene_context']
    assert answer['grounding']['candidate_localization']['supported']
    assert answer['grounding']['bbox_xyxy']==[0,0,20,20]
    saved = json.loads(next(tmp_path.glob('*.json')).read_text())
    import hashlib
    from pathlib import Path
    evidence = saved['registered_depth_evidence']
    path = Path(evidence['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence['sha256']
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['depth_m'], np.ones((20,20), np.float32))
        assert arrays['depth_m'].dtype == np.dtype('float64')  # Preserve depth_array's actual consumed values.
        np.testing.assert_array_equal(arrays['world_from_camera_rotation'], np.eye(3))
        assert str(arrays['world_frame_id']) == 'warty/odom'
        assert int(arrays['image_stamp_ns']) == int(arrays['depth_stamp_ns']) == 1_000_000_000


def test_segmentation_miss_still_sends_measured_candidate_to_vlm(tmp_path):
    node,response,query=setup_node(tmp_path,[])
    assert response.success
    assert node._infer_serialized.call_count==2
    answer=json.loads(response.answer)
    assert answer['verdict']=='satisfied'
    assert answer['text_consistency']['status']=='agreed'
    assert answer['grounding']['candidate_id']==2
    assert answer['grounding']['method']=='registered_depth_support'
    assert answer['grounding']['instance_matching']['reason']=='no_supported_vehicle'
    assert node._infer_serialized.call_args.args[1].shape==(15,15,3)
    saved=json.loads(next(tmp_path.glob('*.json')).read_text())
    assert saved['status']=='answered' and saved['candidate_grounding']['candidate_id']==2
    assert saved['text_consistency_check']['raw_model_answer']
    assert '123' not in node._infer_serialized.call_args.args[0]


def test_callback_localizes_small_feature_and_records_its_measured_capture_point(tmp_path):
    part=dict(verdict='satisfied',candidate_match=True,view_adequacy='adequate',
        evidence='The requested feature is directly visible on the parent.',
        target_identity=dict(status='supported',evidence='Visible feature'),
        parent_identity=dict(status='supported',evidence='Visible parent'),
        localization_kind='object_part',feature_visibility='fully_visible',observed_entity='feature',
        target_bbox=[.35,.35,.65,.65],parent_bbox=[.1,.1,.9,.9])
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[part])
    answer=json.loads(response.answer)
    assert answer['verdict']=='satisfied' and node._infer_serialized.call_count==1
    localization=answer['grounding']['candidate_localization']
    assert localization['basis']=='parent_feature_registered_depth'
    assert localization['feature_location']['frame_id']=='warty/odom'
    assert localization['feature_location']['supported_pixels']==36
    assert localization['feature_location']['image_stamp_ns']==1_000_000_000


def test_callback_cannot_approve_a_requested_entity_clipped_above_the_image(tmp_path):
    clipped=dict(verdict='satisfied',candidate_match=True,view_adequacy='adequate',
        evidence='Approach structure leading to an unseen destination.',
        target_identity=dict(status='supported',evidence='Related structure'),
        localization_kind='whole_object',feature_visibility='fully_visible',observed_entity='approach structure',
        target_bbox=[.2,0.,.8,.8])
    _,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[clipped])
    answer=json.loads(response.answer)
    assert answer['verdict']=='unknown' and not answer['candidate_match']
    assert answer['grounding']['candidate_localization']['reason']=='requested_entity_clipped'


def test_context_geometry_preserves_grounded_negative_feedback(tmp_path):
    negative = dict(verdict='not_satisfied', candidate_match=True,
        view_adequacy='adequate', target_bbox=[.1,.1,.9,.9],
        target_identity=dict(status='contradicted', evidence='Visible ambulance markings'),
        contradicted_requirement='The target is a police car', evidence='The candidate is an ambulance')
    node, response, _ = setup_node(tmp_path, [], scene_context=True, text_request=False,
                                  answers=[negative])
    answer = json.loads(response.answer)
    assert node._infer_serialized.call_count == 1
    assert answer['verdict'] == 'not_satisfied' and answer['candidate_match']
    assert answer['grounding']['candidate_localization']['surface']['identity_basis'] == 'visible_contradiction'


def test_text_disagreement_and_recheck_failure_cannot_complete(tmp_path):
    from copy import deepcopy
    first=dict(verdict='satisfied',candidate_match=True,view_adequacy='adequate',
        target_bbox=[.1,.1,.9,.9],target_identity=dict(status='supported',evidence='generator'),
        evidence='Serial label visible',text_observation=dict(kind='requested_text',
            status='readable',transcription='AB-27',role='unit_identifier',bbox=[.1,.1,.9,.9]))
    changed=deepcopy(first);changed['text_observation']['transcription']='AB-21'
    for i,retry in enumerate((changed,RuntimeError('server unavailable'))):
        folder=tmp_path/str(i);folder.mkdir()
        node,response,_=setup_node(folder,[],answers=[first,retry])
        assert node._infer_serialized.call_count==2
        answer=json.loads(response.answer)
        assert answer['verdict']=='unknown'
        assert answer['text_observation']['transcription']==''
        assert 'AB-27' not in node._infer_serialized.call_args.args[0]


def test_unlocalized_depth_fallback_cannot_complete_mission(tmp_path):
    node,response,_=setup_node(tmp_path,[],localize=False)
    assert response.success
    answer=json.loads(response.answer)
    assert answer['verdict']=='unknown' and not answer['candidate_match']
    assert answer['grounding']['candidate_localization']['reason']=='candidate_localization_missing'


def test_ambiguous_vehicles_save_failure_frame_and_do_not_confirm(tmp_path):
    obs=dict(points=[[0.,0.,1.]]*12)
    node,response,_=setup_node(tmp_path,[obs,obs])
    assert not response.success
    assert 'multiple_supported_vehicles' in response.answer
    node._infer_serialized.assert_not_called()
    saved=json.loads(next(tmp_path.glob('*.json')).read_text())
    assert saved['status']=='failed' and saved['capture_kind']=='grounding_failure'
    assert saved['registered_depth_evidence']['units'] == 'metres'
    assert 'multiple_supported_vehicles' in saved['error']
    assert len(list(tmp_path.glob('*.png')))==1


def contradiction(associated=False):
    return dict(verdict='not_satisfied',candidate_match=associated,view_adequacy='adequate',
        target_bbox=[.1,.1,.9,.9],target_identity=dict(status='contradicted',evidence='red body visible'),
        contradicted_requirement='requested blue body',evidence='red body visible')


def test_one_clarification_can_resolve_wrong_type_without_overriding_association(tmp_path):
    node,response,_=setup_node(tmp_path,[],answers=[contradiction(),contradiction(True)])
    assert node._infer_serialized.call_count==2
    first,second=node._infer_serialized.call_args_list
    np.testing.assert_array_equal(first.args[1],second.args[1])
    assert 'ASSOCIATION CLARIFICATION' in second.args[0]
    answer=json.loads(response.answer)
    assert answer['verdict']=='not_satisfied' and answer['candidate_match']
    record=json.loads(next(tmp_path.glob('*.json')).read_text())
    assert record['raw_model_answer'] and record['association_clarification']['raw_model_answer']


def test_persistently_ambiguous_association_is_not_forced_and_cannot_loop(tmp_path):
    node,response,_=setup_node(tmp_path,[],answers=[contradiction(),contradiction()])
    assert node._infer_serialized.call_count==2
    assert json.loads(response.answer)['verdict']=='unknown'


def test_clarification_failure_or_ungrounded_response_keeps_candidate_unverified(tmp_path):
    import pytest
    for i,retry in enumerate((RuntimeError('server unavailable'),dict(contradiction(True),target_bbox=[0,0,.1,.1]))):
        folder=tmp_path/str(i);folder.mkdir()
        node,response,_=setup_node(folder,[],answers=[contradiction(),retry])
        assert node._infer_serialized.call_count==2
        assert json.loads(response.answer)['verdict']=='unknown'


def test_conflicting_supported_identity_cannot_survive_clarification(tmp_path):
    value=dict(contradiction(True),candidate_association='one_identifiable_object',
               target_identity=dict(status='supported',evidence='broad category only'),verdict='unknown')
    node,response,_=setup_node(tmp_path,[],answers=[value,value])
    assert node._infer_serialized.call_count==2
    answer=json.loads(response.answer)
    assert answer['verdict']=='unknown' and answer['target_identity']['status']=='unknown'
    assert answer['verification_response_inconsistent']


def test_visible_wrong_target_with_inadequate_field_is_clarified_then_rejected(tmp_path):
    first=dict(contradiction(True),view_adequacy='inadequate',verdict='unknown',
        target_identity=dict(status='contradicted',evidence='Visible ambulance markings'),
        contradicted_requirement='The target is a police car')
    # The model still says unknown because text is absent; the existing
    # identity-contradiction reconciliation must reject the adequate wrong type.
    clarified=dict(first,view_adequacy='adequate')
    node,response,_=setup_node(tmp_path,[],answers=[first,clarified])
    assert node._infer_serialized.call_count==2
    assert 'view_adequacy measures whether' in node._infer_serialized.call_args.args[0]
    assert 'ambulance' not in node._infer_serialized.call_args.args[0]
    answer=json.loads(response.answer)
    assert answer['view_adequacy']=='adequate' and answer['target_identity']['status']=='contradicted'
    assert answer['verdict']=='not_satisfied' and answer['candidate_match']
    # Unresolved contradictory fields cannot establish an identity or a rejection.
    other=tmp_path/'persisted';other.mkdir()
    node,response,_=setup_node(other,[],answers=[first,first])
    assert node._infer_serialized.call_count==2
    answer=json.loads(response.answer)
    assert answer['verdict']=='unknown' and answer['target_identity']['status']=='unknown'
