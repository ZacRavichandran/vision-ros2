import copy,json
from unittest.mock import Mock
import numpy as np
import pytest
import spine_multi.visual_obligations as planner
import vision_ros2.visual_obligations as vision
from vision_ros2.text_evidence import visual_prompt,candidate_view_prompt
from vision_ros2.feature_grounding import localize_visible_part
from vision_ros2.vlm.ollama import verification_schema
from spine_multi.spine.mapping import subtasks
from spine_multi.spine.mapping.bridge_memory import inspection_feedback,mission_completion_report,mission_verified
from test_verification_grounding_fallback import setup_node
from test_visual_obligations_integration import MISSION,step,answer,query,context


def contract():return planner.compile_contract(MISSION,step(),'part-test',completion_policy=planner.VISIBLE_PART_POLICY)
def partial(c):
 a=answer(c);a.update(feature_visibility='partial',target_bbox=[0,0,.9,.9],evidence='Visible hull belongs to the requested watercraft; unseen condition unknown.')
 a['obligation_results'][1].update(status='unknown',evidence='The unseen side cannot be assessed.')
 return a


def test_request_policy_is_explicit_hashed_and_legacy_default_is_unchanged():
 c=contract();q=query(c)
 assert planner.query_contract(q)==vision.query_contract(q)==c
 assert planner.visible_part_policy(q)
 assert planner.compile_contract(MISSION,step(),'part-test')['contract_id']!=c['contract_id']
 altered=copy.deepcopy(c);altered.pop('completion_policy')
 with pytest.raises(ValueError):planner.query_contract(planner.attach_query('query',altered))
 assert subtasks.SubtaskSupervisor(client=Mock()).completion_policy=='all_visual_obligations'
 with pytest.raises(ValueError):subtasks.SubtaskSupervisor(client=Mock(),completion_policy='anything')


def test_partial_identity_observation_completes_without_claiming_unknown_attributes():
 c=contract();a=partial(c);v=planner.enforce(query(c),a)
 assert v==vision.enforce(query(c),a) and v['verdict']=='satisfied'
 review=v['visual_obligation_review'];assert review['inspection_complete'] and review['identity_supported']
 assert not review['all_supported'] and review['results'][1]['status']=='unknown'
 assert review['condition_scope']=='visible_only' and 'Unknown' in review['unseen_condition']


@pytest.mark.parametrize('failure',['unknown_verdict','ambiguous','not_visible','wrong_identity','unknown_identity','empty_identity','unknown_obligation','missing_contract','wrong_scope','empty_part','unseen_part'])
def test_no_unknown_ambiguous_or_wrong_identity_can_complete(failure):
 c=contract();a=partial(c)
 if failure=='unknown_verdict':a['verdict']='unknown'
 elif failure in ('ambiguous','not_visible'):a['candidate_association']=failure;a['candidate_match']=False
 elif failure in ('wrong_identity','unknown_identity'):a['target_identity']['status']='contradicted' if failure=='wrong_identity' else 'unknown'
 elif failure=='empty_identity':a['target_identity']['evidence']=' '
 elif failure=='unknown_obligation':a['obligation_results'][0]['status']='unknown'
 elif failure=='missing_contract':a.pop('obligation_results')
 elif failure=='wrong_scope':a['obligation_contract_id']='old'
 elif failure=='empty_part':a['feature_visibility']='unknown'
 elif failure=='unseen_part':a['feature_visibility']='not_visible'
 assert planner.enforce(query(c),a)['verdict']!='satisfied'


def test_real_callback_partial_depth_feedback_and_report_end_to_end(tmp_path):
 c=contract();a=partial(c)
 node,response,q=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[a],query_transform=lambda _:query(c))
 result=json.loads(response.answer)
 assert response.success and result['verdict']=='satisfied' and node._infer_serialized.call_count==1
 assert result['grounding']['candidate_localization']['basis']=='visible_part_registered_depth'
 ctx=context();ctx['visual_obligation_contract']=c
 event=inspection_feedback(ctx,q,response.answer,True)
 assert event['outcome']=='confirmed' and event['feature_localization_required']
 g=dict(session_id='s',task_id='t',task_epoch=1,mission_contract={'visual_obligation_contract':c})
 assert mission_verified([event],g,MISSION)
 report=mission_completion_report([event],g,MISSION)
 assert report['inspection_scope']=='visible_only' and 'Unknown' in report['unseen_condition']
 assert report['location']['basis']=='registered_depth_visible_part_component'
 assert subtasks._report_location(report)==report['location']
 bad=copy.deepcopy(event);payload=json.loads(bad['answer']);payload['grounding']['candidate_localization'].pop('feature_location');bad['answer']=json.dumps(payload)
 assert not mission_verified([bad],g,MISSION)
 false_report=copy.deepcopy(report);false_report['visual_obligation_review'].update(all_supported=True,inspection_complete=False)
 with pytest.raises(ValueError):subtasks._report_location(false_report)
 # The supervisor sees the same permission at the final multi-subtask boundary.
 sup=subtasks.SubtaskSupervisor(client=Mock(),completion_policy=planner.VISIBLE_PART_POLICY)
 sup._request=Mock(return_value=dict(solved=True,reason='Visible identity established; unseen condition unknown.'))
 sup.confirm(MISSION,dict(step(),visual_obligation_contract=c),report,[],True)
 prompt,payload,phase=sup._request.call_args.args
 assert 'do not force another view or solved=false' in prompt and payload['final_subtask']


@pytest.mark.parametrize('failure',['wrong_object','ambiguous','unknown','bad_depth','unassociated_box'])
def test_real_callback_keeps_negative_identity_and_grounding_gates(tmp_path,failure):
 c=contract();a=partial(c)
 if failure=='wrong_object':a['target_identity']['status']='contradicted';a['verdict']='not_satisfied';a['contradicted_requirement']='Different visible category'
 elif failure=='ambiguous':a['candidate_association']='ambiguous'
 elif failure=='unknown':a['verdict']='unknown'
 elif failure=='bad_depth':a['target_bbox']=[0,0,.05,.05]
 elif failure=='unassociated_box':a['target_bbox']=[.9,.9,1,1]
 node,response,q=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[a,a],query_transform=lambda _:query(c))
 result=json.loads(response.answer)
 assert result['verdict']!='satisfied'
 assert inspection_feedback(context(),q,response.answer,True)['outcome']!='confirmed'


def test_visible_part_prompt_and_schema_do_not_demand_whole_framing():
 c=contract();p=visual_prompt(query(c),1000);schema=verification_schema(p)
 assert 'Whole-object visibility is NOT required' in p
 assert 'feature_visibility' in schema['required']
 quality=dict(candidate_bbox=[0,0,1,1],uses_scene_context=True,touches_image_edge=True)
 p+=candidate_view_prompt(dict(crop_quality=quality,depth_association='map_support_not_instance_identity'),1000,visible_part=True)
 assert 'A partial, unseen or unresolved requested entity requires verdict=unknown' not in p
 assert 'satisfied only when all requirements have visible support' not in p


def test_localization_still_requires_fresh_depth_and_measured_surface():
 a=partial(contract());seed=np.ones((20,20),bool);depth=np.ones((20,20));k=np.array([[10,0,10],[0,10,10],[0,0,1]])
 kw=dict(world_frame='map',image_stamp_ns=1_000_000_000,depth_stamp_ns=1_000_000_000)
 assert localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)['supported']
 kw['depth_stamp_ns']+=50_000_001
 assert not localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)['supported']
 kw['depth_stamp_ns']=1_000_000_000;depth[:]=np.nan
 assert not localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)['supported']


def test_partial_requested_feature_keeps_parent_and_competing_surface_checks():
 from test_feature_grounding import scene
 a,seed,depth,k=scene();a.update(candidate_association='one_identifiable_object',feature_visibility='partial',target_bbox=[0,.3,.7,.7])
 kw=dict(world_frame='map',image_stamp_ns=123,depth_stamp_ns=123)
 result=localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)
 assert result['supported'] and result['basis']=='parent_feature_registered_depth'
 a['parent_identity']['status']='unknown'
 assert not localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)['supported']
 a['parent_identity']['status']='supported';depth[:,38:]=6.;seed[:,38:]=False
 assert not localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),**kw)['supported']


@pytest.mark.parametrize('visibility,accepted',[('fully_visible',True),('partial',False)])
def test_existing_whole_hollow_object_exception_does_not_extend_to_partial(visibility,accepted):
 from test_spanning_surface_exception import hollow_outline
 a=partial(contract());a.update(feature_visibility=visibility,target_bbox=[.1,.1,.9,.9],localization_kind='whole_object')
 seed=hollow_outline();depth=np.where(seed,2.,np.nan);k=np.array([[100,0,100],[0,100,50],[0,0,1]])
 result=localize_visible_part(a,seed,depth,k,np.eye(3),np.zeros(3),world_frame='map',image_stamp_ns=123,depth_stamp_ns=123)
 assert bool(result['supported']) is accepted
 if accepted:assert result['fill_exception']=='spanning_surface_whole_object'


def test_text_requirement_and_segmented_edge_prompt_allow_unknown_unseen_condition():
 p=visual_prompt(query(contract())+'\nTEXT_REQUIREMENT=unit_identifier')
 assert 'AND the requested marking is visibly readable with the required role' in p
 assert 'identity AND all other requirements' not in p
 quality=dict(candidate_bbox=[0,0,1,1],uses_scene_context=False,touches_image_edge=True)
 p=candidate_view_prompt(dict(crop_quality=quality),visible_part=True)
 assert 'recentered' not in p and 'unseen condition as unknown' in p
 assert 'recentered' in candidate_view_prompt(dict(crop_quality=quality))
