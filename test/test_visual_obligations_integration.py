"""Native Python callback/report contract controls; no model/ROS server calls."""
import copy,json,hashlib
from types import SimpleNamespace as S
from unittest.mock import Mock
import pytest
import spine_multi.visual_obligations as planner
import vision_ros2.visual_obligations as vision
from vision_ros2.text_evidence import visual_prompt
from vision_ros2.vlm.ollama import verification_schema
from test_verification_grounding_fallback import setup_node
from spine_multi.spine.mapping import subtasks
from spine_multi.spine.mapping.bridge_memory import mission_verification_query,inspection_feedback,mission_completion_report,mission_verified
from spine_multi.spine.mapping.mission_contract import make_contract,constrain_graph

MISSION='Inspect an overturned watercraft.'
def step():
 return dict(objective=MISSION,target_classes=['watercraft'],context_classes=['shore'],verification_requirements=['overturned'],visual_obligations=[
 dict(kind='identity',subject='watercraft',property='category',expected='watercraft',source_quote='watercraft'),
 dict(kind='attribute',subject='candidate',property='orientation',expected='overturned',source_quote='overturned')])
def contract():return planner.compile_contract(MISSION,step(),'test-request:0')
def answer(c):
 return dict(candidate_association='one_identifiable_object',candidate_match=True,view_adequacy='adequate',verdict='satisfied',evidence='Requested candidate observed',target_bbox=[.1,.1,.9,.9],target_identity=dict(status='supported',evidence='Visible hull'),localization_kind='whole_object',feature_visibility='fully_visible',observed_entity='watercraft',parent_bbox=None,parent_identity=dict(status='unknown',evidence=''),obligation_contract_id=c['contract_id'],obligation_results=[dict(id=r['id'],status='supported',evidence='Observed '+r['property']) for r in c['obligations']])
def query(c):return mission_verification_query(MISSION,[MISSION],dict(object_id=2,frame_id='warty/odom',edge=dict(inspection_support=[[0.,0.]],inspection_cell_resolution=1.)),visual_obligation_contract=c)
def context():return dict(session_id='s',task_id='t',task_epoch=1,graph_version=1,object_id=2,frame_id='warty/odom',object_coordinate=[0.,0.],edge={})
def grounded(a):
 a=copy.deepcopy(a);a['grounding']=dict(candidate_id=2,identity_unverified=False);return a

def test_producer_prepare_contract_query_prompt_schema_roundtrip():
 raw=step();identity=raw['visual_obligations'].pop(0)
 raw['identity_obligation']={k:identity[k]for k in ('kind','property','source_quote')}
 supervisor=subtasks.SubtaskSupervisor(client=Mock());supervisor._request=Mock(return_value=dict(subtasks=[raw],unsupported_requirements=[]))
 prepared=supervisor.prepare(MISSION)[0];c=prepared['visual_obligation_contract']
 assert supervisor._request.call_count==1 and len(c['obligations'])==2
 assert c['original_mission']==MISSION and 'alternatives' in prepared['verification_requirements'][0]
 graph=constrain_graph({},make_contract(MISSION,{},0,prepared['verification_requirements'],c))
 c['obligations'].clear()  # Mission contract holds its own immutable snapshot.
 c2=graph['mission_contract']['visual_obligation_contract'];q=query(c2);p=visual_prompt(q,1000)
 assert vision.query_contract(p)==c2
 schema=verification_schema(p)
 assert 'obligation_results' in schema['required'] and schema['properties']['obligation_results']['minItems']==2
 assert 'feature_visibility' not in schema['required'] # Added only by existing scenecontext suffix.

@pytest.mark.parametrize('mode',['missing','unknown','contradicted','duplicate','stale','empty','extra'])
def test_vision_and_feedback_protocol_parity(mode):
 c=contract();a=answer(c);q=query(c)
 if mode=='missing':a['obligation_results'].pop()
 elif mode in ('unknown','contradicted'):a['obligation_results'][1]['status']=mode
 elif mode=='duplicate':a['obligation_results'][1]=copy.deepcopy(a['obligation_results'][0])
 elif mode=='stale':a['obligation_contract_id']='other'
 elif mode=='empty':a['obligation_results'][1]['evidence']=' '
 elif mode=='extra':a['obligation_results'][1]['id']='invented'
 assert planner.enforce(q,a)==vision.enforce(q,a)
 assert vision.enforce(q,a)['verdict']=='unknown'
 event=inspection_feedback(context(),q,json.dumps(grounded(a)),True)
 assert event['outcome']=='inconclusive'

@pytest.mark.parametrize('mode',['supported','missing','unknown','contradicted','partial','identity_unknown'])
def test_real_callback_preserves_gates_and_retry_budget(tmp_path,mode):
 c=contract();a=answer(c)
 if mode=='missing':a['obligation_results'].pop()
 elif mode in ('unknown','contradicted'):a['obligation_results'][1]['status']=mode
 elif mode=='partial':a['feature_visibility']='partial'
 elif mode=='identity_unknown':a['target_identity']['status']='unknown'
 node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[a,a],query_transform=lambda q:planner.attach_query(q,c))
 result=json.loads(response.answer)
 assert response.success
 assert result['verdict']==('satisfied' if mode=='supported' else 'unknown')
 assert node._infer_serialized.call_count==(2 if mode in ('partial','identity_unknown') else 1)
 if mode=='supported':assert result['grounding']['candidate_localization']['supported']
 saved=json.loads(next(tmp_path.glob('*.json')).read_text())
 assert vision.query_contract(saved['model_query'])==c
 assert json.loads(saved['answer'])['verdict']==result['verdict']

def test_supported_contract_can_never_repair_depth_failure(tmp_path):
 c=contract();a=answer(c);a['target_bbox']=[.0,.0,.05,.05]
 node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[a,a],query_transform=lambda q:planner.attach_query(q,c))
 assert json.loads(response.answer)['verdict']=='unknown'
 assert node._infer_serialized.call_count==1

def test_feedback_report_carries_exact_scoped_property_evidence():
 c=contract();q=query(c);a=grounded(answer(c));event=inspection_feedback(context(),q,json.dumps(a),True)
 assert event['outcome']=='confirmed'
 assert event['requirement_evidence']['visual_obligations']['all_supported']
 g=dict(session_id='s',task_id='t',task_epoch=1,mission_contract={'visual_obligation_contract':c})
 report=mission_completion_report([event],g,MISSION)
 assert report['visual_obligation_review']['contract_id']==c['contract_id']
 assert len(report['visual_obligation_review']['results'])==2
 # A forged confirmed envelope cannot bypass independent completion check.
 bad=copy.deepcopy(event);badanswer=json.loads(bad['answer']);badanswer.pop('obligation_results');bad['answer']=json.dumps(badanswer)
 assert not mission_verified([bad],g,MISSION)
 assert mission_completion_report([bad],g,MISSION) is None
 newer=planner.compile_contract(MISSION,step(),'next-request:0');g['mission_contract']['visual_obligation_contract']=newer
 assert mission_completion_report([event],g,MISSION) is None

def test_legacy_non_supervised_query_remains_unchanged(tmp_path):
 a=answer(contract());a.pop('obligation_results');a.pop('obligation_contract_id')
 assert vision.enforce('MISSION_VERIFICATION_V2',a)==a
 node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[a])
 assert json.loads(response.answer)['verdict']=='satisfied' and node._infer_serialized.call_count==1

def test_missing_new_plan_field_and_excess_total_fail_without_truncation():
 s=step();s.pop('visual_obligations')
 with pytest.raises(ValueError):subtasks.validate_plan(dict(subtasks=[s],unsupported_requirements=[]),MISSION)
 s=step();s['visual_obligations']*=5
 with pytest.raises(ValueError,match='eight'):subtasks.validate_plan(dict(subtasks=[s],unsupported_requirements=[]),MISSION)

def test_ids_differ_by_request_and_quote_invention_fails():
 assert contract()['contract_id']!=planner.compile_contract(MISSION,step(),'request2:0')['contract_id']
 s=step();s['visual_obligations'][1]['source_quote']='invented'
 with pytest.raises(ValueError):planner.compile_contract(MISSION,s,'x')

def test_final_contract_gate_after_text_reconciliation_in_real_callback(tmp_path):
 c=contract()
 # Existing text fixture exercises two text inference calls. The final response
 # has no obligation rows; text reconciliation must not restore satisfied.
 node,response,_=setup_node(tmp_path,[],query_transform=lambda q:planner.attach_query(q,c))
 assert node._infer_serialized.call_count==2
 assert json.loads(response.answer)['verdict']=='unknown'

@pytest.mark.parametrize('stationary',[False,True])
def test_actual_action_query_paths_keep_contract_and_feedback_gate(stationary):
 from test_bridge_action_manager import _here_manager,_persistent_manager
 m=_here_manager() if stationary else _persistent_manager();p=m._parent_node;c=contract()
 p._active_mission_spec=MISSION;p._verification_targets=[MISSION];p._bridge_mission_evidence=[]
 g=p._bridge_latest_graph;g.update(frame_id='odom',origin=[0.,0.],resolution=1.,mission_contract={'visual_obligation_contract':c})
 g['objects'][0].update(cells=[[6,1]],representative_coordinate=[6.5,1.5])
 _,meta=m._build_inspect_object_request('object_4','Inspect requested candidate')
 assert planner.query_contract(meta['inspection_query'])==c
 assert planner.query_contract(m._msg_handler.build_vlm_query_dict.call_args.kwargs['query'])==c
 a=grounded(answer(c));a['grounding']['candidate_id']=4;a['obligation_results'].pop()
 m._record_bridge_inspection(meta,json.dumps(a),True)
 assert p._bridge_mission_evidence[-1]['outcome']=='inconclusive'
 assert not mission_verified(p._bridge_mission_evidence,g,MISSION)

def test_package_adapters_byte_identical():
 from pathlib import Path
 assert Path(planner.__file__).read_bytes()==Path(vision.__file__).read_bytes()

def test_missing_query_marker_cannot_bypass_strict_feedback_context():
 c=contract();ctx=context();ctx['visual_obligation_contract']=c
 a=grounded(answer(c));q=mission_verification_query(MISSION,[MISSION])
 assert inspection_feedback(ctx,q,json.dumps(a),True)['outcome']=='inconclusive'

@pytest.mark.parametrize('stationary',[False,True])
def test_action_rejects_lost_or_replaced_graph_contract(stationary):
 from test_bridge_action_manager import _here_manager,_persistent_manager
 m=_here_manager() if stationary else _persistent_manager();p=m._parent_node
 p._active_mission_spec=MISSION;p._visual_obligation_contract=contract()
 g=p._bridge_latest_graph;g.update(frame_id='odom',origin=[0.,0.],resolution=1.)
 g['objects'][0].update(cells=[[6,1]],representative_coordinate=[6.5,1.5])
 with pytest.raises(ValueError,match='contract unavailable'):m._build_inspect_object_request('object_4','Inspect')
 m._msg_handler.build_vlm_query_dict.assert_not_called()

def test_strict_response_cannot_reintroduce_unknown_from_text_final_gate(tmp_path):
 # Text reconciliation is permitted to support text only; missing property
 # rows still fail at the final callback boundary. Native fixture tests calls.
 c=contract();node,response,q=setup_node(tmp_path,[],query_transform=lambda q:planner.attach_query(q,c))
 a=json.loads(response.answer)
 assert a['verdict']=='unknown' and 'obligation_verification_error' in a
 assert node._infer_serialized.call_count==2
