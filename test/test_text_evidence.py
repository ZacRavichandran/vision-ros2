import numpy as np


def test_context_box_cannot_join_foreground_wall_to_background_target():
    from vision_ros2.text_evidence import contextual_localization, localized_candidate
    seed = np.zeros((40, 80), bool)
    seed[5:35, 5:30] = True
    depth = np.full(seed.shape, 6.)
    depth[:, :30] = 2.
    k = [200., 0., 40., 0., 200., 20., 0., 0., 1.]
    answer = dict(target_bbox=[0., 0., 1., 1.], candidate_match=True,
                  view_adequacy='adequate', target_identity=dict(status='supported'))
    # The old15% shortcut accepted a box containing both objects.
    assert localized_candidate(answer, seed)['supported']
    result = contextual_localization(answer, seed, depth, k)
    assert not result['supported']
    assert result['surface']['supported']
    assert result['support_fraction'] == .375
    # A tightly localized same-surface target is still supported.
    answer['target_bbox'] = [0., 0., .375, 1.]
    assert contextual_localization(answer, seed, depth, k)['supported']


def test_context_negative_feedback_needs_explicit_visible_contradiction():
    from vision_ros2.text_evidence import contextual_localization
    seed = np.ones((20,20),bool)
    depth = np.ones(seed.shape)
    k = [100.,0.,10.,0.,100.,10.,0.,0.,1.]
    answer = dict(target_bbox=[0.,0.,1.,1.], candidate_match=True,
        view_adequacy='adequate', verdict='not_satisfied',
        target_identity=dict(status='contradicted', evidence='Visible wrong-type vehicle'),
        contradicted_requirement='Requested target identity')
    assert contextual_localization(answer,seed,depth,k)['supported']
    for field, value in [('verdict','satisfied'), ('candidate_match',False),
                         ('contradicted_requirement',''), ('view_adequacy','unknown')]:
        invalid = dict(answer, **{field:value})
        assert not contextual_localization(invalid,seed,depth,k)['supported']
from vision_ros2.text_evidence import visual_prompt, ground_text_region


def test_sparse_map_patch_can_localize_large_object_only_with_dominant_measured_surface():
    from vision_ros2.text_evidence import contextual_localization,localized_candidate
    mask=np.zeros((60,100),bool);mask[20:35,20:35]=True
    depth=np.full(mask.shape,2.);k=np.array([[100.,0,50],[0,100.,30],[0,0,1.]])
    answer=dict(candidate_match=True,view_adequacy='adequate',target_bbox=[.05,.05,.95,.95],
        target_identity=dict(status='supported'))
    assert not localized_candidate(answer,mask)['supported']
    result=contextual_localization(answer,mask,depth,k)
    assert result['supported'] and result['surface']['supported']
    # A separate neighbor cannot replace the selected map patch.
    neighbor=dict(answer,target_bbox=[.55,.05,.95,.95])
    assert not contextual_localization(neighbor,mask,depth,k)['supported']
    # A broad box containing mostly a disconnected neighbor is insufficient.
    depth[:,45:]=3.
    assert not contextual_localization(answer,mask,depth,k)['supported']
    # Visual uncertainty cannot authorize the optional surface association.
    unknown=dict(answer,target_identity=dict(status='unknown'))
    assert not contextual_localization(unknown,mask,np.full(mask.shape,2.),k)['supported']


def test_contextual_localization_rejects_two_competing_seeded_depth_surfaces():
    from vision_ros2.text_evidence import contextual_localization
    mask=np.zeros((60,100),bool);mask[20:35,20:35]=True;mask[20:35,65:80]=True
    depth=np.full(mask.shape,2.);depth[:,50:]=3.
    k=np.array([[100.,0,50],[0,100.,30],[0,0,1.]])
    answer=dict(candidate_match=True,view_adequacy='adequate',target_bbox=[.05,.05,.95,.95],
        target_identity=dict(status='supported'))
    assert not contextual_localization(answer,mask,depth,k)['supported']


def test_explicit_qwen_coordinate_conversion_preserves_raw_evidence():
    from vision_ros2.text_evidence import normalize_text_boxes
    raw = dict(text_observation=dict(bbox=[250,250,750,750]))
    converted = normalize_text_boxes(raw, 1000)
    assert converted['text_observation']['bbox'] == [.25,.25,.75,.75]
    assert raw['text_observation']['bbox'] == [250,250,750,750]
    assert ground_text_region(converted, np.ones((20,40),bool))['supported']
    for box in ([0,0,1001,800], [0,False,800,800], [0,0,float('nan'),800]):
        assert normalize_text_boxes(dict(text_observation=dict(bbox=box)),1000)['text_observation']['bbox'] is None
    assert normalize_text_boxes(converted, 1) == converted
    assert not ground_text_region(normalize_text_boxes(converted,1000),np.ones((20,40),bool))['supported']
    assert 'from 0 to 1000' in visual_prompt('TEXT_REQUIREMENT=identification_number',1000)


def test_prompt_retains_requirements_but_not_internal_identifiers():
    prompt=visual_prompt('MISSION_VERIFICATION_V2\nMISSION_KEY=secret\nCANDIDATE_JSON={"id":3}\nTEXT_REQUIREMENT=identification_number\nRead the number')
    assert 'secret' not in prompt and 'CANDIDATE_JSON' not in prompt
    assert 'TEXT_REQUIREMENT=identification_number' in prompt


def test_localization_rejects_neighbor_and_prompt_is_not_vehicle_specific():
    from vision_ros2.text_evidence import localized_candidate, candidate_view_prompt
    mask=np.zeros((40,80),bool);mask[10:30,10:30]=True
    assert localized_candidate(dict(target_bbox=[.1,.2,.4,.8]),mask)['supported']
    assert not localized_candidate(dict(target_bbox=[.6,.2,.9,.8]),mask)['supported']
    assert not localized_candidate({},mask)['supported']
    grounding=dict(crop_quality=dict(candidate_bbox=[.1,.2,.4,.8],touches_image_edge=True))
    query='MISSION_VERIFICATION_V2\nVerify only these visible target requirements: ["A valve is open"]'
    prompt=visual_prompt(query)+candidate_view_prompt(grounding)
    assert 'A valve is open' in prompt and 'unmasked RGB crop' in prompt
    assert 'vehicle' not in prompt and 'recentered' in prompt


def test_text_box_must_have_measured_candidate_support():
    mask=np.zeros((20,40),bool);mask[4:16,8:32]=True
    def check(box):return ground_text_region(dict(text_observation=dict(bbox=box)), mask)
    assert check([.25,.25,.75,.75])['supported']
    for box in (None, [], [0,0,.1,.1], [-1,0,.8,.8], [float('nan'),0,1,1], [0,0,1,1]):
        assert not check(box)['supported']


def test_surface_text_support_does_not_replace_original_candidate_association():
    from copy import deepcopy
    from vision_ros2.text_evidence import text_consistency_needed, reconcile_text_checks
    seed=np.zeros((40,80),bool);seed[5:35,5:30]=True
    surface=np.ones_like(seed)
    first=dict(candidate_match=True,target_bbox=[0,0,1,1],view_adequacy='adequate',
        target_identity=dict(status='supported'),verdict='unknown',
        text_observation=dict(kind='requested_text',status='readable',transcription='ZX-73',
                              role='unit_identifier',bbox=[.5,.25,.75,.65]))
    assert not text_consistency_needed(first,seed)
    assert text_consistency_needed(first,seed,surface)
    second=deepcopy(first);second['verdict']='satisfied'
    assert reconcile_text_checks(first,second,seed,surface)['verdict']=='satisfied'
    second['target_bbox']=[.5,0,1,1]  # A surface cannot certify a different visual object.
    assert reconcile_text_checks(first,second,seed,surface)['verdict']=='unknown'


def test_text_prompt_has_one_complete_schema_and_retains_exact_mission():
    import json
    query=('MISSION_VERIFICATION_V2\nMISSION_KEY=not-visible-secret\nCANDIDATE_JSON={}\n'
           'TEXT_REQUIREMENT=identification_number\n'
           'Verify only these visible target requirements: ["police car and readable unit number"]\n'
           'Return ONLY JSON: {"verdict":"satisfied"}. Append target_identity and text_observation.')
    prompt=visual_prompt(query)
    assert 'not-visible-secret' not in prompt and 'CANDIDATE_JSON' not in prompt
    assert 'police car and readable unit number' in prompt
    assert 'target_identity: object with status (supported, contradicted, unknown)' in prompt
    assert 'text_observation: object with kind (identification_number)' in prompt
    assert 'Unreadable or absent text means unknown, NEVER not_satisfied' in prompt
    assert prompt.count('Return ONLY JSON')==1


def test_nontext_prompt_uses_exact_requirements_without_unrequested_text_or_plate_fields():
    from vision_ros2.vlm.ollama import verification_schema
    query=('MISSION_VERIFICATION_V2\nMISSION_KEY=secret_transport_key\nCANDIDATE_JSON={}\n'
        'Verify only these visible target requirements: ["A potential source of assistance with visible evidence of its purpose"]\n'
        'Return ONLY JSON: {}. For a plate mission also return plate_bbox.\n'
        'PLANNER_OBSERVATION_QUESTION=Assume this is an assistance point.')
    prompt=visual_prompt(query,1000)
    assert 'EXACT requested category or purpose' in prompt and 'coordinates 0..1000' in prompt
    assert 'secret_transport_key' not in prompt and 'Assume' not in prompt and 'plate_bbox' not in prompt
    assert 'plate_bbox' not in verification_schema(prompt)['properties']
    assert 'text_observation' not in verification_schema(prompt)['properties']
    assert 'Appearance does not establish staffing' in prompt


def test_explicit_wrong_identity_is_rejected_but_unreadable_number_is_not():
    from vision_ros2.text_evidence import reconcile_text_verdict
    value=dict(verdict='unknown',candidate_match=True,view_adequacy='adequate',
        target_identity=dict(status='contradicted',evidence='Ambulance markings'),
        contradicted_requirement='police car')
    assert reconcile_text_verdict(value)['verdict']=='not_satisfied'
    value['view_adequacy']='inadequate'
    assert reconcile_text_verdict(value)['verdict']=='unknown'
    value.update(verdict='not_satisfied',target_identity=dict(status='supported',evidence='POLICE'),
                 contradicted_requirement='Number unreadable')
    assert reconcile_text_verdict(value)['verdict']=='unknown'


def test_association_clarification_requires_measured_localization_and_explicit_contradiction():
    from vision_ros2.text_evidence import association_clarification_needed
    mask=np.ones((20,20),bool)
    answer=dict(candidate_match=False,target_bbox=[0,0,1,1],
        target_identity=dict(status='contradicted',evidence='red surface'),contradicted_requirement='blue surface')
    assert association_clarification_needed(answer,mask)
    assert not association_clarification_needed(dict(answer,target_bbox=[0,0,.1,.1]),mask)
    assert not association_clarification_needed(dict(answer,candidate_match=True),mask)
    assert not association_clarification_needed(dict(answer,contradicted_requirement=''),mask)


def test_explicit_association_and_conflicting_identity_cannot_be_mission_evidence():
    from vision_ros2.text_evidence import normalize_candidate_association,consistent_verification
    value=dict(candidate_association='one_identifiable_object',candidate_match=False,
        target_identity=dict(status='supported',evidence='broad category'),
        contradicted_requirement='requested subtype',verdict='satisfied')
    value=normalize_candidate_association(value)
    assert value['candidate_match']
    guarded=consistent_verification(value)
    assert guarded['verdict']=='unknown' and guarded['target_identity']['status']=='unknown'
    for state in ('ambiguous','not_visible','malformed'):
        assert not normalize_candidate_association(dict(candidate_association=state,candidate_match=True))['candidate_match']


def test_generic_nontext_verification_cannot_satisfy_a_contradicted_identity():
    from vision_ros2.text_evidence import consistent_verification,association_clarification_needed
    value=dict(candidate_match=True,target_identity=dict(status='contradicted',evidence='closed valve'),
               verdict='satisfied',contradicted_requirement='')
    assert association_clarification_needed(value,None)
    assert consistent_verification(value)['verdict']=='unknown'


def test_text_verification_does_not_receive_planner_suggested_answer():
    query=('MISSION_VERIFICATION_V2\nTEXT_REQUIREMENT=identification_number\n'
           'Verify only these visible target requirements: ["Read the generator serial number"]\n'
           'PLANNER_OBSERVATION_QUESTION=Confirm suggested value ZX-73')
    prompt=visual_prompt(query)
    assert 'generator serial number' in prompt
    assert 'ZX-73' not in prompt


def test_readable_text_requires_agreement_and_grounded_role():
    from copy import deepcopy
    from vision_ros2.text_evidence import text_consistency_needed, reconcile_text_checks
    mask=np.ones((40,80),bool)
    first=dict(candidate_match=True,target_bbox=[0,0,1,1],view_adequacy='adequate',
        target_identity=dict(status='supported',evidence='generator label'),verdict='unknown',
        text_observation=dict(kind='requested_text',status='readable',transcription='ZX-73',
                              role='unit_identifier',bbox=[.25,.25,.75,.5]))
    assert text_consistency_needed(first,mask)
    second=deepcopy(first);second['verdict']='satisfied'
    assert reconcile_text_checks(first,second,mask)['verdict']=='satisfied'
    for field,value in [('transcription','ZX-78'),('role','emergency_contact'),('status','unreadable')]:
        wrong=deepcopy(second);wrong['text_observation'][field]=value
        guarded=reconcile_text_checks(first,wrong,mask)
        assert guarded['verdict']=='unknown'
        assert guarded['text_observation']['transcription']==''
    assert reconcile_text_checks(first,{},mask)['verdict']=='unknown'
    wrong=deepcopy(second);wrong['target_bbox']=[0,0,.1,.1]
    assert reconcile_text_checks(first,wrong,mask)['verdict']=='unknown'
    second['verdict']='unknown'
    assert reconcile_text_checks(first,second,mask)['verdict']=='unknown'
    unreadable=deepcopy(first);unreadable['text_observation']['status']='unreadable'
    assert not text_consistency_needed(unreadable,mask)


def test_first_pass_separates_legible_characters_from_role_and_object_truncation():
    from vision_ros2.vlm.ollama import verification_schema
    query=('MISSION_VERIFICATION_V2\nTEXT_REQUIREMENT=requested_text\n'
           'Verify only these visible target requirements: ["Read the generator serial marking"]\n'
           'PLANNER_OBSERVATION_QUESTION=Suggested answer ZX-73')
    prompt=visual_prompt(query,1000)
    assert 'ZX-73' not in prompt
    assert 'record their transcription even when their role is unknown' in prompt
    assert 'cropping unrelated parts of the object' in prompt
    assert 'verdict=unknown' in prompt
    schema=verification_schema(prompt)
    fields=list(schema['properties'])
    assert fields.index('text_observation') < fields.index('verdict')
    assert fields.index('evidence') < fields.index('verdict')
    assert set(schema['required'])==set(fields)
    # Non-text missions retain identity/localization and the same verdict enum.
    plain=verification_schema('MISSION_VERIFICATION_V2\nIs the valve open?')
    assert 'text_observation' not in plain['properties']
    assert plain['properties']['verdict']['enum']==['satisfied','not_satisfied','unknown']


def test_focused_text_preserves_pixels_and_requires_supported_unclipped_marking():
    from copy import deepcopy
    from vision_ros2.text_evidence import focused_text_view,text_detail_prompt
    mask=np.ones((100,200),bool)
    image=np.arange(100*200*3,dtype=np.uint8).reshape(100,200,3)
    answer=dict(candidate_match=True,target_bbox=[0,0,1,1],view_adequacy='adequate',
        target_identity=dict(status='supported',evidence='generator'),
        text_observation=dict(status='unreadable',bbox=[.4,.4,.6,.6]))
    detail,meta=focused_text_view(answer,image,mask)
    l,t,r,b=meta['source_bbox_xyxy'];scale=meta['scale']
    assert np.array_equal(detail[::scale,::scale],image[t:b,l:r])
    assert max(detail.shape[:2])<=512 and scale<=4
    assert 'image 1 coordinates 0..1000' in text_detail_prompt(meta,1000)
    for field,value in [('candidate_match',False),('view_adequacy','inadequate'),
                        ('target_identity',{'status':'unknown'}),
                        ('text_observation',{'status':'unreadable','bbox':[0,.4,.3,.6]})]:
        bad=deepcopy(answer);bad[field]=value
        assert focused_text_view(bad,image,mask) is None
    assert focused_text_view(answer,image,np.zeros_like(mask)) is None


def test_focused_reads_must_localize_text_in_the_original_detail_region():
    from vision_ros2.text_evidence import text_in_detail
    metadata={'source_bbox_xyxy':[60,30,140,70]}
    assert text_in_detail({'text_observation':{'bbox':[.4,.4,.6,.6]}},metadata,(100,200,3))
    for box in ([0,0,.2,.2],[.6,.6,1.,1.],None,[0,0,float('nan'),1]):
        assert not text_in_detail({'text_observation':{'bbox':box}},metadata,(100,200,3))
