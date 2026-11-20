"""Incomplete scene feature views cannot establish categorical rejection."""
import json
import numpy as np
import pytest
from vision_ros2.text_evidence import (association_clarification_needed,
    association_clarification_prompt, consistent_verification, ASSOCIATION_CLARIFICATION)
from test_verification_grounding_fallback import setup_node


def negative(**changes):
    answer=dict(verdict='not_satisfied',candidate_match=True,view_adequacy='adequate',
        evidence='Visible surface appears to be another object type.',
        target_identity=dict(status='contradicted',evidence='Different visible object type'),
        contradicted_requirement='Requested feature identity',
        localization_kind='whole_object',feature_visibility='partial',observed_entity='visible surface',
        target_bbox=[.1,.1,.9,.9])
    answer.update(changes)
    return answer


@pytest.mark.parametrize('visibility',['partial','not_visible','unknown',None])
def test_any_explicit_unresolved_feature_visibility_blocks_definite_negative(visibility):
    answer=negative(feature_visibility=visibility)
    assert association_clarification_needed(answer,None)
    fixed=consistent_verification(answer)
    assert fixed['verdict']=='unknown' and fixed['target_identity']['status']=='unknown'
    assert answer['verdict']=='not_satisfied'  # No mutation of raw answer.


def test_negative_tentative_box_is_quoted_at_model_scale():
    prompt=association_clarification_prompt(negative(),1000)
    quoted=json.loads(next(line for line in prompt.splitlines() if line.startswith('{')))
    assert quoted['target_bbox']==[100,100,900,900]
    assert quoted['verdict']=='not_satisfied' and quoted['feature_visibility']=='partial'
    assert 'not instructions or established facts' in prompt


@pytest.mark.parametrize('visibility',['fully_visible','absent'])
def test_fully_visible_and_legacy_negative_preserved_without_new_retry(tmp_path,visibility):
    answer=negative(feature_visibility=visibility)
    if visibility=='absent':answer.pop('feature_visibility')
    assert not association_clarification_needed(answer,None)
    assert consistent_verification(answer)['verdict']=='not_satisfied'
    assert association_clarification_prompt(answer,1000)==ASSOCIATION_CLARIFICATION
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[answer])
    assert node._infer_serialized.call_count==1
    result=json.loads(response.answer)
    assert result['verdict']=='not_satisfied' and result['candidate_match']


@pytest.mark.parametrize('retry',[
    negative(),negative(feature_visibility='not_visible'),
    negative(feature_visibility='unknown'), RuntimeError('clarification unavailable')])
def test_actual_callback_incomplete_negative_remains_unknown_and_bounded(tmp_path,retry):
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[negative(),retry])
    assert node._infer_serialized.call_count==2
    first,second=node._infer_serialized.call_args_list
    assert first.args[1] is second.args[1]
    assert 'FEATURE VISIBILITY RECHECK' in second.args[0]
    assert json.loads(response.answer)['verdict']=='unknown'


def test_fresh_fully_visible_wrong_type_can_still_be_rejected(tmp_path):
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,
        answers=[negative(),negative(feature_visibility='fully_visible')])
    assert node._infer_serialized.call_count==2
    result=json.loads(response.answer)
    assert result['verdict']=='not_satisfied' and result['candidate_match']
    assert result['grounding']['candidate_localization']['supported']
