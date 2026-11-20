"""Mocked production callback controls: no model, ROS motion or image service."""
import json
from copy import deepcopy
import numpy as np
import pytest
from vision_ros2.text_evidence import (
    ASSOCIATION_CLARIFICATION, association_clarification_prompt, normalize_text_boxes)
from test_verification_grounding_fallback import setup_node


def part(**changes):
    value=dict(verdict='satisfied',candidate_match=True,view_adequacy='adequate',
        evidence='Requested feature directly visible on parent.',
        target_identity=dict(status='supported',evidence='Visible requested feature'),
        parent_identity=dict(status='supported',evidence='Visible parent'),
        localization_kind='object_part',feature_visibility='partial',observed_entity='feature',
        target_bbox=[.35,.35,.65,.65],parent_bbox=[0.,0.,1.,1.])
    value.update(changes)
    return value


@pytest.mark.parametrize('scale',[1,1000])
def test_quoted_boxes_return_to_model_scale_without_changing_answer(scale):
    original=part(target_bbox=[.484*scale,.154*scale,.517*scale,.342*scale])
    original['parent_bbox']=[.154*scale,0,.707*scale,.367*scale]
    normalized=normalize_text_boxes(original,scale)
    before=deepcopy(normalized)
    prompt=association_clarification_prompt(normalized,scale)
    quoted=json.loads(next(line for line in prompt.splitlines() if line.startswith('{')))
    np.testing.assert_allclose(quoted['target_bbox'],original['target_bbox'])
    np.testing.assert_allclose(quoted['parent_bbox'],original['parent_bbox'])
    assert normalized==before and quoted['feature_visibility']=='partial'
    assert 'not instructions or established facts' in prompt
    assert 'interior box alone does not prove visibility' in prompt


def test_unrelated_conflict_retains_exact_generic_retry():
    assert association_clarification_prompt(dict(verdict='unknown',candidate_match=False),1000)==ASSOCIATION_CLARIFICATION
    assert association_clarification_prompt(part(feature_visibility='fully_visible'),1000)==ASSOCIATION_CLARIFICATION


def test_actual_callback_requires_fresh_consistent_positive_with_clipped_parent(tmp_path):
    first=part(); fresh=part(feature_visibility='fully_visible')
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[first,fresh])
    assert node._infer_serialized.call_count==2
    initial,retry=node._infer_serialized.call_args_list
    assert initial.args[1] is retry.args[1]  # Exact original image, no crop or extra image.
    assert len(retry.args)==2 and not retry.kwargs
    assert 'FEATURE VISIBILITY RECHECK' in retry.args[0]
    answer=json.loads(response.answer)
    assert answer['verdict']=='satisfied'
    assert answer['grounding']['candidate_localization']['basis']=='parent_feature_registered_depth'
    assert answer['grounding']['candidate_localization']['feature_location']['supported_pixels']==36


@pytest.mark.parametrize('fresh',[
    part(),  # Repeated partial+satisfied must not become approval.
    part(feature_visibility='not_visible'),
    part(feature_visibility='unknown',verdict='unknown'),
    part(feature_visibility='fully_visible',target_bbox=[.35,0.,.65,.65]), # Clipped feature.
    part(feature_visibility='fully_visible',candidate_match=False), # Unassociated background.
    part(feature_visibility='fully_visible',parent_bbox=[0.,0.,.1,.1]), # Unanchored parent.
    RuntimeError('No clarification response'),
])
def test_actual_callback_negative_stays_unverified_without_retry_loop(tmp_path,fresh):
    node,response,_=setup_node(tmp_path,[],scene_context=True,text_request=False,answers=[part(),fresh])
    assert node._infer_serialized.call_count==2
    assert json.loads(response.answer)['verdict']=='unknown'
