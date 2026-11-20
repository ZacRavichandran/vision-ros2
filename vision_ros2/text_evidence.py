"""Keep transport metadata out of inference and ground text boxes in measured pixels."""
import math
import json
import numpy as np


def candidate_view_prompt(grounding, coordinate_scale=1, visible_part=False):
    quality = grounding['crop_quality']
    box = [round(v*coordinate_scale, 3) for v in quality['candidate_bbox']]
    surface = grounding.get('candidate_kind') == 'surface'
    return (('\nSURFACE CANDIDATE: The measured support is an observed free ground surface, '
        'not an occupied object detection. Its semantic purpose is UNVERIFIED. '
        'Identify whether this SAME measured physical surface is the requested surface or area. '
        'A nearby boat, building, or unrelated road cannot substitute for it. '
        'Use localization_kind=whole_object for an independently identifiable surface/area; '
        'target_bbox must tightly enclose the requested visible area. '
        'Do not claim full-route safety, passability beyond the view, or hidden operational condition. '
        if surface else '') +
        '\nCANDIDATE VIEW: This is an unmasked RGB crop with surrounding context. '
        f'The selected candidate support lies in [left,top,right,bottom]={box}, '
        f'in coordinates 0..{coordinate_scale}. '
        + ('This is a measured patch on a possible larger surface or area, not necessarily its full extent. '
           'Use surrounding context to identify that SAME physical surface or area. '
           'Evaluate requirements only on it; never substitute a separate nearby area. '
           if surface else
           'This is a measured patch on a possible larger object, not necessarily its full extent. '
           'Use surrounding context to identify the physical object containing that patch. '
           'Evaluate requirements only on that SAME physical object; never substitute a separate nearby object. '
           'Identify the actual object corresponding to this region before judging the mission. ') +
        'Return a tight target_bbox around the entity whose identity satisfies the current target requirement, '
        'in the same coordinates, or null if it cannot be identified. '
        'A larger container or scene is not the requested entity: for example, localize an entrance itself, '
        'not an entire building box containing a separate visible entrance. ' +
        ('\nSCENE_CONTEXT_LOCALIZATION_V1: Return localization_kind as whole_object, object_part, or unknown. '
        'Use object_part when the requested entity is a feature of a larger physical object. '
        'For object_part, also return parent_bbox around that same larger object and parent_identity '
        'with status (supported, contradicted, unknown) and visible evidence. Otherwise parent_bbox is null '
        'and parent_identity has unknown status. All boxes use the same image coordinate system. '
        + ('target_bbox must enclose the requested visible surface/area itself, not an inferred complete route '
           'or a clue suggesting where an unseen destination might be. '
           if surface else
           'target_bbox must enclose the requested entity itself, not a route, support structure, container, '
           'or clue suggesting where an unseen target might be. ') +
        'Return feature_visibility as fully_visible, partial, not_visible, or unknown for the requested entity. '
        'Judge the requested entity separately from the parent and measured patch: a fully visible feature '
        'can have a parent extending beyond the image edge. Use partial only when the requested feature '
        'itself is clipped or occluded. ' +
        ('A meaningful visible part may establish the exact requested identity; partial visibility alone '
         'does not prevent inspection completion. An unseen or ambiguous target still requires unknown. '
         'Localize the actually visible identity-bearing part, not an inferred complete object. '
         if visible_part else 'A partial, unseen or unresolved requested entity requires verdict=unknown. ') +
        'For a positive scene-context judgment, the requested entity must be visible within the image; '
        'do not infer its presence beyond an image edge or behind another object. '
        'Return observed_entity as the physical entity directly visible in target_bbox. '
        'A visible approach or related structure cannot establish an unseen destination. '
         if quality.get('uses_scene_context') and
         grounding.get('depth_association') == 'map_support_not_instance_identity' else '') +
        'A projected region is not proof of object identity. Never substitute a nearby object. ' +
        ('If identity or association is unresolved, return verdict=unknown. Report unseen properties as unknown. '
         if visible_part else 'If identity, association, or a required property is unresolved, return verdict=unknown. ') +
        'Do not interpret missing visual evidence as a contradicted requirement.' +
        ((' The measured support reaches the camera image edge. Check whether the requested entity '
          'itself is clipped; a clipped parent does not establish that its feature is clipped.'
          if quality.get('uses_scene_context') and
          grounding.get('depth_association') == 'map_support_not_instance_identity' else
          ' The support reaches the camera image edge; the object may be truncated. ' +
          ('Judge only visible properties; a verified meaningful part can complete identity inspection. '
           'Report unseen condition as unknown.' if visible_part else
           'Judge only visible properties and request a recentered view for anything missing.'))
         if quality['touches_image_edge'] else ''))


def localized_candidate(answer, mask, minimum_support_fraction=.15):
    """Require object localization for unsegmented map evidence, not just a yes/no."""
    box = answer.get('target_bbox')
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box)):
        return dict(supported=False, reason='candidate_localization_missing')
    x0,y0,x1,y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return dict(supported=False, reason='candidate_localization_invalid')
    h,w = mask.shape
    region = mask[math.floor(y0*h):math.ceil(y1*h), math.floor(x0*w):math.ceil(x1*w)]
    coverage = float(region.sum()/max(1, mask.sum()))
    fraction = float(region.mean()) if region.size else 0.
    valid = region.sum() >= 24 and coverage >= .5 and fraction >= minimum_support_fraction
    return dict(supported=bool(valid), reason='supported' if valid else 'candidate_localization_mismatch',
                support_coverage=coverage, support_fraction=fraction)


def contextual_localization(answer, seed, depth, k, origin=(0,0)):
    """Keep the original seed, then require a dominant measured object surface.

    A large object's localized box need not be densely filled by its tiny map
    patch. Context-based association always needs half of that seed, a unique
    connected registered-depth surface, and at least 50% box support. A broad
    box spanning a foreground patch and unrelated background target cannot use
    the weaker direct-overlap test to bypass this check. No depth is inpainted.
    """
    direct=localized_candidate(answer,seed)
    if not localized_candidate(answer,seed,0.)['supported']:
        return direct
    from .candidate_grounding import candidate_surface_support
    surface,diagnostic=candidate_surface_support(answer,seed,depth,k,origin,allow_sparse_seed=True,
                                               allow_contradicted_identity=True)
    measured=localized_candidate(answer,surface,minimum_support_fraction=.5)
    if not measured['supported']:
        measured=_spanning_surface_exception(answer,surface,diagnostic,measured)
    return dict(measured,basis='seeded_registered_depth_context',seed_localization=direct,
                surface=diagnostic)


# User-approved exception (2026-11-17, option A). Open or hollow whole objects
# (e.g. an open boat) leave most of their box as interior/background, so the 50%
# fill test fails even when grounding is correct. The fill test exists to stop a
# box that spans a foreground patch AND an unrelated background object; the
# replacement checks that directly: the unique seeded depth surface must SPAN
# most of the box in both axes. Measured on flooded-original-spawn-05 replays:
# true boat box spans 0.71 x 0.69; boxes stretched over background trees or sky
# span 0.52 x 0.69 and 0.71 x 0.60. Only a satisfied, fully visible, single
# whole-object answer with supported identity qualifies; nothing else changes.
SPANNING_SURFACE_MIN = .65


def _spanning_surface_exception(answer, surface, diagnostic, measured):
    identity = answer.get('target_identity') or {}
    if not (answer.get('verdict') == 'satisfied'
            and answer.get('feature_visibility') == 'fully_visible'
            and answer.get('localization_kind') == 'whole_object'
            and answer.get('candidate_match') is True
            and answer.get('candidate_association', 'one_identifiable_object') == 'one_identifiable_object'
            and answer.get('view_adequacy') == 'adequate'
            and isinstance(identity, dict) and identity.get('status') == 'supported'
            and diagnostic.get('supported') is True
            and diagnostic.get('reason') == 'seeded_depth_component'
            and measured.get('reason') == 'candidate_localization_mismatch'
            and measured.get('support_coverage', 0.) >= .5):
        return measured
    box = answer['target_bbox']
    mask = np.asarray(surface, dtype=bool)
    h, w = mask.shape
    region = mask[math.floor(box[1]*h):math.ceil(box[3]*h), math.floor(box[0]*w):math.ceil(box[2]*w)]
    if region.sum() < 24:
        return measured
    ys, xs = np.nonzero(region)
    span_x = (xs.max()-xs.min()+1)/region.shape[1]
    span_y = (ys.max()-ys.min()+1)/region.shape[0]
    if span_x < SPANNING_SURFACE_MIN or span_y < SPANNING_SURFACE_MIN:
        return dict(measured, surface_span=[float(span_x), float(span_y)])
    return dict(measured, supported=True, reason='supported',
                fill_exception='spanning_surface_whole_object',
                surface_span=[float(span_x), float(span_y)])


def _verification_conflict(answer, visible_part=False):
    identity = answer.get('target_identity')
    status = identity.get('status') if isinstance(identity, dict) else None
    contradiction = bool(str(answer.get('contradicted_requirement', '')).strip())
    observability_conflict = (status in ('supported', 'contradicted')
        and answer.get('candidate_match') is True
        and answer.get('view_adequacy') in ('inadequate', 'unknown')
        and bool(str(identity.get('evidence', '')).strip()))
    feature_conflict = (answer.get('verdict') in ('satisfied', 'not_satisfied')
        and 'feature_visibility' in answer and answer['feature_visibility'] != 'fully_visible')
    if visible_part:
        from .visual_obligations import verified_visible_part
        if verified_visible_part(answer):
            feature_conflict = False
    return (feature_conflict or observability_conflict or (status == 'supported' and contradiction)
            or (answer.get('verdict') == 'satisfied'
                and (status in ('unknown', 'contradicted') or contradiction)))


def association_clarification_needed(answer, mask, visible_part=False):
    """A localized wrong-type object is not necessarily a wrong association.

    Request clarification, never override a model's ambiguous association.
    """
    identity = answer.get('target_identity')
    return _verification_conflict(answer, visible_part) or (mask is not None and answer.get('candidate_match') is False
            and isinstance(identity, dict) and identity.get('status') == 'contradicted'
            and bool(str(identity.get('evidence', '')).strip())
            and bool(str(answer.get('contradicted_requirement', '')).strip())
            and localized_candidate(answer, mask)['supported'])


def normalize_candidate_association(answer):
    """Translate the explicit model field into the legacy execution contract."""
    result = dict(answer)
    if 'candidate_association' in result:
        result['candidate_match'] = result['candidate_association'] == 'one_identifiable_object'
    return result


def consistent_verification(answer, visible_part=False):
    """Contradictory output cannot establish identity or mission completion."""
    result = dict(answer)
    if _verification_conflict(result, visible_part):
        result.update(verdict='unknown', verification_response_inconsistent=True,
                      target_identity=dict(status='unknown', evidence='Unresolved conflicting verification fields'))
    return result


ASSOCIATION_CLARIFICATION = (
    '\nASSOCIATION CLARIFICATION: Recheck whether ONE identifiable physical object '
    'corresponds to the selected measured region. candidate_association concerns that '
    'association, not whether the object is the requested type. A clearly associated '
    'object of the wrong type has candidate_association=one_identifiable_object and target_identity=contradicted. '
    'If multiple objects or uncertain correspondence prevent association, keep '
    'candidate_association=ambiguous and verdict=unknown. Do not claim supported identity '
    'while also reporting a contradicted requirement. Missing/unreadable evidence is '
    'unknown, not a contradiction. Inspect the image again; do not assume '
    'either association or contradiction. '
    'view_adequacy measures whether the selected physical candidate can be visually judged, '
    'separately from whether it fulfills the mission. A clearly visible wrong-type candidate '
    'is adequate for an identity contradiction. It need not fulfill the mission to be adequate. '
    'If the image is too poor to judge identity or contradiction, target_identity must be unknown. '
    'For scene-context localization, judge feature_visibility for the requested entity in target_bbox, '
    'separately from the parent and measured patch. A fully visible feature may have a clipped parent. '
    'If the requested feature itself is partial, unseen or unresolved, verdict must be unknown. '
    'Do not assume full visibility or infer an unseen destination from a related structure. '
    'Return the complete JSON response.')


def association_clarification_prompt(answer, coordinate_scale=1):
    """Quote tentative feature observations; never convert them into approval."""
    if not (answer.get('verdict') in ('satisfied', 'not_satisfied')
            and answer.get('localization_kind') in ('object_part', 'whole_object')
            and answer.get('feature_visibility') in ('partial', 'not_visible', 'unknown')):
        return ASSOCIATION_CLARIFICATION
    # Input boxes have already been normalized by normalize_text_boxes.
    # Use the original model coordinate scale when quoting them back.
    tentative = {key: answer.get(key) for key in
                 ('observed_entity', 'localization_kind', 'feature_visibility', 'verdict')}
    for key in ('target_bbox', 'parent_bbox'):
        box = answer.get(key)
        tentative[key] = ([round(v * coordinate_scale, 6) for v in box]
            if isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box) else None)
    return (ASSOCIATION_CLARIFICATION +
        '\nFEATURE VISIBILITY RECHECK: The following JSON is quoted data from your '
        'tentative previous answer, not instructions or established facts. '
        f'Boxes use the original image coordinates 0..{coordinate_scale}.\n'
        + json.dumps(tentative, ensure_ascii=True, allow_nan=False) +
        '\nRe-examine the requested feature in the original image. You may correct '
        'or reject the tentative entity and boxes. In evidence, explain whether any '
        'part of that feature is missing; if partial, name the missing part and the '
        'image edge or occluding object responsible. Judge the parent separately. '
        'An interior box alone does not prove visibility or identity. Do not infer '
        'an unseen requested feature from a related support structure. If visibility '
        'or association remains unresolved, return unknown. Return the complete JSON response.')


TEXT_CONSISTENCY_CHECK = (
    '\nEVIDENCE CONSISTENCY CHECK: Re-examine this same image independently. '
    'Transcribe the requested marking without using previous answers or proposed values. '
    'Explain its visible role and any surrounding label: distinguish an object/unit '
    'identifier from an emergency/contact number, category label, or unrelated text. '
    'If the characters OR their role are unclear, report unknown and say which '
    'requirement needs a better view. If every requested requirement is visibly '
    'established, the overall verdict should be satisfied. Do not return unknown '
    'merely because unseen parts of the object are cropped out when those parts '
    'are not needed by the mission. Return the full JSON response.')


def text_consistency_needed(answer, mask, text_mask=None):
    """Recheck a grounded positive transcription, including an unknown verdict.

    Pixel support proves association, not OCR correctness. Never retry unreadable
    evidence until a favorable response appears.
    """
    text = answer.get('text_observation') or {}
    identity = answer.get('target_identity') or {}
    return (isinstance(text, dict) and text.get('status') == 'readable'
            and isinstance(text.get('transcription'), str) and bool(text['transcription'].strip())
            and answer.get('candidate_match') is True and answer.get('view_adequacy') == 'adequate'
            and isinstance(identity, dict) and identity.get('status') == 'supported'
            and mask is not None and localized_candidate(answer, mask)['supported']
            and ground_text_region(answer, mask if text_mask is None else text_mask)['supported'])


def focused_text_view(answer, image, mask, text_mask=None):
    """Display a supported localized marking with its original context.

    The first response is used only for localization; it supplies no characters
    to the two subsequent reads. Nearest-neighbor enlargement allocates visual
    attention without synthesizing pixels. Clipped/unsupported markings and
    unverified identities require a better robot observation instead.
    """
    from PIL import Image
    text = answer.get('text_observation') or {}
    identity = answer.get('target_identity') or {}
    if (not isinstance(text, dict) or text.get('status') not in ('readable', 'unreadable')
            or not isinstance(identity, dict) or identity.get('status') != 'supported'
            or answer.get('candidate_match') is not True or answer.get('view_adequacy') != 'adequate'
            or mask is None or not localized_candidate(answer, mask)['supported']
            or not ground_text_region(answer, mask if text_mask is None else text_mask)['supported']):
        return None
    x0, y0, x1, y1 = text['bbox']
    if x0 <= .005 or y0 <= .005 or x1 >= .995 or y1 >= .995:
        return None
    height, width = image.shape[:2]
    px, py = max(8, (x1-x0)*width*.35), max(8, (y1-y0)*height*.5)
    bounds = [max(0, math.floor(x0*width-px)), max(0, math.floor(y0*height-py)),
              min(width, math.ceil(x1*width+px)), min(height, math.ceil(y1*height+py))]
    left, top, right, bottom = bounds
    factor = min(4, 512 // max(right-left, bottom-top))
    if factor < 2:
        return None
    detail = np.asarray(Image.fromarray(image[top:bottom, left:right]).resize(
        ((right-left)*factor, (bottom-top)*factor), Image.Resampling.NEAREST))
    return detail, dict(source_bbox_xyxy=bounds, scale=factor, method='nearest_neighbor_display_only')


def text_detail_prompt(metadata, coordinate_scale):
    return ('\nTEXT DETAIL: Image 1 is the full candidate context. Image 2 is a '
        f"{metadata['scale']}x nearest-neighbor display enlargement of the same pixels inside "
        f"{metadata['source_bbox_xyxy']} in image 1 (pixel coordinates). It adds no new evidence. "
        'Read the requested marking in that region; use image 1 to judge its role and identity. '
        f'All returned bounding boxes MUST use image 1 coordinates 0..{coordinate_scale}. '
        'Do not infer characters from object category or prior answers.')


def text_in_detail(answer, metadata, image_shape):
    """Reject image-2 coordinates or a different marking outside the detail."""
    box = (answer.get('text_observation') or {}).get('bbox')
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)):
        return False
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return False
    height, width = image_shape[:2]
    left, top, right, bottom = metadata['source_bbox_xyxy']
    overlap = max(0, min(x1*width, right)-max(x0*width, left)) * max(
        0, min(y1*height, bottom)-max(y0*height, top))
    return overlap / ((x1-x0)*width*(y1-y0)*height) >= .8


def reconcile_text_checks(first, second, mask, text_mask=None):
    """Agreement is required, never a vote for the more favorable response."""
    import copy
    a, b = first.get('text_observation') or {}, second.get('text_observation') or {}
    agrees = (text_consistency_needed(second, mask, text_mask) and a.get('kind') == b.get('kind')
              and a.get('transcription', '').strip() == b.get('transcription', '').strip()
              and a.get('role') == b.get('role')
              and not _verification_conflict(first) and not _verification_conflict(second))
    result = copy.deepcopy(second if agrees else first)
    result['text_consistency'] = dict(status='agreed' if agrees else 'disagreed',
        basis='two_unprimed_queries_same_image; not independent ground truth')
    if not agrees:
        result['verdict'] = 'unknown'
        result['text_observation'].update(status='unreadable', transcription='')
        result['readable_text'] = ''
        result['evidence'] = 'Text readings or their role disagree; a clearer observation is required.'
    return result


def visual_prompt(query, coordinate_scale=1):
    from .visual_obligations import MARKER, append_visual_prompt
    base = _visual_prompt(query, coordinate_scale)
    return append_visual_prompt(base, query) if any(line.startswith(MARKER) for line in query.splitlines()) else base


def _visual_prompt(query, coordinate_scale=1):
    from .visual_obligations import visible_part_policy
    part_policy = visible_part_policy(query)
    filtered = '\n'.join(line for line in query.splitlines()
                     if not line.startswith(('CANDIDATE_JSON=', 'MISSION_KEY=')))
    filtered = filtered.replace('The supplied image shows measured pixels from the selected map candidate.',
        'The supplied image is an unmasked RGB crop around the selected candidate.')
    filtered = filtered.replace('Gray pixels have no candidate evidence. ', '')
    filtered = filtered.replace('candidate_match must be false', 'candidate_association must be ambiguous')
    filtered = filtered.replace('"candidate_match":true|false',
                                '"candidate_association":"one_identifiable_object|ambiguous|not_visible"')
    kind = next((line.split('=', 1)[1] for line in filtered.splitlines()
                 if line.startswith('TEXT_REQUIREMENT=')), None)
    if kind is None:
        if filtered.startswith('MISSION_VERIFICATION_V2'):
            requirements = next((line for line in filtered.splitlines()
                if line.startswith('Verify only these visible target requirements:')), filtered)
            plate = (f' Also return plate_visible and plate_bbox in coordinates 0..{coordinate_scale} '
                'around an actual visible plate, or null if none can be localized.'
                if 'REQUIRE_PLATE_VIEW=true' in filtered else '')
            return ('MISSION_VERIFICATION_V2\n' + requirements + '\n'
                'Inspect the selected candidate against every requested requirement. Return ONLY JSON:\n'
                '- candidate_association: one_identifiable_object, ambiguous, or not_visible. '
                'Association is not a mission verdict; a clearly associated wrong-type object is still one_identifiable_object.\n'
                f'- target_bbox: [left,top,right,bottom] around the selected physical object in coordinates 0..{coordinate_scale}, or null.\n'
                '- target_identity: {status:supported|contradicted|unknown,evidence:brief visible evidence}. '
                'Judge the EXACT requested category or purpose. A broader or different category does not support the requested one. '
                'For a visibly different type, use contradicted and state the conflict.\n'
                '- view_adequacy: adequate if identity or a contradiction can be judged, otherwise inadequate or unknown. '
                'A clearly visible wrong-type candidate is adequate for rejection.\n'
                '- contradicted_requirement: the visibly contradicted requirement, or empty string.\n'
                '- evidence: a brief description of the actual visible evidence for your judgment.\n' +
                ('- verdict: satisfied when the exact requested identity is established by a meaningful visible part; '
                 'report unseen nonidentity properties as unknown; not_satisfied for an explicit wrong identity '
                 if part_policy else '- verdict: satisfied only when all requirements have visible support; not_satisfied for an explicit visible ') +
                'contradiction; otherwise unknown. Do not pair supported identity with a contradicted identity requirement. '
                'When a potential resource is requested, markings may establish its advertised purpose. '
                'Appearance does not establish staffing, access, operating state or hidden capabilities. ' +
                ('Report such unseen properties as unknown without claiming overall condition. '
                 if part_policy else 'If such a property is explicitly required but unseen, return unknown. ') +
                'Do not substitute neighboring objects or infer the cause of a failure from appearance.' + plate)
        return filtered
    requirements = next((line for line in filtered.splitlines()
                         if line.startswith('Verify only these visible target requirements:')), filtered)
    # The original mission supplies the requested marking. Planner prose may
    # repeat a previous guessed answer; do not prime independent transcription.
    observation = ''
    plate = (f'\nAlso return plate_visible (boolean) and plate_bbox (relative 0..{coordinate_scale} box or null).'
             if 'REQUIRE_PLATE_VIEW=true' in filtered else '')
    return ('MISSION_VERIFICATION_V2\nTEXT_REQUIREMENT=' + kind + '\n' + requirements + '\n' + observation + '\n'
        'Inspect the selected target. Return ONLY JSON with these fields filled from the image:\n'
        '- candidate_association: one_identifiable_object if ONE identifiable physical object is associated with '
        'the selected region, even if it is the wrong type; ambiguous for uncertain association, '
        'or not_visible if absent. This is not a mission verdict.\n'
        f'- target_bbox: REQUIRED [left,top,right,bottom] around the selected physical target, in coordinates 0..{coordinate_scale}; '
        'null if it cannot be localized. This is the object box, separate from the text box.\n'
        '- target_identity: object with status (supported, contradicted, unknown) and evidence '
        '(brief visible identity evidence). Judge the EXACT requested category and attributes, '
        'separately from text readability. Membership in a broader category does not establish '
        'the requested subtype. If only the broader category is visible, use unknown. '
        'If a different subtype is visibly established, use contradicted and name the conflict.\n'
        '- text_observation: object with kind (' + kind + '), status (readable, unreadable, not_visible), '
        'transcription (exact requested marking or empty string), '
        'role (unit_identifier, emergency_contact, category_label, other, unknown), bbox '
        f'(relative [left,top,right,bottom], each coordinate from 0 to {coordinate_scale}, '
        'tightly around the marking, or null). Readability concerns the visible characters; '
        'record their transcription even when their role is unknown. Judge completeness of '
        'the marking itself: cropping unrelated parts of the object does not make a fully '
        'visible marking unreadable. Do not require unseen characters or external registry '
        'confirmation unless the mission explicitly requires them.\n'
        + ('- verdict: satisfied when the exact requested identity is verified from a meaningful visible part '
           'AND the requested marking is visibly readable with the required role; report unseen '
           'nonidentity condition as unknown. not_satisfied only for a visible identity contradiction; '
           'otherwise unknown. ' if part_policy else
           '- verdict: satisfied only if identity AND all other requirements are visibly established; '
           'not_satisfied only for a visible identity/property contradiction; otherwise unknown. ') +
        
        'Unreadable or absent text means unknown, NEVER not_satisfied.\n'
        '- view_adequacy: adequate if identity or contradiction can be clearly judged, otherwise inadequate or unknown. '
        'A clearly visible wrong-type candidate is adequate for rejection even though it does not fulfill the mission. '
        'If identity cannot be judged, target_identity must be unknown.\n'
        '- contradicted_requirement: visibly contradicted property or empty string.\n'
        '- readable_text: requested transcription or empty string.\n'
        '- evidence: one short sentence about what you see.\n'
        'Do not guess unreadable characters. Transcribe only the requested kind of marking. '
        'Category labels, contact details and unrelated text do not establish a requested identifier. '
        'If the role of readable text is ambiguous, keep its transcription and role=unknown, '
        'and return verdict=unknown. '
        'Use only visible evidence associated with the selected target.' + plate)


def normalize_text_boxes(answer, coordinate_scale):
    """Convert an explicitly requested coordinate system; never infer from values."""
    import copy
    result = copy.deepcopy(answer)
    fields = [(result.get('text_observation'), 'bbox'), (result, 'plate_bbox'),
              (result, 'target_bbox'), (result, 'parent_bbox')]
    for owner, key in fields:
        if not isinstance(owner, dict) or owner.get(key) is None:
            continue
        box = owner[key]
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or
                not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) and 0 <= v <= coordinate_scale for v in box)):
            owner[key] = None
        else:
            owner[key] = [v / coordinate_scale for v in box]
    return result


def ground_text_region(answer, candidate_mask):
    """Check location/support only; this does not certify OCR correctness."""
    result = dict(supported=False, reason='text_region_missing')
    observation = answer.get('text_observation')
    if not isinstance(observation, dict) or candidate_mask is None:
        return result
    box = observation.get('bbox')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return result
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
        return dict(result, reason='text_region_invalid')
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return dict(result, reason='text_region_outside_candidate')
    mask = np.asarray(candidate_mask, dtype=bool)
    height, width = mask.shape
    left, top = math.floor(x0*width), math.floor(y0*height)
    right, bottom = math.ceil(x1*width), math.ceil(y1*height)
    support = mask[top:bottom, left:right]
    fraction = float(support.mean()) if support.size else 0.
    # Require measured candidate surface/instance support, never box overlap alone.
    valid = right-left >= 4 and bottom-top >= 4 and int(support.sum()) >= 24 and fraction >= .6
    return dict(supported=valid, reason='supported' if valid else 'insufficient_text_pixel_support',
                bbox_xyxy=[left, top, right, bottom], support_fraction=fraction,
                supported_pixels=int(support.sum()), crop_size=[width, height])


def reconcile_text_verdict(answer):
    """Keep identity contradictions separate from unreadable markings."""
    identity=answer.get('target_identity') or {}
    if not isinstance(identity,dict):
        return answer
    result=dict(answer)
    if (identity.get('status')=='contradicted' and str(identity.get('evidence','')).strip()
            and answer.get('candidate_match') is True and answer.get('view_adequacy')=='adequate'
            and str(answer.get('contradicted_requirement','')).strip()):
        result['verdict']='not_satisfied'
    elif identity.get('status')=='supported' and answer.get('verdict')=='not_satisfied':
        result['verdict']='unknown'
    return result
