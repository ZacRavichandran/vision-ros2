"""Task-derived visual obligation contract; never image identity inference.

No network, ROS, model, motion, or production imports. This module models the
shared wire contract in the plan/query/verifier/report pipeline. Keep both
package adapters byte-identical and test parity; no cross-package import.
"""
import hashlib
import json
import math

MARKER = 'VISUAL_OBLIGATIONS_V1='
VISIBLE_PART_POLICY = 'verified_visible_part_identity_v1'
VISIBLE_PART_INSTRUCTION = '''VISIBLE_PART_INSPECTION_V1: Inspection completion means
visually verifying that a meaningful visible part belongs to the EXACT requested
object or place. A generic part-like shape, related clue, broader category or
unseen target is insufficient. Whole-object visibility is NOT required.
Return verdict=satisfied only with supported exact target identity and one
identifiable associated candidate. In target_identity.evidence describe the
actual visible part and why it establishes the requested identity. Otherwise
return verdict=unknown (or an explicit wrong-identity contradiction).
A part that merely resembles the requested category is a DIFFERENT identity: e.g. a
window, vent, wall panel or hatch is not a door or building entrance. Support the
identity only when its category-defining features are visible; for a door or
entrance: a person-sized door leaf or doorway opening whose frame reaches ground or
step level (hinges, handle, threshold or a walk-through opening). A small or
high-set framed pane is a window. If these defining features are not visible,
return unknown.
Localize target_bbox tightly around the visible identity-bearing part, never an
imagined complete object. Keep feature_visibility honest: partial is permitted
when that requested object extends outside the view. Evaluate every listed
attribute separately and keep unseen condition/damage/obstructions unknown.
Unknown overall condition does not require another inspection after identity is
verified. Report only visible attributes; do not claim hidden condition,
operational capability, accessibility or full-route safety. Explicit requested
text must still be read and grounded; never invent missing characters.'''


def visible_part_policy(query):
    try:
        return query_contract(query).get('completion_policy') == VISIBLE_PART_POLICY
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def verified_visible_part(answer):
    identity = answer.get('target_identity') or {}
    return (answer.get('verdict') == 'satisfied'
        and answer.get('candidate_match') is True
        and answer.get('candidate_association') == 'one_identifiable_object'
        and answer.get('view_adequacy') == 'adequate'
        and isinstance(identity, dict) and identity.get('status') == 'supported'
        and isinstance(identity.get('evidence'), str) and bool(identity['evidence'].strip())
        and answer.get('feature_visibility') in ('partial', 'fully_visible'))
PLAN_INSTRUCTION = '''For each inferred subtask return identity_obligation with ONLY
{kind:identity, property:category, source_quote:the exact original mission phrase}.
Select the user's complete requested category/purpose phrase, preserving any
alternatives. Do not add subject or expected to this raw identity object.
Code copies the selected quote verbatim into the internal identity fields; it
never chooses a category. Never substitute an inferred search example.
Possible concrete classes belong only in target_classes, which are search hints,
not additional or narrower acceptance conditions. A phrase may include an
explicit modifier; still list each requested attribute separately below.
Also return target_geometry: object, surface, or either. This selects possible
measured representations, not operational condition or permission to traverse.
Use surface for a ground area alone, object for a discrete object alone, and either
when the requested place can be represented by ground or a structure. A damaged
or blocked access place can still be an inspection target: do not assume it is
traversable or exclude a raised deck, ramp structure, or access gate solely because
it is occupied. Keep the requested identity and all visual obligations unchanged.
Infer concrete visible forms for target_classes as alternative search hints,
rather than using an abstract function as the only label. For example, an access
place could appear as a road, dock, jetty, boat ramp, bridge, or gate; select only
forms relevant to the user's intent, without assuming any exist. These examples
are not additional acceptance requirements. This is search geometry, not identity.
Return map_relations: [] or explicit objects {kind:relation, property:proximity,
source_quote:exact mission words, expected:requested relationship,
reference_subtask_index:zero-based earlier subtask index}. Use these only for
cross-subtask geospatial proximity to a previously identified target. These are
checked from grounded mapped reports by SPINE, never from the current image alone.
Do not duplicate these relations in visual_obligations or verification_requirements.
Select the identity category quote separately from the proximity modifier (an
exact substring of the original mission); retain the full relation in the objective.
Also return visual_obligations: separate requested attribute/relation/text
objects with kind, subject, property, expected and exact source_quote; use []
only when no additional visual properties are requested.
Identity counts toward the eight-obligation total.
Use at most eight obligations across the whole mission. Keep each field concise
(160 characters maximum), so the existing 2048-token plan budget is retained.
Never omit or truncate a requested condition to fit a bound.
Each is ONE independently assessable visual property of the same requested
candidate: {kind:identity|attribute|relation|text, subject, property, expected,
source_quote}. Separate category identity from each requested state, condition,
color, orientation, marking or relation; do not use the entire objective as a
single checklist item. Use the original mission's exact words for source_quote.
For non-identity rows, subject/property/expected may explain meaning but must not invent acceptance
conditions. All listed obligations are conjunctive; alternatives within one
user requirement stay alternatives within that obligation, not separate required
objects. Navigation, map location, report formatting and search preferences are
not visual obligations. Preserve unseen requested properties as unresolved
obligations; do not discard them because they are difficult to verify. Do not
claim availability from appearance. Preserve the entire original objective and
explicit requirement quotes separately for semantic completion review.'''


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'))


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError('Missing or overlong obligation text')
    return value.strip()


def _row_schema(kinds):
    properties = {k: {'type': 'string', 'maxLength': 160} for k in ('subject', 'property', 'expected', 'source_quote')}
    properties['kind'] = {'type': 'string', 'enum': kinds}
    return {'type': 'object', 'additionalProperties': False,
            'properties': properties, 'required': list(properties)}


def identity_schema():
    properties = dict(kind={'type': 'string', 'enum': ['identity']},
                      property={'type': 'string', 'enum': ['category']},
                      source_quote={'type': 'string', 'maxLength': 160})
    return dict(type='object', additionalProperties=False,
                required=list(properties), properties=properties)


def _validate_identity_quote(identity):
    quote = identity.get('source_quote')
    if (not isinstance(quote, str) or not quote.strip() or len(quote) > 160
            or identity.get('expected') != quote or identity.get('subject') != quote):
        raise ValueError('Identity subject and expected must equal the exact mission quote')


def normalize_plan(value):
    """Normalize only explicit model fields; preserve raw response and attributes."""
    if not isinstance(value, dict) or not isinstance(value.get('subtasks'), list):
        raise ValueError('Missing raw subtasks')
    steps = []
    for raw in value['subtasks']:
        if not isinstance(raw, dict):
            raise ValueError('Invalid raw subtask')
        identity = raw.get('identity_obligation')
        extras = raw.get('visual_obligations')
        if (not isinstance(identity, dict)
                or set(identity) != {'kind', 'property', 'source_quote'}
                or identity.get('kind') != 'identity'
                or identity.get('property') != 'category'):
            raise ValueError('Missing explicit identity_obligation')
        quote = identity.get('source_quote')
        if not isinstance(quote, str) or not quote.strip() or len(quote) > 160:
            raise ValueError('Missing or overlong identity source_quote')
        identity = dict(identity, subject=quote, expected=quote)
        _validate_identity_quote(identity)
        if not isinstance(extras, list) or any(not isinstance(r, dict) or r.get('kind') not in ('attribute', 'relation', 'text') for r in extras):
            raise ValueError('Invalid additional visual obligations')
        step = dict(raw)
        step.pop('identity_obligation')
        step['visual_obligations'] = [dict(identity)] + [dict(r) for r in extras]
        steps.append(step)
    return dict(value, subtasks=steps)


def plan_schema():
    """Add this required field to the existing strict mission_plan step schema."""
    return {'type': 'array', 'minItems': 0, 'maxItems': 7,
            'items': _row_schema(['attribute', 'relation', 'text'])}


def map_relation_schema():
    fields = dict(kind={'type':'string','enum':['relation']},
                  property={'type':'string','enum':['proximity']},
                  source_quote={'type':'string','maxLength':160},
                  expected={'type':'string','maxLength':160},
                  reference_subtask_index={'type':'integer','minimum':0,'maximum':1})
    return dict(type='array',maxItems=7,items=dict(type='object',additionalProperties=False,
                required=list(fields),properties=fields))


def validate_map_relations(step, mission, index):
    rows = step.get('map_relations', [])
    if not isinstance(rows, list) or len(rows)>7:
        raise ValueError('Invalid map relations')
    seen=set()
    for row in rows:
        if (not isinstance(row,dict) or set(row)!={'kind','property','source_quote','expected','reference_subtask_index'}
                or row['kind']!='relation' or row['property']!='proximity'
                or type(row['reference_subtask_index']) is not int
                or not 0<=row['reference_subtask_index']<index):
            raise ValueError('Map relation requires an earlier subtask reference')
        quote=_text(row['source_quote']); _text(row['expected'])
        if quote not in mission or _canonical(row) in seen:
            raise ValueError('Map relation must uniquely quote original mission')
        seen.add(_canonical(row))
        if any(v.get('kind')=='identity' and quote in v.get('source_quote','') for v in step.get('visual_obligations', [])):
            raise ValueError('Separate mapped relation from visual identity quote')
        if any(quote in q for q in step.get('verification_requirements', [])):
            raise ValueError('Mapped relation cannot be an image verification requirement')
        if any(v.get('kind')=='relation' and v.get('source_quote')==quote
               for v in step.get('visual_obligations', [])):
            raise ValueError('Map relation duplicated as image obligation')
    return rows


def compile_contract(mission, step, scope_id, completion_policy=None):
    """Validate model-authored obligations and assign code-owned scope/IDs.

    Structural validation is not proof of semantic completeness or atomicity.
    No keyword splitting, orientation recognition, or scene-specific defaults.
    """
    objective = step.get('objective')
    if not isinstance(objective, str) or not objective.strip() or len(objective)>2000:
        raise ValueError('Invalid objective')
    values = step.get('visual_obligations')
    if not isinstance(values, list) or not 1 <= len(values) <= 8:
        raise ValueError('New plans require explicit visual obligations; legacy plans must be replanned')
    rows = []
    seen = set()
    for value in values:
        if not isinstance(value, dict) or set(value) != {'kind', 'subject', 'property', 'expected', 'source_quote'}:
            raise ValueError('Malformed obligation')
        if value.get('kind') == 'identity':
            _validate_identity_quote(value)
        row = {k: _text(v) for k, v in value.items()}
        if row['kind'] not in ('identity', 'attribute', 'relation', 'text'):
            raise ValueError('Invalid obligation kind')
        if row['kind'] == 'identity' and row['property'] != 'category':
            raise ValueError('Identity obligation must describe category')
        if row['source_quote'] not in mission:
            raise ValueError('Obligation must quote original mission exactly')
        key = _canonical(row)
        if key in seen:
            raise ValueError('Duplicate obligation')
        seen.add(key)
        rows.append(row)
    if not any(row['kind'] == 'identity' for row in rows):
        raise ValueError('Missing identity obligation')
    payload = {'version': 1, 'mission_sha256': hashlib.sha256(mission.encode()).hexdigest(),
               'original_mission': mission, 'scope_id': _text(scope_id), 'objective': ('Identify ' + next(r['expected'] for r in rows if r['kind']=='identity') + '; assess the listed visual obligations.' if step.get('map_relations') else objective), 'obligations': rows}
    if completion_policy is not None:
        if completion_policy != VISIBLE_PART_POLICY:
            raise ValueError('Unknown inspection completion policy')
        payload['completion_policy'] = completion_policy
    digest = hashlib.sha256(_canonical(payload).encode()).hexdigest()
    return dict(payload, contract_id=digest,
                obligations=[dict(row, id=f'{digest[:16]}:{i}') for i, row in enumerate(rows)])


def attach_query(query, contract):
    """Transport contract separately, never as a model-generated answer."""
    if any(line.startswith(MARKER) for line in query.splitlines()):
        raise ValueError('Duplicate obligation contract')
    return query + '\n' + MARKER + _canonical(contract)


def query_contract(query):
    rows = [line[len(MARKER):] for line in query.splitlines() if line.startswith(MARKER)]
    if len(rows) != 1:
        raise ValueError('Exactly one obligation contract required')
    value = json.loads(rows[0])
    if not isinstance(value, dict) or value.get('version') != 1:
        raise ValueError('Invalid contract version')
    # Recompute immutable IDs/hash; the verifier receives authoritative query,
    # not obligation definitions supplied by the response.
    payload = {k: value[k] for k in ('version', 'mission_sha256', 'original_mission', 'scope_id', 'objective')}
    if 'completion_policy' in value:
        if value['completion_policy'] != VISIBLE_PART_POLICY:
            raise ValueError('Unknown inspection completion policy')
        payload['completion_policy'] = value['completion_policy']
    payload['obligations'] = [{k: v for k, v in row.items() if k != 'id'} for row in value['obligations']]
    digest = hashlib.sha256(_canonical(payload).encode()).hexdigest()
    if value['contract_id'] != digest or [r['id'] for r in value['obligations']] != [
            f'{digest[:16]}:{i}' for i in range(len(value['obligations']))]:
        raise ValueError('Contract integrity mismatch')
    return value


def append_visual_prompt(existing_visual_prompt, original_query):
    contract = query_contract(original_query)
    if contract.get('completion_policy') == VISIBLE_PART_POLICY:
        return existing_visual_prompt + '\n' + MARKER + _canonical(contract) + '\n' + VISIBLE_PART_INSTRUCTION + '''
Return obligation_contract_id and obligation_results, one result for every exact
ID, with status supported|contradicted|unknown and honest property-specific
evidence. Exact category identity must be supported. Unseen nonidentity
properties stay unknown and are reported, not silently counted as supported.'''
    return existing_visual_prompt + '\n' + MARKER + _canonical(contract) + '''
Evaluate EACH listed obligation separately on the SAME selected physical entity.
Return obligation_contract_id and obligation_results, one result per exact ID:
{id,status:supported|contradicted|unknown,evidence:visible evidence for this
particular property}. Category identity does not establish a required state,
condition, relation or marking. Unknown or absent evidence cannot be supported.
Keep explicit contradictory property evidence separate from category identity.
Do not copy desired values as observations. Overall satisfied requires EVERY
obligation supported, as well as all existing association, visibility and
localization requirements. Missing or ambiguous observations mean unknown.
Do not use another object or earlier image to fill missing evidence.'''


def response_schema(contract):
    """Merge these required properties into the existing schema, not replace it."""
    fields = {
        'obligation_contract_id': {'type': 'string', 'enum': [contract['contract_id']]},
        'obligation_results': {'type': 'array', 'minItems': len(contract['obligations']),
            'maxItems': len(contract['obligations']), 'items': {'type': 'object',
                'additionalProperties': False, 'required': ['id', 'status', 'evidence'],
                'properties': {'id': {'type': 'string', 'enum': [r['id'] for r in contract['obligations']]},
                    'status': {'type': 'string', 'enum': ['supported', 'contradicted', 'unknown']},
                    'evidence': {'type': 'string'}}}}}
    if contract.get('completion_policy') == VISIBLE_PART_POLICY:
        fields.update(feature_visibility={'type':'string','enum':['fully_visible','partial','not_visible','unknown']},
            observed_entity={'type':'string'})
    return fields


def enforce(query, answer):
    """Additional final gate AFTER all existing identity/depth/text gates.

    Never promotes unknown or negative to positive, and never creates identity.
    Malformed strict contracts cannot certify a new mission. Unmarked legacy
    non-supervisor queries are unchanged. Do not
    rerun inference here or aggregate evidence across different captures.
    """
    result = dict(answer)
    if not any(line.startswith(MARKER) for line in query.splitlines()):
        return result  # Explicit legacy non-supervisor compatibility.
    reason = None
    try:
        c = query_contract(query)
        values = answer.get('obligation_results')
        if answer.get('obligation_contract_id') != c['contract_id'] or not isinstance(values, list):
            raise ValueError('Missing or mismatched obligation response')
        expected = {r['id'] for r in c['obligations']}
        got = {}
        for row in values:
            if not isinstance(row, dict) or set(row) != {'id', 'status', 'evidence'}:
                raise ValueError('Malformed obligation result')
            if row['id'] not in expected or row['id'] in got:
                raise ValueError('Unknown or duplicate obligation ID')
            if row['status'] not in ('supported', 'contradicted', 'unknown'):
                raise ValueError('Invalid obligation status')
            if not isinstance(row['evidence'], str) or len(row['evidence']) > 2000:
                raise ValueError('Invalid obligation evidence')
            if row['status'] != 'unknown' and not row['evidence'].strip():
                raise ValueError('Definite obligation needs visible evidence')
            got[row['id']] = dict(row)
        if set(got) != expected:
            raise ValueError('Missing obligation ID')
        complete = all(v['status'] == 'supported' for v in got.values())
        part_policy = c.get('completion_policy') == VISIBLE_PART_POLICY
        identity_supported = all(got[row['id']]['status'] == 'supported'
            for row in c['obligations'] if row['kind'] == 'identity')
        inspection_complete = (identity_supported and verified_visible_part(result)) if part_policy else complete
        if result.get('verdict') == 'satisfied' and not inspection_complete:
            reason = 'Not all visual obligations supported'
        # A negative remains negative only if explicit requirement evidence is
        # contradicted; existing visibility/association gates still take precedence.
        if result.get('verdict') == 'not_satisfied' and not any(v['status'] == 'contradicted' for v in got.values()):
            reason = 'Negative verdict lacks contradicted obligation'
        result['visual_obligation_review'] = {'contract_id': c['contract_id'],
            'all_supported': complete, 'results': [got[row['id']] for row in c['obligations']]}
        if part_policy:
            result['visual_obligation_review'].update(completion_policy=VISIBLE_PART_POLICY,
                inspection_complete=bool(inspection_complete), identity_supported=identity_supported,
                condition_scope='visible_only',
                unseen_condition='Unknown beyond the observed part; overall condition and operational safety are not verified.')
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, json.JSONDecodeError):
        reason = 'Missing, malformed or inconsistent visual obligation contract/results'
    if reason:
        result.update(verdict='unknown', obligation_verification_error=reason)
    return result


def event_supported(event, expected_contract):
    """Independent completion boundary: original request contract owns identity."""
    if expected_contract is None:
        return True
    try:
        query = event['query']
        contract = query_contract(query)
        if contract != expected_contract:
            return False
        answer = json.loads(event['answer'].strip().removeprefix('```json').removesuffix('```').strip())
        if contract.get('completion_policy') == VISIBLE_PART_POLICY:
            g=answer.get('grounding') or {};loc=g.get('candidate_localization') or {}
            point=loc.get('feature_location') or {}
            if (g.get('candidate_id') != event.get('object_id') or g.get('identity_unverified')
                    or loc.get('supported') is not True
                    or loc.get('basis') not in ('visible_part_registered_depth','parent_feature_registered_depth')
                    or point.get('frame_id') != event.get('frame_id')
                    or point.get('basis') not in ('registered_depth_visible_part_component','registered_depth_requested_feature_component')
                    or any(type(point.get(k)) not in (int,float) or not math.isfinite(point[k]) for k in ('x_m','y_m','z_m'))
                    or any(type(point.get(k)) is not int or point[k]<=0 for k in ('image_stamp_ns','depth_stamp_ns','supported_pixels'))
                    or point['supported_pixels']<24 or abs(point['image_stamp_ns']-point['depth_stamp_ns'])>50_000_000):
                return False
        return enforce(query, answer).get('verdict') == 'satisfied'
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
