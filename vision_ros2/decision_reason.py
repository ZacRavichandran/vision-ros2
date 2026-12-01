"""Plain-language reason for a verification outcome (Amendment 54, user 2026-12-01).

Diagnostic only: it reads the model's own pre-override answer and the final
answer, and never changes a verdict. It separates "the VLM did not see the
target" from "the VLM saw it but the measured map outline did not match", which
were indistinguishable in the final answer (both: candidate_match false, view
inadequate).
"""


def _identity(answer):
    identity = (answer or {}).get('target_identity')
    return identity.get('status') if isinstance(identity, dict) else None


def decision_summary(answer, model_answer=None, grounding=None):
    """Return {'outcome', 'reason', 'detail'} for one verification answer."""
    answer = answer if isinstance(answer, dict) else {}
    model = model_answer if isinstance(model_answer, dict) else answer
    grounding = grounding if isinstance(grounding, dict) else {}
    localization = grounding.get('candidate_localization') or {}
    entity = str(model.get('observed_entity') or 'unnamed entity').strip()[:80]
    if answer.get('verdict') == 'satisfied':
        if localization.get('fill_exception') == 'model_box_component':
            return dict(outcome='accepted', reason='accepted_outline_corrected',
                        detail=f'VLM verified "{entity}"; the map outline did not match its box, so the '
                               'location is the measured surface inside the VLM box that holds the outline.')
        return dict(outcome='accepted', reason='accepted', detail=f'VLM verified "{entity}".')
    if grounding.get('identity_unverified'):
        return dict(outcome='rejected', reason='rejected_instance_unverified',
                    detail='The segmented instance could not be matched to the candidate.')
    if _identity(model) == 'contradicted':
        return dict(outcome='rejected', reason='rejected_wrong_object',
                    detail=f'VLM saw "{entity}", which is not the requested target.')
    if model.get('candidate_association') == 'ambiguous':
        return dict(outcome='rejected', reason='rejected_ambiguous',
                    detail='VLM could not tie the highlighted region to one object.')
    if _identity(model) in (None, 'unknown'):
        return dict(outcome='rejected', reason='rejected_identity_unknown',
                    detail=f'VLM could not establish what "{entity}" is from this view.')
    if model.get('view_adequacy') != 'adequate':
        return dict(outcome='rejected', reason='rejected_view_inadequate',
                    detail='VLM judged the view too poor to verify the candidate.')
    if answer.get('verification_response_inconsistent'):
        return dict(outcome='rejected', reason='rejected_inconsistent_answer',
                    detail='VLM answer fields contradicted each other.')
    if localization and localization.get('supported') is False:
        return dict(outcome='rejected', reason='rejected_outline_mismatch',
                    detail=f'VLM saw the target ("{entity}") but the measured map outline did not match it '
                           f'({localization.get("reason", "unknown")}).')
    if answer.get('contradicted_requirement'):
        return dict(outcome='rejected', reason='rejected_requirement_unmet',
                    detail=f'Requirement not met: {str(answer["contradicted_requirement"])[:120]}.')
    return dict(outcome='rejected', reason='rejected_other',
                detail='Verification did not complete; see grounding and obligation fields.')
