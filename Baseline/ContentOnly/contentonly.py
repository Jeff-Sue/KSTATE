from KState.kstate import (pre_policy, case_id, initial_policy, prepare_post_decision,
                          normalize_post_output, PRE_POLICY as DAG_PRE, POST_POLICY as DAG_POST)
"""Only representational edits to the main policy instructions."""

PRE_POLICY = DAG_PRE.replace('query/DAG/cases', 'query and original cases').replace(
    'query/mapping', 'query/case matching').replace(
    'DAG branch\nlabels and original node/case text captured when asked',
    'original case text captured when asked').replace(
    'at the same node or moves down within the existing DAG',
    'at the same case scope or narrows within the existing cases').replace(
    'retreat to its shared parent and allow\npost-policy to confirm untried sibling directions',
    'retain the established common goal and allow\npost-policy to confirm untried alternative directions in the case texts')

CASE_MATCH = """Match the query and observed user facts directly against the ORIGINAL cases.
Return JSON {"available_cases":["retrieved case IDs"]}.
Identify cases whose subjects and intended tasks remain plausible. Use distinctions
BETWEEN cases, not completeness of qualifications inside a case. Interpret text
replies (categories, dates, quantities, negations and corrections) against their
questions. Use the supported portion of a partial answer. Missing-information
explanations are not negative facts and do not eliminate candidates. Preserve alternative conditions: denying one
alternative does not disprove a whole case. Return one ID when uniquely located,
several when unresolved, or [] when all candidates mismatch confirmed context.
Do not build a graph, clusters, summaries or new rules. No hidden labels.
"""

POST_POLICY = DAG_POST.replace('complete DAG', 'original case texts').replace(
    'Use the DAG.', 'Use differences in the original texts.').replace(
    'using its shared\nparent and siblings', 'using the common goal and alternative\ndirections in the original case texts').replace(
    'confirm an untried sibling', 'confirm an untried alternative direction').replace(
    'another sibling', 'another direction').replace(
    'existing DAG ID', 'retrieved case ID').replace(
    'history, DAG and', 'history and').replace(
    'No DAG or', 'No').replace(
    '"target ID or null"', '"retrieved case ID or null"')
POST_POLICY = POST_POLICY.replace('history, DAG', 'history, original cases').replace('meaningful DAG target', 'meaningful source-case target')
POST_POLICY = POST_POLICY.replace('The DAG supports navigation', 'Case matching supports navigation')
POST_POLICY += """\nNo DAG or generated knowledge summary is supplied. For a question use node_id
as a source-case reference (case:ID or ID), or null for a common-goal question.
Read all supplied original cases as the knowledge representation. The programmed
label, singleton answer check and budget selection rule are identical to the DAG system.
"""

"""Raw-case ablation: no DAG, clusters, facet statistics or generated summaries."""


def run_turn(history, previous, retriever, corpus, llm, top_k=5,
             on_graph=None, question_only_start=False, initial_cases=None, final_turn=False):
    # Same feedback memory, Unknown weighting, mode interpretation as KState.
    shared_start = previous is None and initial_cases is not None
    pre = initial_policy(history) if shared_start else pre_policy(history, previous, llm, prompt=PRE_POLICY)
    if shared_start:
        pre['query'] = getattr(retriever, 'initial_query', None) or pre['query']
        cases = initial_cases
    elif pre['mode'] == 'rewrite':
        hits = retriever.retrieve(pre['query'], k=top_k, negative_slots=pre['negative_slots'])
        cases = [{'id': i, 'text': corpus[i], 'score': score} for i, score in hits]
    else:
        cases = previous['cases']
    if pre['mode'] == 'reuse':
        available = previous['available_cases']
    else:
        matched = llm(CASE_MATCH, {'query': pre['query'], 'history': history, 'cases': cases},
                      model=llm.config.ksc_model or llm.config.model)
        available = list(dict.fromkeys(case_id(i) for i in matched['available_cases']))
        if not set(available).issubset({c['id'] for c in cases}):
            raise ValueError('Case matching must reference retrieved case IDs.')
    inputs = {'history': history, 'query': pre['query'],
              'cases': cases, 'available_cases': available,
              'negative_slots': pre['negative_slots'], 'user_state': pre['user_state']}
    prepare_post_decision(inputs, cases, final_turn=final_turn)
    repair = None
    for attempt in range(3):
        try:
            raw = llm(POST_POLICY, {**inputs, **({'repair': repair} if repair else {})})
            post = normalize_post_output(raw, inputs)
            break
        except (ValueError, KeyError, TypeError) as error:
            if attempt == 2:
                raise
            repair = {'format_error': str(error)}
    knowledge = {'representation': 'original_case_texts', 'available_cases': available,
                 'case_contents': [{'id': c['id'], 'text': c['text']} for c in cases]}
    if on_graph:
        on_graph(knowledge)
    return {'query': pre['query'], 'cases': cases, 'available_cases': available,
            'graph': knowledge, 'negative_slots': pre['negative_slots'],
            'user_state': pre['user_state'], 'pre_policy': pre,
            'post_policy': post}
