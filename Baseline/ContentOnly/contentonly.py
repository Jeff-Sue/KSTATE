from KState.kstate import pre_policy, case_id, initial_policy, PRE_POLICY as DAG_PRE, POST_POLICY as DAG_POST
"""Only representational edits to the main policy instructions."""

PRE_POLICY = DAG_PRE.replace('query/DAG/cases', 'query and original cases').replace(
    'query/mapping', 'query/case matching').replace(
    'DAG branch\nlabels and original node/case text captured when asked',
    'original case text captured when asked').replace(
    'retreat to its shared parent and allow\npost-policy to confirm untried sibling directions',
    'retain the established common goal and allow\npost-policy to confirm untried alternative directions in the case texts')

CASE_MATCH = """Match the query and observed user facts directly against the ORIGINAL cases.
Return JSON {"available_cases":["retrieved case IDs"]}.
Identify cases whose subjects and intended tasks remain plausible. Use distinctions
BETWEEN cases, not completeness of qualifications inside a case. Unknown is not
No and does not eliminate candidates. Preserve alternative conditions: denying one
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
POST_POLICY += """\nNo DAG or generated knowledge summary is supplied. For a question use node_id
as a source-case reference (case:ID or ID), or null for a common-goal question.
Read all supplied original cases as the knowledge representation. The programmed
label and singleton recommendation rule are identical to the DAG system.
"""

"""Raw-case ablation: no DAG, clusters, facet statistics or generated summaries."""


def run_turn(history, previous, retriever, corpus, llm, top_k=5,
             on_graph=None, question_only_start=False, initial_cases=None):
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
    label = 'recommend' if len(available) == 1 else 'clarify' if available else 'confirm'
    inputs = {'history': history, 'query': pre['query'], 'label': label,
              'cases': cases, 'available_cases': available,
              'negative_slots': pre['negative_slots'], 'user_state': pre['user_state']}
    repair = None
    for attempt in range(3):
        try:
            raw = llm(POST_POLICY, {**inputs, **({'repair': repair} if repair else {})})
            info, response = raw['information'], raw['response'].strip()
            if label == 'recommend':
                if response.casefold() not in {'yes','no'}:
                    raise ValueError('Recommendation must answer Yes or No.')
                response = response.capitalize()
                info = {'case_id': available[0], 'case_ids': available}
            else:
                if not isinstance(info, dict) or not response or response in {'Yes','No','Unknown'}:
                    raise ValueError('Question needs information and a nonempty question response.')
                target = info.get('node_id')
                if target is not None and case_id(target) not in {c['id'] for c in cases}:
                    raise ValueError('Question target must be a retrieved case ID or null.')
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
            'post_policy': {'label': label, 'information': info, 'response': response}}
