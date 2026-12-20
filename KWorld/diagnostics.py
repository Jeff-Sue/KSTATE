from Baseline.ProductAgent.productagent import CATEGORY_ANALYSIS, QUERY_GENERATION, QUESTION_GENERATION, FINAL_ANSWER
from Baseline.ContentOnly.contentonly import PRE_POLICY as CONTENT_PRE, CASE_MATCH, POST_POLICY as CONTENT_POST
from Baseline.GPS.gps import BUILD as GPS_BUILD, KNOWN as GPS_KNOWN, MATCH as GPS_MATCH
from KState.kstate import PRE_POLICY, KSC, POST_POLICY, KSC_BUILD, KSC_MAP
from KWorld.retrieval import filter_negative_terms
"""Per-episode traces; no shared mutable logs or request credentials."""
from copy import deepcopy
import json
import time
import traceback


def error_details(error, stage):
    return {'stage': stage, 'type': type(error).__name__, 'message': str(error),
            'traceback': ''.join(traceback.format_exception(type(error), error, error.__traceback__))}


def redact(value, secrets):
    if isinstance(value, dict):
        return {k: '[REDACTED]' if k.lower() in {'api_key', 'authorization', 'access_token'}
                else redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, secrets) for v in value]
    if isinstance(value, tuple):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, '[REDACTED]')
    return value


class TraceLLM:
    def __init__(self, client, trace, stage=None):
        self.client, self.trace, self.stage = client, trace, stage
        self.config = client.config

    def record_validation(self, attempt, error):
        self.trace[-1]["validation"] = {
            "attempt": attempt, "status": "ok" if error is None else "error",
            "error": None if error is None else {"type": type(error).__name__, "message": str(error)}}

    def __call__(self, prompt, inputs, **kwargs):
        stage = self.stage or {PRE_POLICY: 'pre_policy', KSC: 'ksc', KSC_BUILD: 'ksc', KSC_MAP: 'ksc',
                               POST_POLICY: 'post_policy', CONTENT_PRE: 'contentonly_pre',
                               CASE_MATCH: 'contentonly_match', CONTENT_POST: 'contentonly_post', CATEGORY_ANALYSIS: 'productagent_category',
                               QUERY_GENERATION: 'productagent_query', QUESTION_GENERATION: 'productagent_question', FINAL_ANSWER: 'productagent_final_answer'}.get(prompt, 'agent')
        if self.stage is None:
            stage = {GPS_BUILD:'gps_build', GPS_KNOWN:'gps_known', GPS_MATCH:'gps_edge_match'}.get(prompt, stage)
            if stage == 'agent' and isinstance(inputs, dict) and 'conclusion' in inputs and 'traversal' in inputs:
                stage = 'gps_answer'
        # Route only the explicitly registered three-model evaluation.
        if stage in ('pre_policy', 'post_policy') and getattr(self.config, 'model', None) == 'pre_policy-sft-merged':
            alias = stage + '-sft-merged'
            if alias not in self.config.local_models:
                raise ValueError(f'Missing local policy: {alias}')
            kwargs.setdefault('model', alias)
        entry = {'stage': stage, 'status': 'running', 'prompt': prompt,
                 'input': deepcopy(inputs),
                 'model': kwargs.get('model') or getattr(self.config, 'model', None)}
        if not isinstance(entry['model'], str):
            entry['model'] = None
        self.trace.append(entry)
        start = time.perf_counter()
        try:
            result = self.client(prompt, inputs, **kwargs)
            entry.update(status='ok', output=deepcopy(result))
            return result
        except Exception as error:
            entry.update(status='error', error=error_details(error, stage))
            if isinstance(error, json.JSONDecodeError):
                entry['raw_output'] = error.doc
            raise
        finally:
            raw = getattr(self.client, 'last_response', None)
            if isinstance(raw, str):
                entry['raw_output'] = raw
            metadata = getattr(self.client, 'last_call', None)
            if isinstance(metadata, dict):
                entry['metadata'] = deepcopy(metadata)
            entry['elapsed_seconds'] = round(time.perf_counter() - start, 3)


class TraceRetriever:
    def __init__(self, retriever, trace):
        self.retriever, self.trace = retriever, trace
        self.initial_query = getattr(retriever, "initial_query", None)

    def retrieve(self, query, k, negative_slots=None):
        entry = {'stage': 'retriever', 'status': 'running', 'input': {'query': query, 'k': k, 'negative_slots': negative_slots or []}}
        entry['negative_filter'] = filter_negative_terms(query, negative_slots)
        self.trace.append(entry)
        start = time.perf_counter()
        try:
            hits = self.retriever.retrieve(query, k=k, **({'negative_slots': negative_slots} if negative_slots else {}))
            entry.update(status='ok', output=deepcopy(hits))
            return hits
        except Exception as error:
            entry.update(status='error', error=error_details(error, 'retriever'))
            raise
        finally:
            entry['elapsed_seconds'] = round(time.perf_counter() - start, 3)
