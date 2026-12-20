"""Run current agents with frozen first retrieval and sample-level automatic resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from Model import Config, LLM, Progress
from KState.kstate import run_turn
from KWorld.retrieval import BM25, DEFAULT_NEGATIVE_WEIGHT
from KWorld.user_simulator import simulate_user, USER_REPLY_PROTOCOL
from KWorld.diagnostics import TraceLLM, TraceRetriever, error_details, redact


def run_episode(episode, corpus, retriever, agent_llm, user_llm, *, top_k=5, max_turns=10, user_model=None, agent_type='kstate', replay=None):
    """Scenario is private to the simulator; only actual replies enter history."""
    turn_runner = run_turn
    if agent_type == 'productagent':
        from Baseline.ProductAgent.productagent import run_turn as turn_runner
    if agent_type == 'gps':
        from Baseline.GPS.gps import run_turn as turn_runner
    if agent_type == 'contentonly':
        from Baseline.ContentOnly.contentonly import run_turn as turn_runner
    if top_k < 1 or max_turns < 1:
        raise ValueError('top_k and max_turns must be positive.')
    history = [{'role': 'user', 'content': episode['question']}]
    previous = None
    record = {'episode_id': episode['episode_id'], 'question': episode['question'], 'golden_response': episode['response'], 'golden_id': episode['golden_id'], 'status': 'max_turns', 'turns': [], 'history': history, 'evaluation': {'correct': False, 'action_correct': False, 'result_correct': False, 'id_correct': False}}
    record['agent_type'] = agent_type
    record['user_reply_protocol'] = USER_REPLY_PROTOCOL
    record['initialization_protocol'] = 'recorded_prefix' if replay else 'frozen_query_initialization_v1'
    start_turn = 1
    if replay:
        if replay.get('provenance', {}).get('user_reply_protocol') != USER_REPLY_PROTOCOL:
            raise ValueError('Replay user reply protocol mismatch')
        history = deepcopy(replay['history'])
        previous = deepcopy(replay['previous'])
        record['history'] = history
        record['turns'] = deepcopy(replay['turns'])
        record['replay'] = deepcopy(replay['provenance'])
        start_turn = len(record['turns']) + 1
        if start_turn > max_turns:
            raise ValueError('max_turns must include at least one new turn after the replay prefix.')
    trace = []
    agent_llm = TraceLLM(agent_llm, trace)
    user_llm = TraceLLM(user_llm, trace, stage='user_simulator')
    retriever = TraceRetriever(retriever, trace)
    record['trace'] = trace
    stage = 'agent'
    try:
        for number in range(start_turn, max_turns + 1):
            stage = 'agent'
            turn = {'turn': number, 'status': 'running'}
            record['turns'].append(turn)
            turn_start = len(trace)
            initial = None
            if number == 1:
                hits = [(item['id'], item['score']) for item in retriever.retriever.initial_cases]
                initial = [{'id': i, 'text': corpus[i], 'score': score} for (i, score) in hits]
                if agent_type == 'gps':
                    initial = initial[:1]
                record['initial_retrieval'] = {'query': retriever.retriever.initial_query, 'case_ids': [c['id'] for c in initial], 'requested_k': 1 if agent_type == 'gps' else top_k, 'negative_slots': []}
            state = turn_runner(list(history), previous, retriever, corpus, agent_llm, top_k, on_graph=lambda graph: turn.update(ksc=graph), question_only_start=True, **{'initial_cases': deepcopy(initial)} if initial is not None else {}, **{'final_turn': number == max_turns} if agent_type in {'kstate', 'contentonly', 'productagent'} else {})
            post = state['post_policy']
            case_ids = [case['id'] for case in state['cases']]
            if initial is not None and case_ids != [c['id'] for c in initial]:
                raise ValueError('Agent replaced the shared first-turn ranking before user feedback.')
            turn.update(status='ok', pre_policy=state['pre_policy'], retrieval={'case_ids': case_ids, 'golden_in_top_k': episode['golden_id'] in case_ids}, ksc=state['graph'], post_policy=post)
            if agent_type == 'productagent':
                rank = case_ids.index(episode['golden_id']) + 1 if episode['golden_id'] in case_ids else None
                turn['retrieval'].update(top1_correct=bool(case_ids and case_ids[0] == episode['golden_id']), gold_rank=rank, reciprocal_rank=1 / rank if rank else 0)
                turn['selection_protocol'] = 'ranked_list_each_round_final_top1_at_budget'
            if agent_type != 'kstate':
                turn['knowledge'] = turn.pop('ksc', None)
            if state.get('terminal_status'):
                record['status'] = state['terminal_status']
                turn['status'] = state['terminal_status']
                break
            observed_history = list(history)
            history.append({'role': 'assistant', 'content': post['response']})
            if post['label'] == 'recommend':
                answer_ok = post['response'] == episode['response']
                case_ok = episode['golden_id'] in post['information'].get('case_ids', [post['information'].get('case_id')])
                record.update(status='completed', evaluation={'correct': answer_ok and case_ok, 'action_correct': True, 'result_correct': case_ok and answer_ok, 'id_correct': case_ok})
                if post['information'].get('selection_reason'):
                    record['completion_reason'] = post['information']['selection_reason']
                break
            if number == max_turns:
                break
            stage = 'user_simulator'
            reply = simulate_user(episode['scenario'], observed_history, post['response'], llm=user_llm, model=user_model)
            turn['user_response'] = reply
            history.append({'role': 'user', 'content': reply})
            previous = state
    except Exception as error:
        current = trace[turn_start:]
        last = current[-1] if current else None
        failure_stage = last['stage'] + ('_validation' if last['status'] == 'ok' else '') if last else stage
        detail = error_details(error, failure_stage)
        turn.update(status='error', error=detail)
        for entry in current:
            if entry['stage'] in {'pre_policy', 'ksc', 'post_policy'} and 'output' in entry:
                key = 'ksc_raw' if entry['stage'] == 'ksc' else entry['stage']
                turn[key] = entry['output']
            elif entry['stage'] == 'retriever' and 'output' in entry:
                ids = [hit[0] for hit in entry['output']]
                turn.setdefault('retrieval', {'case_ids': ids, 'golden_in_top_k': episode['golden_id'] in ids})
        record.update(status='error', error=detail)
    secrets = [getattr(client.config, 'api_key', '') for client in (agent_llm, user_llm)]
    return redact(record, [secret for secret in secrets if isinstance(secret, str) and secret])
def summarize(records):
    total = len(records)
    success = sum((r['evaluation']['correct'] for r in records))
    summary = {'total_episodes': total, 'completed': sum((r['status'] == 'completed' for r in records)), 'max_turns_reached': sum((r['status'] == 'max_turns' for r in records)), 'errors': sum((r['status'] == 'error' for r in records)), 'information_exhausted': sum((r['status'] == 'information_exhausted' for r in records)), 'successful_episodes': success, 'success_rate': success / total if total else None, 'action_accuracy': sum((r['evaluation'].get('action_correct', r['status'] == 'completed') for r in records)) / total if total else None, 'result_accuracy': sum((r['evaluation']['result_correct'] for r in records)) / total if total else None, 'id_accuracy': sum((r['evaluation']['id_correct'] for r in records)) / total if total else None, 'mean_assistant_turns': sum((len(r['turns']) for r in records)) / total if total else None}
    baseline = [r for r in records if r.get('agent_type') == 'productagent']
    if baseline:
        rounds = {}
        for r in baseline:
            for turn in r['turns']:
                retrieval = turn.get('retrieval')
                if retrieval and 'top1_correct' in retrieval:
                    rounds.setdefault(turn['turn'], []).append(retrieval)
        summary['retrieval_by_turn'] = {str(k): {'samples': len(v), 'top1_accuracy': sum((x['top1_correct'] for x in v)) / len(v), 'hit_at_k': sum((x['golden_in_top_k'] for x in v)) / len(v), 'mrr_at_k': sum((x['reciprocal_rank'] for x in v)) / len(v)} for (k, v) in sorted(rounds.items())}
    return summary
def compact_prediction(record):
    return {k:v for k,v in record.items() if k!='trace'}

def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
def timing_summary(records, wall_seconds=0):
    (roles, models) = ({}, {})
    for record in records:
        for entry in record.get('trace', []):
            stage = entry.get('stage', 'unknown')
            role = 'post_policy' if stage.startswith('post_policy') else stage
            elapsed = entry.get('elapsed_seconds', 0)
            groups = [(roles, role)]
            if stage != 'retriever':
                groups.append((models, entry.get('model') or 'unknown'))
            for (group, key) in groups:
                row = group.setdefault(key, {'calls': 0, 'failed_calls': 0, 'total_seconds': 0})
                row['calls'] += 1
                row['failed_calls'] += entry.get('status') == 'error'
                row['total_seconds'] += elapsed
    for group in (roles, models):
        for row in group.values():
            row['mean_seconds'] = round(row['total_seconds'] / row['calls'], 3)
            row['total_seconds'] = round(row['total_seconds'], 3)
    return {'by_role': roles, 'by_model': models, 'model_call_seconds': round(sum((r['total_seconds'] for r in models.values())), 3), 'active_wall_seconds': round(wall_seconds, 3), 'scope': 'Client elapsed time includes internal API retries and waits. Calls from unfinished episodes lost at interruption are not included.'}
def save_results(output, records, wall_seconds=0, previous_attempts=(), *,
                 unversioned_source_revision=None):
    data = {r['episode_id']: compact_prediction(r) for r in records}
    diagnostics = {r['episode_id']: {'trace': r.get('trace', []), 'error': r.get('error')} for r in records}
    atomic_json(output / 'diagnostics.json', diagnostics)
    data['summary'] = summarize(records)
    if unversioned_source_revision is not None:
        counts = {}
        for record in records:
            revision = record.get('source_revision', unversioned_source_revision)
            counts[revision] = counts.get(revision, 0) + 1
        data['summary']['source_revision_counts'] = counts
    data['summary']['timing'] = timing_summary([*previous_attempts, *records], wall_seconds)
    atomic_json(output / 'predictions.json', data)
    atomic_json(output / 'timing.json', data['summary']['timing'])
class RoleLLM(LLM):
    def __init__(self, config, graph_model):
        super().__init__(config)
        from types import SimpleNamespace
        from dataclasses import asdict
        self.config=SimpleNamespace(**asdict(config), ksc_model=graph_model,
                                    ksc_staged=True, policy_evidence=True)

class FrozenRetriever:
    def __init__(self, base, entry):
        self.base=base
        self.initial_query=entry['query']
        self.initial_cases=entry['cases']
    def retrieve(self,*args,**kwargs):return self.base.retrieve(*args,**kwargs)

# Track inference code only. Training, evaluation and test files do not affect
# an episode. Hashes provide provenance, not an ever-growing version whitelist.
RUNTIME_SOURCES = (
    'Model/__init__.py',
    'KState/kstate.py',
    'Baseline/ContentOnly/contentonly.py',
    'Baseline/ProductAgent/productagent.py',
    'Baseline/GPS/gps.py',
    'KWorld/run.py',
    'KWorld/retrieval.py',
    'KWorld/user_simulator.py',
    'KWorld/diagnostics.py',
    'KWorld/query_initialization.py',
)


def runtime_sources(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in RUNTIME_SOURCES}


def source_changes(before, after):
    return sorted(name for name in before.keys() | after.keys()
                  if name in RUNTIME_SOURCES and before.get(name) != after.get(name))


def record_resume_provenance(old, current):
    """Keep old source identities without relabeling old predictions as current."""
    sources = current['sources_sha256']
    revision = entry_digest(sources)
    if old is None:
        current['source_revisions'] = {revision: sources}
        current['unversioned_source_revision'] = revision
        current['resume_history'] = []
        return revision
    old_revision = entry_digest(old['sources_sha256'])
    current['source_revisions'] = {
        **old.get('source_revisions', {}), old_revision: old['sources_sha256'], revision: sources}
    current['unversioned_source_revision'] = old.get('unversioned_source_revision', old_revision)
    current['resume_history'] = list(old.get('resume_history', []))
    changed = source_changes(old['sources_sha256'], sources)
    if old['limit'] != current['limit'] or old['sources_sha256'] != sources:
        current['resume_history'].append({
            'previous_limit': old['limit'], 'previous_source_revision': old_revision,
            'current_source_revision': revision, 'changed_sources': changed,
            'previous_initialization_sha256': old['initialization_sha256']})
    if changed:
        print('Source updated: ' + ', '.join(changed) +
              '. Keeping saved episodes; pending episodes use current code. '
              'Source revisions are recorded in manifest/predictions. '
              'Use a new output directory for a single-revision experiment.', file=sys.stderr)
    return revision


def entry_digest(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_resume(old, current, records, episodes, init):
    mutable = {'limit', 'sources_sha256', 'initialization_sha256',
               'initialization_identity', 'initialization_records_sha256', 'resume_history',
               'source_revisions', 'unversioned_source_revision'}
    mismatches = [key for key in old.keys() | current.keys()
                  if key not in mutable and old.get(key) != current.get(key)]
    if mismatches:
        raise ValueError('Resume manifest mismatch: ' + ', '.join(sorted(mismatches)))
    if current['limit'] < old['limit']:
        raise ValueError('Cannot reduce --limit in an existing output directory; use a new directory')
    if old.get('initialization_identity') is not None:
        if old['initialization_identity'] != current['initialization_identity']:
            raise ValueError('Resume manifest mismatch: initialization settings changed')
    allowed_hashes = {current['initialization_sha256'], *init.get('previous_sha256', [])}
    if old['initialization_sha256'] not in allowed_hashes:
        raise ValueError('Resume manifest mismatch: initialization changed without append-only history')
    for episode_id, sha in old.get('initialization_records_sha256', {}).items():
        if current['initialization_records_sha256'].get(episode_id) != sha:
            raise ValueError('Existing initial ranking changed: ' + episode_id)
    selected = {e['episode_id']: e for e in episodes}
    entries = {e['episode_id']: e for e in init['records']}
    for episode_id, record in records.items():
        if episode_id not in selected:
            raise ValueError('Saved episode is outside selected prefix: ' + episode_id)
        e = selected[episode_id]
        if (record.get('episode_id') != episode_id or record.get('question') != e['question'] or
            record.get('golden_id') != e['golden_id'] or record.get('golden_response') != e['response'] or
            record.get('user_reply_protocol') != current['user_reply_protocol'] or
            record.get('agent_type') != current['agent']):
            raise ValueError('Saved episode identity/protocol mismatch: ' + episode_id)
        initial = record.get('initial_retrieval')
        if initial:
            entry = entries[episode_id]
            consumed = 1 if current['agent'] == 'gps' else init['top_k']
            if (initial['query'] != entry['query'] or initial['requested_k'] != consumed or
                initial['case_ids'] != [c['id'] for c in entry['cases'][:consumed]]):
                raise ValueError('Saved initial ranking mismatch: ' + episode_id)
        if record.get('status') not in {'completed', 'error', 'max_turns', 'information_exhausted'}:
            raise ValueError('Invalid saved episode status: ' + episode_id)


def main():
    from KWorld.query_initialization import (digest, validate_entries, ensure_initialization,
                                            initialization_identity)
    parser=argparse.ArgumentParser()
    parser.add_argument('--eval-devices', help='One local evaluation process per GPU')
    parser.add_argument('--agent',choices=['kstate','contentonly','productagent','gps'],required=True)
    parser.add_argument('--episodes',type=Path,required=True)
    parser.add_argument('--corpus',type=Path,default=Path('Datasets/OR-ShARC/data/raw/id2snippet.json'))
    parser.add_argument('--initialization',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--model',required=True)
    parser.add_argument('--ksc-model')
    parser.add_argument('--user-model',required=True)
    parser.add_argument('--limit',type=int,default=100)
    parser.add_argument('--max-turns',type=int,default=7)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--negative-weight',type=float,default=DEFAULT_NEGATIVE_WEIGHT)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true', help='Optional: existing output directories resume automatically')
    parser.add_argument('--retry-errors',action='store_true')
    args=parser.parse_args()
    if min(args.limit,args.max_turns,args.workers)<1:parser.error('Counts must be positive')
    init=json.loads(args.initialization.read_text())
    if init['protocol']!='frozen_query_initialization_v1':raise ValueError('Unknown initialization protocol')
    for key,path in [('episodes_sha256',args.episodes),('corpus_sha256',args.corpus)]:
        if init[key]!=digest(path):raise ValueError('Initialization input hash mismatch: '+key)
    all_episodes=json.loads(args.episodes.read_text())
    if len({e['episode_id'] for e in all_episodes}) != len(all_episodes):
        raise ValueError('Duplicate episode IDs')
    episodes=all_episodes[:args.limit]
    if not episodes:raise ValueError('No episodes selected')
    corpus=json.loads(args.corpus.read_text())
    validate_entries(init, episodes, corpus, allow_missing=True)
    config=replace(Config.from_file(args.config),model=args.model)
    manifest={k:v for k,v in vars(args).items() if k not in {'resume','retry_errors','output_dir','config','workers','eval_devices'}}
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in manifest.items()}
    manifest['limit'] = len(episodes)
    manifest.update(protocol=init['protocol'],user_reply_protocol=USER_REPLY_PROTOCOL,initialization_sha256=digest(args.initialization),
                    episodes_sha256=digest(args.episodes),corpus_sha256=digest(args.corpus),
                    config_sha256=hashlib.sha256(json.dumps({k:v for k,v in asdict(config).items() if k!='api_key'},sort_keys=True).encode()).hexdigest())
    root=Path(__file__).resolve().parents[1]
    manifest['sources_sha256'] = runtime_sources(root)
    output=args.output_dir
    records={}
    previous_wall=0
    # Hold an advisory lock through loading, generation and saving to prevent two
    # concurrent invocations from overwriting the same output directory.
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('a') as output_lock:
        try:
            fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Output directory is already being used by another runner') from error
        old_manifest=None
        if (output/'manifest.json').exists():
            old_manifest=json.loads((output/'manifest.json').read_text())
            for name in ['predictions.json', 'diagnostics.json']:
                if not (output/name).exists():
                    raise ValueError('Incomplete checkpoint files: missing ' + name)
            saved=json.loads((output/'predictions.json').read_text())
            traces=json.loads((output/'diagnostics.json').read_text())
            records={k:{**v,'trace':traces.get(k,{}).get('trace',[])} for k,v in saved.items() if k!='summary'}
            previous_wall=saved.get('summary',{}).get('timing',{}).get('active_wall_seconds',0)
            manifest.update(initialization_identity=initialization_identity(init),
                            initialization_records_sha256={e['episode_id']:entry_digest(e) for e in init['records']})
            # Validate before generating any missing shared queries or model calls.
            validate_resume(old_manifest,manifest,records,episodes,init)
        elif any(p.name != '.run.lock' for p in output.iterdir()):
            raise ValueError('Output directory has files but no manifest; refusing to overwrite')
        init=ensure_initialization(args.initialization,episodes,corpus,Config.from_file(args.config),args.workers)
        entries=validate_entries(init,episodes,corpus)
        manifest.update(initialization_sha256=digest(args.initialization),
                        initialization_identity=initialization_identity(init),
                        initialization_records_sha256={e['episode_id']:entry_digest(entries[e['episode_id']]) for e in episodes})
        if old_manifest is not None:
            validate_resume(old_manifest,manifest,records,episodes,init)
        else:
            save_results(output,[])
        source_revision = record_resume_provenance(old_manifest, manifest)
        atomic_json(output/'manifest.json',manifest)
        execute_pending(args, episodes, corpus, entries, init, config, records, previous_wall,
                        source_revision=source_revision,
                        unversioned_source_revision=manifest['unversioned_source_revision'])


def _start_gpu(device_queue, args, corpus, entries, init, config, revision):
    global _gpu_work
    device = device_queue.get()
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    print(f'Evaluation PID {os.getpid()} on GPU {device}', flush=True)
    _gpu_work = _episode_worker(args, corpus, entries, init, config, revision)


def _gpu_episode(episode):
    return _gpu_work(episode)


def _episode_worker(args, corpus, entries, init, config, source_revision):
    retriever=BM25(corpus,negative_weight=args.negative_weight)
    def work(e):
        record = run_episode(e,corpus,FrozenRetriever(retriever,entries[e['episode_id']]),
                RoleLLM(config,args.ksc_model or args.model),LLM(config),top_k=init['top_k'],
                max_turns=args.max_turns,user_model=args.user_model,agent_type=args.agent)
        record['source_revision'] = source_revision
        return record
    return work


def execute_pending(args, episodes, corpus, entries, init, config, records, previous_wall, *,
                    source_revision, unversioned_source_revision):
    output=args.output_dir
    pending=[e for e in episodes if e['episode_id'] not in records or
             (args.retry_errors and records[e['episode_id']]['status']=='error')]
    start=time.perf_counter()
    params = (args, corpus, entries, init, config, source_revision)
    if getattr(args, 'eval_devices', None) and pending:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        devices = args.eval_devices.split(',')
        context = multiprocessing.get_context('spawn')
        queue = context.Queue()
        for device in devices:
            queue.put(device)
        executor = ProcessPoolExecutor(max_workers=min(len(devices), len(pending)),
                                       mp_context=context, initializer=_start_gpu,
                                       initargs=(queue, *params))
        work = _gpu_episode
    else:
        executor = ThreadPoolExecutor(max_workers=args.workers)
        work = _episode_worker(*params)
    with Progress(len(episodes), label=args.agent, initial=len(episodes)-len(pending)) as progress, executor as pool:
        futures={pool.submit(work,e):e for e in pending}
        for f in as_completed(futures):
            e=futures[f]; records[e['episode_id']]=f.result()
            ordered=[records[e['episode_id']] for e in episodes if e['episode_id'] in records]
            save_results(output, ordered, previous_wall+time.perf_counter()-start,
                         unversioned_source_revision=unversioned_source_revision)
            progress.update()
    print(json.dumps(summarize(list(records.values())),indent=2))

if __name__=='__main__':main()
