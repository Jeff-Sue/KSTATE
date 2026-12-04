from Model import Config, LLM, Progress
from KState.kstate import run_turn
from KWorld.retrieval import BM25
from KWorld.user_simulator import simulate_user
from KWorld.diagnostics import TraceLLM, TraceRetriever, error_details, redact
'Run complete KState dialogues with the scenario-grounded user simulator.'
import argparse
from copy import deepcopy
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from datetime import datetime
from dataclasses import replace, asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo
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
    record['initialization_protocol'] = 'recorded_prefix' if replay else 'frozen_query_initialization_v1'
    start_turn = 1
    if replay:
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
            state = turn_runner(list(history), previous, retriever, corpus, agent_llm, top_k, on_graph=lambda graph: turn.update(ksc=graph), question_only_start=True, **{'initial_cases': deepcopy(initial)} if initial is not None else {}, **{'final_turn': number == max_turns} if agent_type == 'productagent' else {})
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
def save_results(output, records, wall_seconds=0, previous_attempts=()):
    data = {r['episode_id']: compact_prediction(r) for r in records}
    diagnostics = {r['episode_id']: {'trace': r.get('trace', []), 'error': r.get('error')} for r in records}
    atomic_json(output / 'diagnostics.json', diagnostics)
    data['summary'] = summarize(records)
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

def main():
    from KWorld.query_initialization import digest
    parser=argparse.ArgumentParser()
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
    parser.add_argument('--negative-weight',type=float,default=0.5)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--retry-errors',action='store_true')
    args=parser.parse_args()
    if min(args.limit,args.max_turns,args.workers)<1:parser.error('Counts must be positive')
    if args.retry_errors and not args.resume:parser.error('--retry-errors requires --resume')
    init=json.loads(args.initialization.read_text())
    if init['protocol']!='frozen_query_initialization_v1':raise ValueError('Unknown initialization protocol')
    for key,path in [('episodes_sha256',args.episodes),('corpus_sha256',args.corpus)]:
        if init[key]!=digest(path):raise ValueError('Initialization input hash mismatch: '+key)
    episodes=json.loads(args.episodes.read_text())[:args.limit]
    corpus=json.loads(args.corpus.read_text())
    entries={e['episode_id']:e for e in init['records']}
    if len(entries)!=len(init['records']):raise ValueError('Duplicate initialization IDs')
    for e in episodes:
        entry=entries[e['episode_id']]
        if entry['question']!=e['question']:raise ValueError('Initial question mismatch')
        if not entry['cases'] or any(c['id'] not in corpus for c in entry['cases']):raise ValueError('Invalid initial cases')
    config=replace(Config.from_file(args.config),model=args.model)
    manifest={k:v for k,v in vars(args).items() if k not in {'resume','retry_errors','output_dir','config','workers'}}
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in manifest.items()}
    manifest.update(protocol=init['protocol'],initialization_sha256=digest(args.initialization),
                    episodes_sha256=digest(args.episodes),corpus_sha256=digest(args.corpus),
                    config_sha256=hashlib.sha256(json.dumps({k:v for k,v in asdict(config).items() if k!='api_key'},sort_keys=True).encode()).hexdigest())
    root=Path(__file__).resolve().parents[1]
    manifest['sources_sha256']={str(p.relative_to(root)):digest(p) for folder in ['KState','Baseline','KWorld','Model'] for p in sorted((root/folder).glob('*.py'))}
    output=args.output_dir
    records={}
    if args.resume:
        if json.loads((output/'manifest.json').read_text())!=manifest:raise ValueError('Resume manifest mismatch')
        saved=json.loads((output/'predictions.json').read_text())
        traces=json.loads((output/'diagnostics.json').read_text())
        records={k:{**v,'trace':traces.get(k,{}).get('trace',[])} for k,v in saved.items() if k!='summary'}
    else:
        output.mkdir(parents=True,exist_ok=False)
        atomic_json(output/'manifest.json',manifest)
        save_results(output,[])
    retriever=BM25(corpus,negative_weight=args.negative_weight)
    def work(e):
        return run_episode(e,corpus,FrozenRetriever(retriever,entries[e['episode_id']]),
                RoleLLM(config,args.ksc_model or args.model),LLM(config),top_k=init['top_k'],
                max_turns=args.max_turns,user_model=args.user_model,agent_type=args.agent)
    pending=[e for e in episodes if e['episode_id'] not in records or
             (args.retry_errors and records[e['episode_id']]['status']=='error')]
    start=time.perf_counter()
    with Progress(len(episodes), label=args.agent, initial=len(episodes)-len(pending)) as progress, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(work,e):e for e in pending}
        for f in as_completed(futures):
            e=futures[f]; records[e['episode_id']]=f.result()
            ordered=[records[e['episode_id']] for e in episodes if e['episode_id'] in records]
            save_results(output,ordered,time.perf_counter()-start)
            progress.update()
    print(json.dumps(summarize(list(records.values())),indent=2))

if __name__=='__main__':main()
