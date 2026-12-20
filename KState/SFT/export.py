"""Split teacher episodes and export automatically filtered ShareGPT examples."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from Model import messages
from KWorld.retrieval import tokenize
from KState.kstate import (KSC_BUILD, KSC_MAP, PRE_POLICY, POST_POLICY,
                          compile_graph, pre_policy, normalize_post_output)

PROMPTS = {'build': KSC_BUILD, 'map': KSC_MAP, 'pre_policy': PRE_POLICY, 'post_policy': POST_POLICY}
ROLES = ('ksc', 'pre_policy', 'post_policy')
ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate(phase, inputs, target):
    """Replay deterministic validators only; no API, model, hidden label or simulator."""
    if not isinstance(target, dict):
        raise ValueError('target must be a JSON object')
    keys = {'build': {'root', 'case_induction', 'groups', 'case_links'},
            'map': {'node_id', 'outside'},
            'pre_policy': {'mode', 'query', 'negative_slots', 'feedback_status'},
            'post_policy': {'label', 'information', 'response'}}[phase]
    if set(target) != keys:
        raise ValueError(f'expected output keys {sorted(keys)}')
    if phase == 'build':
        cases = inputs['cases']
        if not target['root'].get('content', '').strip():
            raise ValueError('empty root content')
        ids = [str(c['id']) for c in cases]
        induction = [str(x['case_id']) for x in target['case_induction']]
        if sorted(ids) != sorted(inputs['required_case_ids']) or sorted(ids) != sorted(induction):
            raise ValueError('case_induction must cover every case exactly once')
        compile_graph({**deepcopy(target), 'query_node': {'id': 'root'}, 'outside_query': None}, '', cases)
    elif phase == 'map':
        dag = deepcopy(inputs['DAG'])
        nodes = {n['id']: n for n in dag['nodes']}
        cases = [{'id': n['id'].removeprefix('case:').removesuffix('(query)'), 'text': n['content']}
                 for n in dag['nodes'] if n['type'].lower() == 'case']
        outside = target['outside']
        if outside is not None:
            if target['node_id'] is not None or not isinstance(outside, dict):
                raise ValueError('outside mapping requires null node_id and an object')
            if nodes[outside['parent_id']]['type'].lower() not in {'root', 'slot'}:
                raise ValueError('outside parent must be Root/Slot')
            if not outside['content'].strip() or not outside['label'].strip():
                raise ValueError('empty outside description')
            position = '_outside_query'
            while position in nodes:
                position += '_'
            dag['nodes'].append({'id': position, 'type': 'Query', 'content': outside['content']})
            dag['edges'].append({'from': outside['parent_id'], 'to': position, 'label': outside['label']})
        else:
            position = target['node_id']
            if position not in nodes:
                raise ValueError('unknown node_id')
        return compile_graph({'DAG': dag, 'query_node': {'id': position}}, inputs['query'], cases)
    elif phase == 'pre_policy':
        normalized = pre_policy(inputs['history'], inputs['previous'], lambda *a, **k: deepcopy(target))
        if (normalized['mode'], normalized['query']) != (target['mode'], target['query']):
            raise ValueError('inconsistent policy action')
    else:
        return normalize_post_output(deepcopy(target), deepcopy(inputs))


def grounded_build(inputs, target):
    """Check lexical overlap with each source, independent of the query."""
    sources = {str(c['id']): set(tokenize(c['text'])) for c in inputs['cases']}
    for item in target['case_induction']:
        text = ' '.join([item['topic'], *item['subtopics'], *item['attributes']])
        shared = sources[str(item['case_id'])].intersection(tokenize(text))
        shared.difference_update('the and are for you that with this can from your not may have'.split())
        if not item['topic'].strip() or not any(w.isdigit() or len(w) >= 3 for w in shared):
            return False
    return True


def rank(turn, gold):
    ids = turn['retrieval']['case_ids']
    return ids.index(gold) if gold in ids else float('inf')


def keep(phase, inputs, target, checked, record):
    """Use outcomes and later feedback only to select the original call."""
    success = record['status'] == 'completed' and record['evaluation']['correct'] is True
    gold = record['golden_id']
    if phase == 'build':
        return success or grounded_build(inputs, target)
    if phase == 'map':
        return success or gold in checked['available_cases']

    # The history before turn i contains the initial question and i complete exchanges.
    turns, history = record['turns'], inputs['history']
    i = len(history) // 2
    turn = turns[i]
    if turn['status'] != 'ok' or history != record['history'][:2 * i + 1]:
        return False
    if phase == 'pre_policy':
        mode = target['mode']
        if not i or mode != turn['pre_policy']['mode']:
            return False
        if success:
            return True
        prev = turns[i - 1]
        if mode == 'rewrite':
            return rank(turn, gold) < rank(prev, gold)
        before, after = prev['ksc']['available_cases'], turn['ksc']['available_cases']
        if mode == 'reuse':
            return before == after == [gold]
        return gold in after and (gold not in before or set(after) < set(before))

    if checked != turn['post_policy']:
        return False
    if checked['label'] == 'recommend':
        return (success and i == len(turns) - 1 and checked['information']['case_id'] == gold
                and checked['response'] == record['golden_response'])

    question = checked['response'].casefold()
    if any(m['role'] == 'assistant' and m['content'].strip().casefold() == question for m in history):
        return False
    if not turn.get('user_response') or i + 1 >= len(turns):
        return False
    following = turns[i + 1]
    if following['status'] != 'ok':
        return False
    after = following['ksc']['available_cases']
    if checked['label'] == 'confirm':
        return success or gold in after
    feedback = following['pre_policy']['feedback_status']
    if not any(f['reply_index'] == len(history) + 1 and f['status'] in ('answered', 'partial')
               and f['fact_quote'].strip() and f['fact_quote'] in turn['user_response'] for f in feedback):
        return False
    if success:
        return True
    before = turn['ksc']['available_cases']
    return gold in after and (gold not in before or len(after) < len(before)
                              or before == after == [gold] or rank(following, gold) < rank(turn, gold))


def example(entry, record):
    role = entry['stage']
    inputs, target = entry['input'], entry['output']
    if (entry.get('status') != 'ok' or (entry.get('validation') or {}).get('status') == 'error'
            or (entry.get('metadata') or {}).get('finish_reason') == 'length'):
        raise ValueError('failed or truncated call')
    phase = inputs['phase'] if role == 'ksc' else role
    if role == 'ksc' and phase not in ('build', 'map'):
        raise ValueError('unknown KSC phase')
    raw = entry.get('raw_output')
    if raw is not None and json.loads(raw) != target:
        raise ValueError('invalid raw output')
    checked = validate(phase, inputs, target)
    if not keep(phase, inputs, target, checked, record):
        return None
    prompt = PROMPTS[phase]
    completion = raw if isinstance(raw, str) else json.dumps(target, ensure_ascii=False)
    return digest([prompt, inputs]), {'messages': messages(prompt, inputs) +
                                     [{'role': 'assistant', 'content': completion}]}


def export(run, output, dev_fraction=0.1, test_fraction=0.1, seed=42):
    if not (0 <= dev_fraction and 0 <= test_fraction and dev_fraction + test_fraction < 1):
        raise ValueError('fractions must be nonnegative and sum to less than one')
    if output.exists() and any(output.iterdir()):
        raise ValueError('use a new output directory')
    manifest = read(run / 'manifest.json')
    if manifest['agent'] != 'kstate' or Path(manifest['episodes']).stem in ('test', 'dev'):
        raise ValueError('use KState training episodes')
    traces = read(run / 'diagnostics.json')
    predictions = read(run / 'predictions.json')
    predictions.pop('summary', None)
    if not traces or traces.keys() != predictions.keys():
        raise ValueError('diagnostics and predictions must contain the same nonempty episode set')
    for eid, record in predictions.items():
        if (record['episode_id'] != eid or type(record['evaluation']['correct']) is not bool
                or not record['golden_id'] or record['golden_response'] not in ('Yes', 'No')):
            raise ValueError(f'invalid teacher result: {eid}')
    ids = sorted(traces)
    random.Random(seed).shuffle(ids)

    def count(fraction):
        return max(1, round(len(ids) * fraction)) if fraction else 0

    t, d = count(test_fraction), count(dev_fraction)
    if t + d >= len(ids):
        raise ValueError('too few episodes; reduce split fractions or set one to zero')
    splits = {'test': ids[:t], 'dev': ids[t:t+d], 'train': ids[t+d:]}
    seen, info = set(), {}
    output.mkdir(parents=True, exist_ok=True)
    # Held-out inputs take precedence over identical training inputs.
    for split, episodes in splits.items():
        buckets = {role: [] for role in ROLES}
        invalid = filtered = duplicates = 0
        for eid in episodes:
            for entry in traces[eid]['trace']:
                role = entry.get('stage')
                if role not in ROLES:
                    continue
                try:
                    result = example(entry, predictions[eid])
                except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                    invalid += 1
                    continue
                if result is None:
                    filtered += 1
                    continue
                key, row = result
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                buckets[role].append(row)
        for role, rows in buckets.items():
            name = f'{role}_{split}'
            dump(output / f'{name}.json', rows)
            info[name] = dict(file_name=f'{name}.json', formatting='sharegpt',
                              columns={'messages': 'messages'},
                              tags=dict(role_tag='role', content_tag='content', user_tag='user',
                                        assistant_tag='assistant', system_tag='system'))
        print(split, 'episodes:', len(episodes), 'invalid:', invalid, 'filtered:', filtered, 'duplicates:', duplicates,
              {role: len(rows) for role, rows in buckets.items()})
    dump(output / 'dataset_info.json', info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dev-fraction', type=float, default=0.1)
    parser.add_argument('--test-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    export(args.teacher_run, args.output_dir, args.dev_fraction, args.test_fraction, args.seed)
