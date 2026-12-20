"""Offline regressions. No API, model weights, tokenizer download or training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from .export import export, dump, read, jsonl, KSC_BUILD, validate
from .train import prepare, resume_checkpoint, verify_encoding


BUILD_INPUT = {'phase': 'build', 'cases': [{'id': 'a', 'text': 'Only blue cars.'}, {'id': 'b', 'text': 'Only red cars.'}], 'required_case_ids': ['a', 'b']}
BUILD = {'root': {'content': 'Car colors'}, 'case_induction': [
    {'case_id': 'a', 'topic': 'blue', 'subtopics': [], 'attributes': ['blue']},
    {'case_id': 'b', 'topic': 'red', 'subtopics': [], 'attributes': ['red']}],
    'groups': [], 'case_links': [{'case_id': 'a', 'parent_id': 'root', 'label': 'blue'},
                                {'case_id': 'b', 'parent_id': 'root', 'label': 'red'}]}


def entry(inputs=None, target=None):
    target = deepcopy(BUILD if target is None else target)
    return {'stage': 'ksc', 'status': 'ok', 'prompt': KSC_BUILD,
            'input': deepcopy(BUILD_INPUT if inputs is None else inputs),
            'output': target, 'raw_output': json.dumps(target), 'model': 'teacher'}


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root/'run'
        self.run.mkdir()
        dump(self.run/'manifest.json', {'agent': 'kstate'})
        dump(self.run/'diagnostics.json', {'failure': {'trace': [entry()]}})
        dump(self.run/'predictions.json', {'failure': {'evaluation': {'correct': False}, 'golden_id': 'NEVER_IN_MESSAGES'}})

    def tearDown(self):
        self.temp.cleanup()

    def test_failed_episode_retains_valid_calls_and_no_hidden_labels(self):
        export(self.run, self.root/'data', smoke=True)
        items = read(self.root/'data/ksc_train.json')
        self.assertEqual(len(items), 1)
        self.assertNotIn('NEVER_IN_MESSAGES', json.dumps(items[0]['messages']))
        self.assertEqual(json.loads(items[0]['messages'][-1]['content']), BUILD)
        self.assertEqual(json.loads(items[0]['messages'][1]['content']), BUILD_INPUT)

    def test_formal_requires_review_not_success_filter(self):
        dump(self.run/'predictions.json', {'failure': {'evaluation': {'correct': True}}})
        export(self.run, self.root/'pending')
        self.assertEqual(read(self.root/'pending/ksc_train.json'), [])
        review = [json.loads(x) for x in (self.root/'pending/review.jsonl').read_text().splitlines()]
        review[0]['decision'] = 'accept'
        jsonl(self.root/'reviewed.jsonl', review)
        export(self.run, self.root/'approved', review=self.root/'reviewed.jsonl')
        self.assertEqual(len(read(self.root/'approved/ksc_train.json')), 1)

    def test_invalid_reference_rejected_and_review_can_repair(self):
        bad = deepcopy(BUILD)
        bad['case_links'][0]['parent_id'] = 'not-a-node'
        dump(self.run/'diagnostics.json', {'failure': {'trace': [entry(target=bad)]}})
        export(self.run, self.root/'bad', smoke=True)
        self.assertEqual(read(self.root/'bad/ksc_train.json'), [])
        review = [json.loads((self.root/'bad/review.jsonl').read_text())]
        review[0].update(decision='accept', replacement_output=BUILD)
        jsonl(self.root/'fixed.jsonl', review)
        export(self.run, self.root/'fixed', review=self.root/'fixed.jsonl')
        self.assertEqual(len(read(self.root/'fixed/ksc_train.json')), 1)

    def test_episode_split_and_cross_split_deduplication(self):
        dump(self.run/'diagnostics.json', {e: {'trace': [entry(), entry()]} for e in ['a','b','c','d']})
        dump(self.run/'predictions.json', {e: {} for e in ['a','b','c','d']})
        report = export(self.run, self.root/'split', smoke=True, dev_fraction=.25)
        self.assertEqual(report['counts']['ksc_train'], 0)
        self.assertEqual(report['counts']['ksc_dev'], 1)
        self.assertEqual(len(report['duplicates']), 7)
        self.assertEqual(list(report['episode_splits'].values()).count('dev'), 1)

    def test_stale_review_rejected_and_output_not_overwritten(self):
        jsonl(self.root/'stale.jsonl', [{'sample_id':'old', 'decision':'accept'}])
        with self.assertRaisesRegex(ValueError, 'stale'):
            export(self.run, self.root/'new', review=self.root/'stale.jsonl')
        export(self.run, self.root/'data')
        with self.assertRaisesRegex(ValueError, 'not empty'):
            export(self.run, self.root/'data')

    def test_raw_mismatch_and_truncated_response_are_not_accepted(self):
        item = entry()
        item['raw_output'] = '{}'
        item['metadata'] = {'finish_reason': 'length'}
        dump(self.run/'diagnostics.json', {'failure': {'trace': [item]}})
        report = export(self.run, self.root/'badraw', smoke=True)
        self.assertEqual(report['counts']['ksc_train'], 0)

    def test_old_prompt_excluded_from_smoke(self):
        item = entry()
        item['prompt'] = 'obsolete prompt'
        dump(self.run/'diagnostics.json', {'failure': {'trace': [item]}})
        report = export(self.run, self.root/'old', smoke=True)
        self.assertEqual(report['prompt_changed'], 1)
        self.assertEqual(report['counts']['ksc_train'], 0)

    def test_dataset_tampering_and_smoke_formal_guard(self):
        config = self.root/'config.json'
        dump(config, {'sft': {'model_name_or_path':'', 'cutoff_len':8192, 'lora_rank':16,
            'lora_alpha':32, 'gradient_accumulation_steps':4, 'learning_rate':1e-4, 'num_train_epochs':2}})
        export(self.run, self.root/'data', smoke=True)
        with self.assertRaisesRegex(ValueError, 'smoke-only'):
            prepare(config, self.root/'data', self.root/'out')
        cfg, rows, _ = prepare(config, self.root/'data', self.root/'out', smoke=True)
        self.assertEqual(cfg['model_name_or_path'], '')
        self.assertFalse(cfg['train_on_prompt'])
        self.assertEqual(cfg['max_steps'], 2)
        dump(self.root/'data/ksc_train.json', [])
        with self.assertRaisesRegex(ValueError, 'modified'):
            prepare(config, self.root/'data', self.root/'out', smoke=True)

    def test_map_rejects_unknown_node_and_outside_case_parent(self):
        inputs = {'query': 'Cars?', 'DAG': {'nodes': [
            {'id':'root','type':'Root','content':'Cars'}, {'id':'case:a','type':'Case','content':'Blue'}],
            'edges':[{'from':'root','to':'case:a','label':'Blue'}]}}
        validate('map', inputs, {'node_id':'root','outside':None})
        with self.assertRaises(ValueError):
            validate('map', inputs, {'node_id':'missing','outside':None})
        with self.assertRaisesRegex(ValueError, 'Root/Slot'):
            validate('map', inputs, {'node_id':None,'outside':{'parent_id':'case:a','label':'new','content':'new'}})

    def test_old_reuse_label_cannot_hide_changed_query(self):
        inputs = {'history': [{'role':'user','content':'Cars?'}], 'previous': {
            'query':'blue cars', 'available_cases':['a','b'], 'negative_slots':[]}}
        with self.assertRaisesRegex(ValueError, 'action boundary'):
            validate('pre_policy', inputs, {'mode':'reuse','query':'red cars','negative_slots':[],'feedback_status':[]})

    def test_mask_rejects_prompt_loss_and_truncation(self):
        verify_encoding([1,2], [3,4], [1,2,3,4], [-100,-100,3,4], 4)
        with self.assertRaisesRegex(ValueError, 'mask'):
            verify_encoding([1,2], [3,4], [1,2,3,4], [1,2,3,4], 4)
        with self.assertRaisesRegex(ValueError, 'no truncation'):
            verify_encoding([1,2], [3,4], [1,3,4], [-100,3,4], 3)

    def test_resume_ignores_incomplete_checkpoint(self):
        for n in [2, 10, 20]:
            path = self.root/f'checkpoint-{n}'
            path.mkdir()
            for filename in ['trainer_state.json','optimizer.pt','scheduler.pt','adapter_model.safetensors']:
                if n != 20 or filename != 'optimizer.pt':
                    (path/filename).touch()
        self.assertEqual(Path(resume_checkpoint(self.root)).name, 'checkpoint-10')


if __name__ == '__main__':
    unittest.main()
