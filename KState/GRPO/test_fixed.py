"""Offline protocol tests for the two frozen vLLM policies."""
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from KState.GRPO_verl.fixed import FixedPolicies


def reply(data, status=200):
    return SimpleNamespace(status=status, read=lambda: json.dumps(data).encode())


def completion(reason='stop', prompt=3, count=2):
    return reply({'choices': [{'text': '  {}', 'finish_reason': reason}],
                  'usage': {'prompt_tokens': prompt, 'completion_tokens': count}})


class FixedTests(unittest.TestCase):
    def setUp(self):
        self.pre, self.post = Mock(), Mock()
        for tokenizer, ids in ((self.pre, [1, 2, 3]), (self.post, [4, 5, 6])):
            tokenizer.apply_chat_template.return_value = '<|im_start|>assistant\n'
            tokenizer.encode.return_value = ids
        loader = Mock(side_effect=[self.pre, self.post])
        module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=loader))
        self.args = ('/pre', '/post', 'http://127.0.0.1:8100/v1', 'http://127.0.0.1:8101/v1/')
        with patch.dict(sys.modules, transformers=module):
            self.client = FixedPolicies(*self.args, max_length=5, max_new_tokens=4)
        self.assertEqual(loader.call_args_list, [call('/pre', local_files_only=True),
                                                 call('/post', local_files_only=True)])
        connection = patch('http.client.HTTPConnection')
        self.connect = connection.start()
        self.addCleanup(connection.stop)
        self.conn = self.connect.return_value

    def test_greedy_tokens_and_length(self):
        self.conn.getresponse.return_value = completion('length')
        raw, meta = self.client('pre_policy', 'system', {'question': 'private'})
        self.connect.assert_called_once_with('127.0.0.1', 8100, timeout=300)
        self.assertFalse(self.pre.apply_chat_template.call_args.kwargs['enable_thinking'])
        self.pre.encode.assert_called_once_with('<|im_start|>assistant\n<think>\n\n</think>\n\n',
                                                 add_special_tokens=False)
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ('POST', '/v1/completions'))
        self.assertEqual(headers, {'Content-Type': 'application/json'})
        self.assertEqual(json.loads(body), dict(model='pre_policy', prompt=[1, 2, 3], max_tokens=2,
                                                temperature=0, top_p=1, top_k=-1, repetition_penalty=1,
                                                n=1, stream=False))
        self.assertEqual(raw, '  {}')
        self.assertEqual(meta['finish_reason'], 'length')
        self.assertEqual(meta['usage'], dict(prompt_tokens=3, completion_tokens=2, total_tokens=5))
        self.conn.close.assert_called_once()

    def test_check_aliases(self):
        pre = reply({'data': [{'id': 'pre_policy'}]})
        post = reply({'data': [{'id': 'post_policy'}]})
        self.conn.getresponse.side_effect = [pre, post, pre, pre]
        self.client.check()
        self.assertEqual(self.conn.request.call_args_list, [call('GET', '/v1/models')] * 2)
        self.assertEqual(self.connect.call_args_list, [call('127.0.0.1', p, timeout=300)
                                                       for p in (8100, 8101)])
        with self.assertRaisesRegex(RuntimeError, 'post_policy'):
            self.client.check()

    def test_stale_server(self):
        self.conn.getresponse.return_value = reply({"data": [{"id": "pre_policy", "root": "/old"}]})
        with self.assertRaisesRegex(RuntimeError, "different SFT"):
            self.client.check()

    def test_invalid_inputs_never_sent(self):
        self.pre.encode.return_value = list(range(5))
        for role in ('pre_policy', 'build'):
            with self.assertRaises(ValueError):
                self.client(role, 'prompt', {})
        with patch.dict(sys.modules, transformers=Mock()):
            for host in ('example.org', 'user@localhost'):
                with self.assertRaises(ValueError):
                    FixedPolicies('/pre', '/post', f'http://{host}:8100/v1', self.args[-1], 5, 4)
        self.connect.assert_not_called()

    def test_service_errors(self):
        self.conn.getresponse.side_effect = [
            reply({'error': 'private'}, status=500), reply({'error': 'private'}),
            reply({}), completion('error'), completion(prompt=4), completion(count=3), TimeoutError()]
        for _ in range(7):
            with self.assertRaises(RuntimeError) as caught:
                self.client('post_policy', 'prompt', {})
            self.assertNotIn('private', str(caught.exception))
        self.assertEqual(self.conn.close.call_count, 7)

    def test_concurrent_requests(self):
        barrier = threading.Barrier(2, timeout=5)
        connections = [Mock(), Mock()]
        for conn in connections:
            conn.getresponse.side_effect = lambda: (barrier.wait(), completion())[1]
        self.connect.side_effect = connections
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.client('post_policy', 'p', {}), range(2)))
        self.assertEqual([meta['finish_reason'] for _, meta in results], ['stop'] * 2)
        for conn in connections:
            self.assertEqual(json.loads(conn.request.call_args.args[2])['prompt'], [4, 5, 6])
            conn.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
