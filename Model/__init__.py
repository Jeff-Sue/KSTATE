"""Shared local/API settings. Credentials belong in ignored config.local.json."""
from dataclasses import dataclass, field, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    model: str = 'Qwen3-8B'
    base_url: str = ''
    api_key: str = field(default='', repr=False)
    timeout: int = 300
    api_max_attempts: int = 5
    api_retry_delay: float = 15
    api_workers: int = 8
    local_models: dict = field(default_factory=lambda: {
        'Qwen3-8B': '/share/home/jiahui/Models/Qwen3-8B/Qwen/Qwen3-8B'})
    local_empty_think_models: list[str] = field(default_factory=list)
    local_max_new_tokens: int = 8192
    local_batch_size: int = 2
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20

    @classmethod
    def from_file(cls, path=None):
        default_path = path is None
        path = Path(path) if path is not None else Path(__file__).with_name('config.local.json')
        if not path.exists():
            if default_path:
                return cls()
            raise FileNotFoundError(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        # Accept the old KState config, ignoring method-specific KSC/policy fields.
        keys = {f.name for f in fields(cls)}
        return cls(**{k:v for k,v in data.items() if k in keys})


"""JSON input and per-thread call metadata shared by both backends."""
import json
from threading import local


def messages(prompt, inputs):
    return [{'role':'system', 'content':prompt + '\nReturn one valid JSON object only.'},
            {'role':'user', 'content':json.dumps(inputs, ensure_ascii=False)}]


def parse_json(content):
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError('Model output must be one JSON object.')
    return value


class CallMetadata:
    def __init__(self):
        self._thread = local()

    @property
    def last_call(self):
        return getattr(self._thread, 'last_call', None)

    @last_call.setter
    def last_call(self, value):
        self._thread.last_call = value

    @property
    def last_response(self):
        return getattr(self._thread, 'last_response', None)

    @last_response.setter
    def last_response(self, value):
        self._thread.last_response = value


"""Chat Completions JSON client with bounded retry and ordered concurrent batches."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


import sys
from threading import RLock


class Progress:
    """Fixed-total sample progress; API calls never update it implicitly."""
    def __init__(self, total, label='Samples', initial=0):
        self.total, self.done, self.label = total, initial, label
        self.lock = RLock()
        self.started = time.perf_counter()
        self.closed = False

    def __enter__(self):
        self.draw()
        return self

    def update(self, count=1):
        with self.lock:
            self.done += count
            self.draw()

    def draw(self):
        ratio = self.done / self.total if self.total else 1
        filled = min(24, int(24 * ratio))
        elapsed = time.perf_counter() - self.started
        text = (f"{self.label} [{'#'*filled}{'-'*(24-filled)}] "
                f"{self.done}/{self.total} | {elapsed:.1f}s")
        terminal = getattr(sys.stderr, 'isatty', lambda: False)()
        sys.stderr.write(('\r' if terminal else '') + text +
                         ('\x1b[K' if terminal else '\n'))
        sys.stderr.flush()

    def __exit__(self, *args):
        if getattr(sys.stderr, 'isatty', lambda: False)():
            sys.stderr.write('\n')
            sys.stderr.flush()
        self.closed = True


class APIModel(CallMetadata):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def __call__(self, prompt, inputs, *, model=None):
        c = self.config
        if not c.base_url or not c.api_key:
            raise ValueError('Set base_url and api_key in Model/config.local.json or --config.')
        if c.api_max_attempts < 1 or c.api_retry_delay < 0:
            raise ValueError('Invalid API retry settings.')
        self.last_response = None
        body = {'model':model or c.model, 'messages':messages(prompt, inputs),
                'response_format':{'type':'json_object'}}
        request = Request(c.base_url.rstrip('/') + '/chat/completions',
                          data=json.dumps(body).encode(), headers={
                              'Authorization':'Bearer ' + c.api_key,
                              'Content-Type':'application/json'})
        started = time.perf_counter()
        self.last_call = {'backend':'api', 'model':body['model'], 'attempts':[]}
        try:
            for number in range(1, c.api_max_attempts + 1):
                attempt = {'attempt':number}
                self.last_call['attempts'].append(attempt)
                begin = time.perf_counter()
                try:
                    with urlopen(request, timeout=c.timeout) as response:
                        result = json.load(response)
                    choice = result['choices'][0]
                    self.last_response = choice['message']['content']
                    self.last_call.update(usage=result.get('usage'), http_status=200,
                                          finish_reason=choice.get('finish_reason'))
                    attempt.update(status='ok', http_status=200)
                    if choice.get('finish_reason') == 'length':
                        raise ValueError('API output truncated; no JSON output accepted.')
                    return parse_json(self.last_response)
                except HTTPError as error:
                    detail = error.read().decode('utf-8', errors='replace')
                    error.msg = (str(error.reason) + '; ' + detail).replace(c.api_key, '[REDACTED]')[:1500]
                    attempt.update(status='error', http_status=error.code, message=error.msg)
                    self.last_call['http_status'] = error.code
                    if error.code not in {408,429,500,502,503,504,522,524} or number == c.api_max_attempts:
                        raise
                except (URLError, TimeoutError, ConnectionError) as error:
                    attempt.update(status='error', message=str(error).replace(c.api_key, '[REDACTED]')[:1500])
                    if number == c.api_max_attempts:
                        raise
                finally:
                    attempt['elapsed_seconds'] = time.perf_counter() - begin
                delay = min(c.api_retry_delay * 2 ** (number - 1), 60)
                attempt['retry_wait_seconds'] = delay
                time.sleep(delay)
        finally:
            self.last_call['elapsed_seconds'] = time.perf_counter() - started

    def batch(self, prompt, inputs, *, model=None, workers=None, return_exceptions=False, on_complete=None):
        """Independent requests, concurrent execution, results in original order."""
        workers = self.config.api_workers if workers is None else workers
        if workers < 1:
            raise ValueError('workers must be positive.')
        inputs = list(inputs)
        if not inputs:
            return []
        def run(item):
            try:
                return self(prompt, item, model=model)
            except Exception as error:
                if not return_exceptions:
                    raise
                return error
        results = [None] * len(inputs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run, item): i for i, item in enumerate(inputs)}
            for future in as_completed(futures):
                i = futures[future]
                results[i] = future.result()
                if on_complete is not None:
                    on_complete(i, results[i])
        return results


"""Process-shared Qwen checkpoints with true left-padded batched generation."""
from pathlib import Path
from threading import Lock
import time

_MODELS = {}
_LOAD_LOCK = Lock()


def _load(path):
    with _LOAD_LOCK:
        if path not in _MODELS:
            if not Path(path).is_dir():
                raise FileNotFoundError(f'Local model directory does not exist: {path}')
            from transformers import AutoTokenizer, AutoModelForCausalLM
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype='auto', device_map='auto', local_files_only=True)
            model.eval()
            _MODELS[path] = (tokenizer, model, Lock())
        return _MODELS[path]


class LocalModel(CallMetadata):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def __call__(self, prompt, inputs, *, model=None):
        return self.batch(prompt, [inputs], model=model)[0]

    def batch(self, prompt, inputs, *, model=None, batch_size=None, return_exceptions=False):
        import torch
        c = self.config
        size = c.local_batch_size if batch_size is None else batch_size
        if size < 1 or c.local_max_new_tokens < 1:
            raise ValueError('batch_size and local_max_new_tokens must be positive.')
        if not inputs:
            return []
        selected = model or c.model
        path = c.local_models.get(selected, selected)
        tokenizer, network, lock = _load(path)
        results = []
        started = time.perf_counter()
        usage = {'prompt_tokens':0, 'completion_tokens':0}
        self.last_call = {'backend':'local', 'model':selected}
        self.last_response = None
        try:
            with lock, torch.inference_mode():
                for start in range(0, len(inputs), size):
                    texts = [tokenizer.apply_chat_template(messages(prompt, item), tokenize=False,
                             add_generation_prompt=True, enable_thinking=False)
                             for item in inputs[start:start+size]]
                    if selected in c.local_empty_think_models:
                        texts = [
                            text + "<think>\n\n</think>\n\n"
                            if text.endswith("<|im_start|>assistant\n") else text
                            for text in texts
                        ]
                        tokens = tokenizer(texts, padding=True, add_special_tokens=False,
                                           return_tensors='pt').to(network.device)
                    else:
                        tokens = tokenizer(texts, padding=True, return_tensors='pt').to(network.device)
                    generated = network.generate(**tokens, max_new_tokens=c.local_max_new_tokens,
                        do_sample=True, temperature=c.temperature, top_p=c.top_p, top_k=c.top_k,
                        pad_token_id=tokenizer.pad_token_id)
                    width = tokens['input_ids'].shape[1]
                    eos = network.generation_config.eos_token_id
                    eos_ids = set(eos if isinstance(eos, list) else [eos])
                    for i, row in enumerate(generated):
                        output = row[width:].tolist()
                        stop = next((j+1 for j, t in enumerate(output) if t in eos_ids), len(output))
                        output = output[:stop]
                        content = tokenizer.decode(output, skip_special_tokens=True).strip()
                        self.last_response = content
                        usage['prompt_tokens'] += int(tokens['attention_mask'][i].sum().item())
                        usage['completion_tokens'] += len(output)
                        try:
                            if len(output) >= c.local_max_new_tokens and output[-1] not in eos_ids:
                                raise ValueError('Local output truncated; increase local_max_new_tokens.')
                            results.append(parse_json(content))
                        except ValueError as error:
                            if not return_exceptions:
                                raise
                            results.append(error)
        finally:
            usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
            self.last_call.update(usage=usage, elapsed_seconds=time.perf_counter()-started,
                                  batch_items=len(inputs))
        return results


"""Uniform role-independent local/API dispatch."""
from threading import local


class LLM:
    def __init__(self, config=None):
        self.config = config or Config.from_file()
        self._thread = local()
        self.api = APIModel(self.config)
        self.local = LocalModel(self.config)

    def _backend(self, model):
        return self.local if (model or self.config.model) in self.config.local_models else self.api

    @property
    def last_call(self):
        return getattr(self._thread, 'backend', self._backend(None)).last_call

    @property
    def last_response(self):
        return getattr(self._thread, 'backend', self._backend(None)).last_response

    def __call__(self, prompt, inputs, *, model=None):
        backend = self._backend(model)
        self._thread.backend = backend
        return backend(prompt, inputs, model=model)

    def batch(self, prompt, inputs, *, model=None, workers=None, return_exceptions=False, on_complete=None):
        backend = self._backend(model)
        self._thread.backend = backend
        options = {'workers': workers} if backend is self.api and workers is not None else {}
        if backend is self.api:
            options['on_complete'] = on_complete
        results = backend.batch(prompt, inputs, model=model,
                                return_exceptions=return_exceptions, **options)
        if backend is self.local and on_complete is not None:
            for i, result in enumerate(results):
                on_complete(i, result)
        return results


__all__ = ['Config', 'LLM', 'APIModel', 'LocalModel', 'Progress']
