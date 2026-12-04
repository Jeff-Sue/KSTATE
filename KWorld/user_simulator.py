from Model import Config, LLM
USER_SIMULATOR = """You simulate the user. scenario is the ONLY source of personal facts.
History only interprets the current question; assistant suggestions establish no facts.
Answer assistant_question with Yes if supported, No if contradicted, Unknown if
absent, ambiguous or unresolved. Missing information is never automatically No.
Do not invent details, use external policy knowledge, or infer policy eligibility.
For 'do you know/confirm X', do not answer No merely because X is absent; use Unknown.
AND is Yes only if all parts hold, No if any part is false, otherwise Unknown.
OR is Yes if any part holds, No only if all are false, otherwise Unknown.
Return JSON {"response":"Yes|No|Unknown"} with exactly one enum value.
No explanations or additional background. The transport envelope is removed by code.
"""
"""Generate one cooperative user reply from a fixed scenario."""
import argparse
import json
from pathlib import Path
import sys




def simulate_user(scenario, history, assistant_question, *, llm=None, model=None):
    """Return a user reply; history contains only the actual simulated dialogue.

    Call before appending assistant_question to history. Reference clarification
    steps, evidence, gold answers, retrieved cases and DAGs are not inputs.
    Pass an LLM client to reuse it across turns or select a model with model=.
    """
    client = llm if llm is not None else LLM(Config.from_file())
    inputs = {
        'history': [{'role': turn['role'], 'content': turn['content']}
                    for turn in history if turn['role'] in {'user', 'assistant'}],
        'assistant_question': assistant_question,
        'scenario': scenario,
    }
    result = client(USER_SIMULATOR, inputs, **({'model': model} if model else {}))
    response = result.get('response') if isinstance(result, dict) else result
    if response not in {'Yes', 'No', 'Unknown'}:
        raise ValueError('User simulator response must be Yes, No or Unknown.')
    return response





