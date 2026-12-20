#!/usr/bin/env python3
"""Dependency-free BM25 retrieval evaluation for OR-ShARC (Python 3.9+)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


KS = (1, 3, 5, 10, 20)
DEFAULT_NEGATIVE_WEIGHT = 0.05


def filter_negative_terms(query, negative_slots=None):
    """Report all scored negative terms, preserving the v5 scoring behavior.

    Query overlap is reported, not removed. No word-family or stopword filtering.
    """
    positive = set(tokenize(query))
    proposed = {word for item in negative_slots or [] for word in tokenize(item['text'])}
    return {'version': 'all_proposed_terms_v1',
            'retained_terms': sorted(proposed), 'dropped_terms': {},
            'query_overlap_terms': sorted(proposed & positive)}

def load_json(path):
    text = path.read_text(encoding='utf-8')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75, negative_weight=DEFAULT_NEGATIVE_WEIGHT):
        if negative_weight < 0:
            raise ValueError("negative_weight cannot be negative")
        self.negative_weight = negative_weight
        self.ids = sorted(documents)  # Stable document-ID tie breaking.
        self.postings = defaultdict(list)
        counts = [Counter(tokenize(documents[key])) for key in self.ids]
        lengths = [sum(count.values()) for count in counts]
        average = sum(lengths) / len(lengths)
        if average == 0:
            raise ValueError('The corpus contains no searchable tokens.')
        for index, count in enumerate(counts):
            norm = k1 * (1 - b + b * lengths[index] / average)
            for term, frequency in count.items():
                self.postings[term].append((index, frequency * (k1 + 1) / (frequency + norm)))
        self.idf = {
            term: math.log(1 + (len(self.ids) - len(items) + 0.5) / (len(items) + 0.5))
            for term, items in self.postings.items()
        }

    def retrieve(self, query, k=20, negative_slots=None):
        scores = [0.0] * len(self.ids)
        for term in sorted(set(tokenize(query))):
            for index, weight in self.postings.get(term, ()):
                scores[index] += self.idf[term] * weight
        positive = list(scores)
        negative_terms = filter_negative_terms(query, negative_slots)['retained_terms']
        for term in negative_terms:
            for index, weight in self.postings.get(term, ()):
                scores[index] -= self.negative_weight * self.idf[term] * weight
        ranked = sorted((i for i in range(len(scores)) if positive[i] > 0), key=lambda i: (-scores[i], self.ids[i]))[:k]
        return [(self.ids[i], scores[i]) for i in ranked]








