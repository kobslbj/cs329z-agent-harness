"""Problem 3 (bm25): BM25 on an inverted index."""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

from cs329z_hw1.tokenizer import tokenize

K1 = 1.5
B = 0.75


class BM25Index:
    def __init__(self, docs: list[str]) -> None:
        # 每個（詞, 文件）一個值：term -> [(doc_id, tf), ...]，只存 tf > 0 的
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        # 每份文件一個值：doc_len[doc_id] = |d|
        self.doc_len: list[int] = []
        # 整個語料庫一個值
        self.N: int = 0
        self.avgdl: float = 0.0
        # 每個詞一個值：事先算好的 IDF
        self.idf: dict[str, float] = {}

        for doc_id, text in enumerate(docs):
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((doc_id, tf))

        self.N = len(self.doc_len)
        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0

        for term, plist in self.postings.items():
            n_t = len(plist)
            self.idf[term] = math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_id, tf in plist:
                norm = K1 * (1 - B + B * self.doc_len[doc_id] / self.avgdl)
                scores[doc_id] += idf * tf * (K1 + 1) / (tf + norm)
        top = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [(int(doc_id), float(score)) for doc_id, score in top]
