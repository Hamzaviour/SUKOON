"""Near-duplicate check, used to keep test sentences (and copies with small edits) out of every training file."""
from collections import defaultdict
from math import ceil


def words(rec):
    return frozenset(t.lower() for t in rec["tokens"] if t.isalnum())


class NearDuplicates:
    """Holds sentences; `rec in nd` is True if a held sentence shares a word-set Jaccard similarity >= threshold.

    Prefix filtering keeps it fast: with words in one fixed order, two sets that similar must share a word among their
    first n - ceil(threshold * n) + 1 words, so only those are indexed.
    """

    def __init__(self, recs, threshold=0.5):
        self.t, self.index = threshold, defaultdict(list)
        for r in recs:
            self.add(r)

    def _prefix(self, w):
        return sorted(w, key=lambda x: (-len(x), x))[:len(w) - ceil(self.t * len(w)) + 1]

    def add(self, rec):
        w = words(rec)
        for x in self._prefix(w):
            self.index[x].append(w)

    def __contains__(self, rec):
        w = words(rec)
        return any(len(w & o) / len(w | o) >= self.t for x in self._prefix(w) for o in self.index.get(x, ()))
