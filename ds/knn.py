"""k-nearest neighbour with a bounded max-heap (top matches in O(n log k))."""
import heapq
from collections import Counter
import numpy as np


def k_nearest(query, bank, k=1):
    """bank: (n, m). Returns list of (distance, index) sorted ascending."""
    heap = []  # max-heap via negated distance
    for i, row in enumerate(bank):
        d = float(np.linalg.norm(query - row))
        if len(heap) < k:
            heapq.heappush(heap, (-d, i))
        elif d < -heap[0][0]:
            heapq.heapreplace(heap, (-d, i))
    return sorted((-nd, i) for nd, i in heap)


def predict(query, bank, labels, k=1):
    """Majority vote among k nearest; ties broken by nearest."""
    nn = k_nearest(query, bank, k)
    votes = Counter(labels[i] for _, i in nn)
    best = max(votes.values())
    for _, i in nn:
        if votes[labels[i]] == best:
            return labels[i], nn
