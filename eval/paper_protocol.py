"""VersusQ evaluation protocol (Sections 3.2 and 4.1, Appendices C and D)."""

import math
import random
from heapq import heapify, heappop, heappush

IN_DOMAIN = ('LSVQ', 'LSVQ_1080p')
OUT_OF_DOMAIN = ('Konvid-1k', 'LIVE-VQC', 'LIVE-YT-Gaming', 'Waterloo_IVC_4K', 'VDPVE')
PAPER_COUNTS = {
    'LSVQ': 7182, 'LSVQ_1080p': 3573, 'Konvid-1k': 1200, 'LIVE-VQC': 585,
    'LIVE-YT-Gaming': 600, 'Waterloo_IVC_4K': 1200, 'VDPVE': 839,
}
BATCHES = 50


def batch_sizes(n):
    """Round cumulative targets up, keeping exactly 5N queries even for odd N."""
    if n < 2:
        raise ValueError('At least two distinct videos are required')
    targets = [(i * 5 * n + BATCHES - 1) // BATCHES for i in range(BATCHES + 1)]
    return [end - start for start, end in zip(targets, targets[1:])]


def discrete_outcome(margin, threshold=0.2):
    """Appendix C uses a strict inequality for draws. LSQ uses the full margin."""
    if abs(margin) < threshold or margin == 0:
        return 0
    return 1 if margin > 0 else -1


def solve_margins(comparisons, video_ids):
    """Recover zero-mean scores from (first, second, predicted margin) rows.

    LSQR starts at zero and stays in the row space of the incidence matrix.
    This chooses the minimum-norm solution, centered within each component
    while early batches are disconnected. Final scoring requires connectivity.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr

    ids = {name: i for i, name in enumerate(video_ids)}
    columns, margins = [], []
    for a, b, margin in comparisons:
        if a == b or not math.isfinite(margin):
            raise ValueError('A comparison needs two different videos and a finite margin')
        columns.extend((ids[a], ids[b]))
        margins.append(margin)
    if not margins:
        return dict.fromkeys(ids, 0.0)
    m = len(margins)
    incidence = csr_matrix((np.tile([1., -1.], m), columns, np.arange(0, 2 * m + 1, 2)),
                           shape=(m, len(ids)))
    scores, status, *_ = lsqr(incidence, np.asarray(margins, dtype=float), atol=1e-10, btol=1e-10)
    if status not in (0, 1, 2, 4, 5) or not np.isfinite(scores).all():
        raise RuntimeError(f'Least-squares score recovery failed (LSQR status {status})')
    scores -= scores.mean()
    return dict(zip(ids, scores.tolist()))


def sample_pairs(video_ids, ratings, comparisons, count, rng=random):
    """Draw a batch using only previous margins and the comparison graph.

    Shuffle ties independently of input order. Until the graph is connected,
    prefer the nearest partner in a different component, so the first N-1
    successful edges form a spanning tree. Scores stay fixed within a batch.
    """
    ids = list(video_ids)
    n = len(ids)
    if n < 2 or len(set(ids)) != n or count < 0:
        raise ValueError('Invalid video IDs or comparison count')
    rng.shuffle(ids)
    if not comparisons and count <= n // 2:
        return list(zip(ids[:count], ids[count:2 * count]))

    # Independent random tie breaks for the first endpoint and for score ties.
    degree = {name: 0 for name in ids}
    neighbors = {name: set() for name in ids}
    parent = {name: name for name in ids}
    components = n

    def find(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def add(a, b):
        nonlocal components
        degree[a] += 1
        degree[b] += 1
        neighbors[a].add(b)
        neighbors[b].add(a)
        x, y = find(a), find(b)
        if x != y:
            parent[x] = y
            components -= 1

    for a, b, _ in comparisons:
        add(a, b)
    scores = {a: ratings.get(a, {}).get('rating', 0.0) for a in ids}
    order = sorted(ids, key=scores.get)
    position = {a: i for i, a in enumerate(order)}
    queue = [(degree[a], rng.random(), a) for a in ids]
    heapify(queue)

    def nearby(a):
        # Search outward from a in score order, closest side first.
        left, right = position[a] - 1, position[a] + 1
        while left >= 0 or right < n:
            if right == n or (left >= 0 and scores[a] - scores[order[left]] <= scores[order[right]] - scores[a]):
                b = order[left]
                left -= 1
            else:
                b = order[right]
                right += 1
            if components > 1 and find(a) == find(b):
                continue
            if b not in neighbors[a] or len(neighbors[a]) == n - 1:
                return b
        raise RuntimeError('No eligible comparison partner')

    pairs = []
    for _ in range(count):
        while True:
            prior_degree, _, a = heappop(queue)
            if prior_degree == degree[a]:
                break
        b = nearby(a)
        add(a, b)
        heappush(queue, (degree[a], rng.random(), a))
        heappush(queue, (degree[b], rng.random(), b))
        pairs.append((a, b) if rng.randrange(2) else (b, a))
    return pairs
