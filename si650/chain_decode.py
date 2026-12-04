"""Build five-passage sets that cover likely backward evidence chains."""

from collections import defaultdict

import numpy as np
import torch

from .settings import BUDGET, CANDIDATES, POOL


BEAM = 32
QWEN_PRIOR = 0.40
UNARY_CREDIT = 0.16
DOC_BITS = np.left_shift(np.uint64(1), np.arange(POOL, dtype=np.uint64))


def beam_search(support, terminal, links, hops):
    """Keep up to BEAM ordered paths at each of depths two, three and four."""
    first, positions = terminal.log_softmax(-1).topk(BEAM)
    path, score = positions[..., None], first
    length_prior = hops.softmax(-1)
    batch = torch.arange(len(path), device=path.device)
    hypotheses = []
    for depth in range(1, hops.shape[-1] + 1):
        linked = links[batch[:, None, None], path].mean(-2)
        extension = support[:, None, :] + linked
        extension.scatter_(-1, path, -torch.inf)
        log_mass = score[..., None] + extension.log_softmax(-1)
        score, ix = log_mass.flatten(1).topk(BEAM)
        origin = ix // POOL
        path = torch.cat((path[batch[:, None], origin], (ix % POOL)[..., None]), -1)
        hypotheses.append((path.cpu().numpy(), (score.exp() * length_prior[:, depth - 1, None]).cpu().numpy()))
    return hypotheses


def set_bits(sets):
    return np.bitwise_or.reduce(DOC_BITS[np.asarray(sets, dtype=np.int64)], axis=-1)


class ChainPosterior:
    def __init__(self, paths, unigram):
        weights = defaultdict(float)
        for rows, mass in paths:
            for doc_ids, p in zip(rows, mass, strict=True):
                weights[tuple(sorted(int(d) for d in doc_ids))] += float(p)
        self.chains = list(weights)
        self.bits = np.asarray([set_bits(row) for row in self.chains], dtype=np.uint64)
        self.mass = np.asarray(list(weights.values()), dtype=np.float64)
        self.mass /= max(float(self.mass.sum()), np.finfo(np.float64).tiny)
        self.unigram = unigram

    def utility(self, groups):
        group = np.asarray(groups, dtype=np.int64)
        contained = (set_bits(group)[:, None] & self.bits) == self.bits
        return contained @ self.mass + UNARY_CREDIT * self.unigram[group].sum(-1)

    def finish(self, partial):
        selected = list(partial)
        covered = set_bits(selected)
        while len(selected) < BUDGET:
            missing = self.bits & ~covered
            one_left = (missing != 0) & ((missing & (missing - np.uint64(1))) == 0)
            docs = np.searchsorted(DOC_BITS, missing[one_left])
            gain = np.bincount(docs, weights=self.mass[one_left], minlength=POOL)
            score = gain + UNARY_CREDIT * self.unigram
            score[selected] = -np.inf
            best = int(score.argmax())
            selected.append(best)
            covered |= DOC_BITS[best]
        return tuple(sorted(selected))

    def proposals(self, reference, incumbent):
        old = {tuple(sorted(r)) for r in reference}
        # Retain a path from each length before pooling high-probability alternatives.
        preferred = sorted(range(len(self.chains)), key=lambda i: -self.mass[i])
        roots = [i for length in (2, 3, 4) for i in [next(j for j in preferred if len(self.chains[j]) == length)]]
        probes = list(dict.fromkeys(roots + preferred[:40]))
        candidate = {self.finish(self.chains[i]) for i in probes}
        near = [int(d) for d in np.argsort(-self.unigram, kind="stable") if d not in incumbent][:8]
        for d in near:
            candidate.update(tuple(sorted([v for j, v in enumerate(incumbent) if j != i] + [d]))
                             for i in range(BUDGET))
        options = sorted(candidate - old)
        if not options:
            return []
        scores = self.utility(options)
        keep = np.argsort(-scores, kind="stable")[:CANDIDATES]
        return [options[i] for i in keep]
