"""Mine a missing-intermediate training contrast with the terminal support retained."""

import math
import random

from .data import tokens
from .experiment import get_replacement, mining
from .settings import POOL


def cue_documents(label, docs, text_words):
    aliases = {" " + " ".join(words) + " " for value in [label["answer"], *label["aliases"]]
               if (words := tokens(value))}
    return {doc for doc in docs if any(alias in text_words[doc] for alias in aliases)}


def mine_revision(label, pool, lengths, sets, text_words):
    rng = random.Random("role-1124:" + label["id"])
    gold = set(label["gold"])
    middle = sorted(gold - {label["last"]})
    known = set(label["local_negatives"])
    pool_nongold = [doc for doc in pool if doc not in gold]
    rank = {doc: i for i, doc in enumerate(pool)}
    complete = [group for group in sets if gold.issubset(group)]
    fallbacks, _ = mining(label, pool, lengths, "train")
    cues = cue_documents(label, set(pool) | gold, text_words)
    proposals = []
    substitutions = []
    origin = {"actual_positive_pairs": 0, "actual_missing_pairs_in_mixture": 0,
              "missing_pairs_in_mixture": 0, "middle_cue_pairs_in_mixture": 0}

    def audit(kind, target, substitute):
        substitutions.append({"kind": kind, "known_nonsupport": substitute in known,
                              "rank": rank[substitute] + 1,
                              "length_ratio": (lengths[substitute] + 1) / (lengths[target] + 1)})

    for slot, fallback in enumerate(fallbacks):
        if complete:
            pos = list(rng.choice(complete))
            rng.shuffle(pos)
            origin["actual_positive_pairs"] += 1
        else:
            pos = fallback["positive"].copy()
        current = set(pos)
        actual = []
        for proposal in sets:
            other = set(proposal)
            dropped = current - other
            if len(dropped) != 1:
                continue
            removed = next(iter(dropped))
            if removed not in middle:
                continue
            inserted = next(iter(other - current))
            if inserted in gold:
                continue
            has_cue = bool(current & cues and other & cues)
            length_gap = abs(math.log((lengths[inserted] + 1) / (lengths[removed] + 1)))
            # Favour a controlled cue-preserving, length-matched real retrieval error.
            score = int(bool(current & cues) and not has_cue), length_gap + rank[inserted] * 0.32 / POOL
            actual.append((score, removed, inserted))

        real_pair = bool(actual)
        if real_pair:
            _, dropped, added = min(actual)
        else:
            preserved = [doc for doc in middle if (current - {doc}) & cues]
            dropped = rng.choice(preserved or middle)
            added = get_replacement(dropped, pool_nongold, known, rank, lengths, current | gold, rng)
        missing = [added if doc == dropped else doc for doc in pos]
        audit("missing", dropped, added)
        if slot % 2 == 1:
            origin["missing_pairs_in_mixture"] += 1
            origin["actual_missing_pairs_in_mixture"] += int(real_pair)
            origin["middle_cue_pairs_in_mixture"] += int(bool(current & cues and set(missing) & cues))

        complement = rng.choice(sorted(gold - {dropped}))
        exclusions = current | gold
        regular = list(pos)
        for target in (dropped, complement):
            replacement = get_replacement(target, pool_nongold, known, rank, lengths, exclusions, rng)
            exclusions.add(replacement)
            regular[regular.index(target)] = replacement
            audit("regular", target, replacement)

        assert gold - set(missing) == {dropped}
        assert label["last"] in missing
        assert gold - set(regular) == {dropped, complement}
        proposals.append({"positive": pos, "regular": regular, "missing": missing})
    return proposals, substitutions, origin
