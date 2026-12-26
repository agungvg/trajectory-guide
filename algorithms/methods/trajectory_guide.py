"""TrajectoryGuide — hybrid retrieval + rerank + adaptive guidance.

WSDM Cup 2027 Agentic Search: the fixed agent owns acting; this method only
decides what guidance it reads before each model call. CPU-only, offline,
stdlib-only (no model download, no network, no API key).

Pipeline per get_guidance() call:
  1. Hybrid retrieval over the public trajectory corpus (per domain):
     BM25 (lexical) + TF-IDF cosine over word & char n-grams (semantic-ish),
     fused with Reciprocal Rank Fusion.
  2. Rerank: procedure-verb match, object/constraint overlap, trajectory
     quality (success, brevity), then MMR diversity so the top-k are not
     near-duplicates of each other.
  3. Guidance composition: generalized action skeleton (object numbers and
     locations stripped), domain playbook, current-state summary, and
     loop/stuck detection from interaction history.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or to of in on at for with is are be you your it this that from as by".split())

# Procedure verbs per domain — matching the *procedure*, not just nouns, is
# what transfers across tasks (heat-apple -> heat-tomato).
DOMAIN_VERBS = {
    "alfworld": {"heat", "clean", "cool", "put", "place", "take", "move", "examine", "open", "close", "use"},
    "webshop": {"search", "click", "select", "buy", "check", "compare", "filter", "choose"},
    "hotpotqa": {"search", "lookup", "compare", "finish", "answer", "find"},
}
ALL_VERBS = set().union(*DOMAIN_VERBS.values())

PLAYBOOKS = {
    "alfworld": (
        "Playbook: locate the target object, take it, apply the required "
        "transformation (heat/clean/cool) with the right appliance, then place "
        "it at the exact destination named in the goal. Verify each step from "
        "the observation before moving on; never copy object numbers or "
        "locations from the example."
    ),
    "webshop": (
        "Playbook: extract every constraint from the instruction (product type, "
        "attributes, size/color, price cap). Search with the most specific "
        "terms, open candidates, verify ALL constraints on the product page "
        "and select required options before buying. If a candidate violates "
        "any constraint, go back and try the next one instead of settling."
    ),
    "hotpotqa": (
        "Playbook: identify the bridge entity connecting the two facts. Search "
        "for the first entity, extract the bridge, search the bridge, then "
        "combine both facts and answer with the exact entity/value asked for. "
        "Do not answer from the first document alone."
    ),
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOP and len(t) > 1]


def char_ngrams(text: str, n: int = 4) -> list[str]:
    s = re.sub(r"\s+", " ", (text or "").lower())
    return [s[i:i + n] for i in range(max(0, len(s) - n + 1))]


@dataclass
class Trajectory:
    task_id: str
    domain: str
    goal: str
    steps: list[tuple[str, str]] = field(default_factory=list)  # (action, observation)
    success: bool = True

    @property
    def text(self) -> str:
        acts = " ".join(a for a, _ in self.steps)
        return f"{self.goal} {acts}"


@dataclass
class Guidance:
    text: str
    retrieved_ids: list[str] = field(default_factory=list)


class HybridIndex:
    """BM25 + TF-IDF(word+char) with RRF fusion, built once per domain."""

    def __init__(self, docs: list[Trajectory]):
        self.docs = docs
        self.doc_tokens = [tokenize(d.text) for d in docs]
        self.doc_tf = [Counter(t) for t in self.doc_tokens]
        self.avg_len = (sum(len(t) for t in self.doc_tokens) / len(docs)) if docs else 1.0
        df: Counter = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = max(len(docs), 1)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        # TF-IDF vectors over word tokens + char 4-grams of the goal
        self.vecs: list[dict[str, float]] = []
        raw = []
        cdf: Counter = Counter()
        for d in docs:
            feats = Counter(tokenize(d.goal)) + Counter(char_ngrams(d.goal))
            raw.append(feats)
            cdf.update(feats.keys())
        self.cidf = {t: math.log(1 + n / (1 + c)) for t, c in cdf.items()}
        for feats in raw:
            vec = {t: (1 + math.log(c)) * self.cidf.get(t, 0.0) for t, c in feats.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vecs.append({t: v / norm for t, v in vec.items()})

    def bm25(self, query: str) -> list[tuple[int, float]]:
        q = tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        k1, b = 1.5, 0.75
        for i, tf in enumerate(self.doc_tf):
            dl = len(self.doc_tokens[i]) or 1
            for t in q:
                if t in tf:
                    denom = tf[t] + k1 * (1 - b + b * dl / self.avg_len)
                    scores[i] += self.idf.get(t, 0.0) * tf[t] * (k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])

    def tfidf(self, query: str) -> list[tuple[int, float]]:
        feats = Counter(tokenize(query)) + Counter(char_ngrams(query))
        qvec = {t: (1 + math.log(c)) * self.cidf.get(t, 0.0) for t, c in feats.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scores = []
        for i, vec in enumerate(self.vecs):
            s = sum(qvec[t] * vec.get(t, 0.0) for t in qvec)
            if s > 0:
                scores.append((i, s))
        return sorted(scores, key=lambda x: -x[1])

    def search(self, query: str, top_n: int = 20) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion of BM25 and TF-IDF rankings."""
        fused: dict[int, float] = defaultdict(float)
        for ranking in (self.bm25(query), self.tfidf(query)):
            for rank, (i, _) in enumerate(ranking[:50]):
                fused[i] += 1.0 / (60 + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:top_n]


def generalize_action(action: str) -> str:
    """Strip instance numbers so the skeleton transfers (apple 3 -> apple)."""
    return re.sub(r"\s+\d+\b", "", action).strip()


def detect_loop(history: list[str]) -> str | None:
    if len(history) >= 4:
        last = [h.strip().lower() for h in history[-4:]]
        if len(set(last)) <= 2:
            return ("Warning: recent actions are repeating. Change strategy: "
                    "try a different location/candidate/query instead of "
                    "repeating the same action.")
    return None


class TrajectoryGuide:
    def __init__(self, top_k: int = 3, use_rerank: bool = True):
        self.top_k = top_k
        self.use_rerank = use_rerank
        self.indexes: dict[str, HybridIndex] = {}
        self.domain = "alfworld"
        self._cache: dict[str, Guidance] = {}

    # ---- starter-kit interface (duck-typed, tolerant) ----
    def prepare(self, trajectories=None, domain: str = "alfworld", **kw):
        self.domain = domain
        docs = [self._coerce(t, domain) for t in (trajectories or [])]
        docs = [d for d in docs if d]
        if docs:
            self.indexes[domain] = HybridIndex(docs)
        return self

    def reset(self, domain: str | None = None, **kw):
        if domain:
            self.domain = domain
        self._cache.clear()

    @staticmethod
    def _coerce(t, domain: str) -> Trajectory | None:
        if isinstance(t, Trajectory):
            return t
        if isinstance(t, dict):
            steps = []
            for s in t.get("steps", t.get("trajectory", [])):
                if isinstance(s, dict):
                    steps.append((str(s.get("action", "")), str(s.get("observation", ""))))
                elif isinstance(s, (list, tuple)) and len(s) >= 2:
                    steps.append((str(s[0]), str(s[1])))
            return Trajectory(
                task_id=str(t.get("task_id", t.get("id", ""))),
                domain=str(t.get("domain", domain)),
                goal=str(t.get("goal", t.get("instruction", t.get("task", "")))),
                steps=steps,
                success=bool(t.get("success", True)),
            )
        return None

    def _rerank(self, query: str, cands: list[tuple[int, float]],
                index: HybridIndex) -> list[tuple[int, float]]:
        if not self.use_rerank:
            return cands
        q_tokens = set(tokenize(query))
        q_verbs = q_tokens & ALL_VERBS
        scored = []
        for i, base in cands:
            doc = index.docs[i]
            d_tokens = set(tokenize(doc.text))
            verb_match = len(q_verbs & d_tokens) / max(len(q_verbs), 1)
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            quality = (0.15 if doc.success else -0.3) - 0.005 * len(doc.steps)
            scored.append((i, base * 10 + 0.6 * verb_match + 0.4 * overlap + quality))
        scored.sort(key=lambda x: -x[1])
        # MMR diversity: penalize near-duplicate goals among selected
        selected: list[tuple[int, float]] = []
        pool = scored[:]
        while pool and len(selected) < self.top_k:
            best, best_score = None, -1e9
            for i, s in pool:
                dup = 0.0
                gi = set(tokenize(index.docs[i].goal))
                for j, _ in selected:
                    gj = set(tokenize(index.docs[j].goal))
                    dup = max(dup, len(gi & gj) / max(len(gi | gj), 1))
                adj = s - 0.5 * dup
                if adj > best_score:
                    best, best_score = (i, s), adj
            selected.append(best)
            pool.remove(best)
        return selected

    def get_guidance(self, goal: str = "", observation: str = "",
                     available_actions=None, history=None, **kw) -> Guidance:
        goal = goal or kw.get("task", "") or kw.get("instruction", "")
        history = history or []
        hist_actions = [h.get("action", "") if isinstance(h, dict) else str(h) for h in history]
        domain = kw.get("domain", self.domain)
        index = self.indexes.get(domain) or next(iter(self.indexes.values()), None)

        parts: list[str] = []
        retrieved_ids: list[str] = []
        if index and index.docs:
            query = f"{goal} {observation[:200]}"
            cands = index.search(query, top_n=20)
            top = self._rerank(query, cands, index)[: self.top_k]
            for rank, (i, _) in enumerate(top):
                doc = index.docs[i]
                retrieved_ids.append(doc.task_id)
                skeleton = " -> ".join(generalize_action(a) for a, _ in doc.steps[:12] if a)
                parts.append(
                    f"Relevant past experience {rank + 1} (goal: {doc.goal}):\n"
                    f"Procedure skeleton: {skeleton}"
                )
        parts.append(PLAYBOOKS.get(domain, PLAYBOOKS["alfworld"]))
        parts.append(
            f"Current goal: {goal}. Adapt the procedure to THIS goal's objects, "
            "constraints and destination; do not copy example object numbers, "
            "locations, products or answers."
        )
        if hist_actions:
            parts.append(f"Actions already taken ({len(hist_actions)}): "
                         + "; ".join(hist_actions[-6:]))
        loop = detect_loop(hist_actions)
        if loop:
            parts.append(loop)
        if available_actions:
            parts.append("Prefer an action from the available actions that "
                         "advances the next unfinished procedure step.")
        return Guidance(text="\n\n".join(parts), retrieved_ids=retrieved_ids)


def create_algorithm(**kw) -> TrajectoryGuide:
    return TrajectoryGuide(**{k: v for k, v in kw.items() if k in ("top_k", "use_rerank")})
