"""Honest local eval: synthetic labeled corpus, retrieval metrics only.

This does NOT estimate the official hidden-test score (that needs the gated
5.6 GB dataset + fixed Qwen agent). It measures whether retrieval finds a
trajectory with the correct *procedure* for a held-out phrasing, comparing
BM25-only vs hybrid vs hybrid+rerank on identical data.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "algorithms" / "methods"))
from trajectory_guide import HybridIndex, Trajectory, TrajectoryGuide  # noqa: E402

# (domain, procedure, corpus goals, held-out query goals)
FAMILIES = [
    ("alfworld", "heat_place",
     ["heat some apple and put it in countertop", "heat some potato and put it in fridge",
      "heat some egg and put it in countertop", "heat some bread and put it in diningtable"],
     ["heat some tomato and put it in fridge", "heat some mug of coffee and put it in countertop"]),
    ("alfworld", "clean_place",
     ["clean some plate and put it in cabinet", "clean some bowl and put it in countertop",
      "clean some mug and put it in cabinet", "clean some spoon and put it in drawer"],
     ["clean some fork and put it in drawer", "clean some pan and put it in cabinet"]),
    ("alfworld", "cool_place",
     ["cool some apple and put it in countertop", "cool some bottle and put it in fridge",
      "cool some lettuce and put it in countertop", "cool some tomato and put it in fridge"],
     ["cool some potato and put it in countertop", "cool some egg and put it in fridge"]),
    ("alfworld", "examine",
     ["examine the book with the desklamp", "examine the cellphone with the desklamp",
      "examine the keychain with the desklamp", "examine the creditcard with the desklamp"],
     ["examine the watch with the desklamp", "examine the remotecontrol with the desklamp"]),
    ("webshop", "buy_constrained",
     ["buy running shoes size 10 color red under 80 dollars",
      "buy wireless headphones color black under 50 dollars",
      "buy cotton t-shirt size large color blue under 30 dollars",
      "buy waterproof jacket size medium under 120 dollars"],
     ["buy leather wallet color brown under 40 dollars",
      "buy yoga mat color purple under 25 dollars"]),
    ("webshop", "buy_specific",
     ["find a stainless steel water bottle 1 liter", "find organic green tea bags 100 count",
      "find a mechanical keyboard with backlight", "find noise cancelling earbuds with case"],
     ["find a ceramic coffee mug set of 4", "find a portable phone charger 20000mah"]),
    ("hotpotqa", "bridge_compare",
     ["which city is the birthplace of the author of the novel written by the director of film x",
      "what year was the company founded by the inventor of the telephone established",
      "which university did the composer of the symphony performed in vienna attend",
      "what is the capital of the country where the painter of the famous mural was born"],
     ["which team did the player who scored the winning goal in the final play for",
      "what language is spoken in the hometown of the singer of the award winning album"]),
    ("hotpotqa", "two_hop_fact",
     ["are the directors of the two films both from the same country",
      "which of the two authors was born earlier",
      "do the two companies have headquarters in the same city",
      "which of the two mountains is taller"],
     ["which of the two rivers is longer", "were the two scientists born in the same decade"]),
]

STEP_TEMPLATES = {
    "heat_place": ["go to countertop 1", "take {obj} 1 from countertop 1", "go to microwave 1",
                   "heat {obj} 1 with microwave 1", "go to fridge 1", "move {obj} 1 to fridge 1"],
    "clean_place": ["go to sinkbasin 1", "take {obj} 1 from countertop 1", "clean {obj} 1 with sinkbasin 1",
                    "go to cabinet 1", "move {obj} 1 to cabinet 1"],
    "cool_place": ["go to fridge 1", "open fridge 1", "take {obj} 1 from fridge 1",
                   "cool {obj} 1 with fridge 1", "move {obj} 1 to countertop 1"],
    "examine": ["go to desk 1", "take {obj} 1 from desk 1", "go to desklamp 1",
                "use desklamp 1", "examine {obj} 1 with desklamp 1"],
    "buy_constrained": ["search[product]", "click[item]", "check size option", "check color option",
                        "check price", "click[buy now]"],
    "buy_specific": ["search[product]", "click[item]", "read description", "verify attributes",
                     "click[buy now]"],
    "bridge_compare": ["search[first entity]", "lookup[bridge entity]", "search[bridge entity]",
                       "lookup[answer]", "finish[answer]"],
    "two_hop_fact": ["search[first entity]", "lookup[fact]", "search[second entity]",
                     "lookup[fact]", "finish[comparison]"],
}


def build():
    corpus, labels = [], {}
    for domain, proc, goals, _ in FAMILIES:
        for j, g in enumerate(goals):
            obj = g.split()[2] if domain == "alfworld" and len(g.split()) > 2 else "item"
            steps = [(a.format(obj=obj), "ok") for a in STEP_TEMPLATES[proc]]
            tid = f"{proc}-{j}"
            corpus.append(Trajectory(tid, domain, g, steps, success=True))
            labels[tid] = proc
    queries = []
    for domain, proc, _, qs in FAMILIES:
        for q in qs:
            queries.append((domain, proc, q))
    return corpus, labels, queries


def evaluate(mode: str):
    corpus, labels, queries = build()
    by_domain = {}
    for d in {c.domain for c in corpus}:
        by_domain[d] = [c for c in corpus if c.domain == d]
    hits1 = hits3 = mrr = 0.0
    for domain, proc, q in queries:
        docs = by_domain[domain]
        idx = HybridIndex(docs)
        if mode == "bm25":
            ranking = idx.bm25(q)
        elif mode == "hybrid":
            ranking = idx.search(q)
        else:  # hybrid+rerank via the real method
            guide = TrajectoryGuide(top_k=3, use_rerank=True).prepare(docs, domain=domain)
            g = guide.get_guidance(goal=q, domain=domain)
            ranking = [(next(i for i, d in enumerate(docs) if d.task_id == rid), 0)
                       for rid in g.retrieved_ids]
        ranked_procs = [labels[docs[i].task_id] for i, _ in ranking]
        if ranked_procs and ranked_procs[0] == proc:
            hits1 += 1
        if proc in ranked_procs[:3]:
            hits3 += 1
        for r, p in enumerate(ranked_procs):
            if p == proc:
                mrr += 1.0 / (r + 1)
                break
    n = len(queries)
    return {"mode": mode, "queries": n, "recall@1": round(hits1 / n, 4),
            "recall@3": round(hits3 / n, 4), "mrr": round(mrr / n, 4)}


if __name__ == "__main__":
    results = [evaluate(m) for m in ("bm25", "hybrid", "hybrid+rerank")]
    print(json.dumps({"corpus": len(build()[0]), "note":
          "synthetic procedure-retrieval proxy; NOT official hidden-test score",
          "results": results}, indent=2))
    Path("eval_results.json").write_text(json.dumps(results, indent=2))
