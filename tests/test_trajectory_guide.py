import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "algorithms" / "methods"))
from trajectory_guide import (  # noqa: E402
    Trajectory, TrajectoryGuide, create_algorithm, detect_loop, generalize_action)

CORPUS = [
    Trajectory("t-heat", "alfworld", "heat some apple and put it in countertop",
               [("take apple 3 from countertop 3", "ok"), ("heat apple 3 with microwave 1", "ok"),
                ("move apple 3 to countertop 1", "ok")]),
    Trajectory("t-clean", "alfworld", "clean some plate and put it in cabinet",
               [("take plate 1 from countertop 1", "ok"), ("clean plate 1 with sinkbasin 1", "ok")]),
    Trajectory("t-cool", "alfworld", "cool some bottle and put it in fridge",
               [("take bottle 2 from fridge 1", "ok"), ("cool bottle 2 with fridge 1", "ok")]),
]


def guide():
    return create_algorithm().prepare(CORPUS, domain="alfworld")


def test_retrieves_matching_procedure_first():
    g = guide().get_guidance(goal="heat some tomato and put it in fridge")
    assert g.retrieved_ids[0] == "t-heat"
    assert "heat apple with microwave" in g.text  # skeleton, numbers stripped
    assert "tomato" in g.text  # adaptation warning names current goal


def test_clean_query_does_not_pick_heat():
    g = guide().get_guidance(goal="clean some mug and put it in cabinet")
    assert g.retrieved_ids[0] == "t-clean"


def test_generalize_strips_numbers():
    assert generalize_action("take apple 3 from countertop 3") == "take apple from countertop"


def test_loop_detection():
    assert detect_loop(["go to fridge 1"] * 4) is not None
    assert detect_loop(["a", "b", "c", "d"]) is None


def test_empty_corpus_still_returns_playbook():
    g = TrajectoryGuide().get_guidance(goal="buy shoes under 50 dollars", domain="webshop")
    assert g.retrieved_ids == [] and "constraint" in g.text.lower()


def test_dict_corpus_coercion_and_history():
    g = create_algorithm().prepare(
        [{"task_id": "x1", "goal": "search bridge entity answer",
          "steps": [{"action": "search[a]", "observation": "ok"}]}],
        domain="hotpotqa")
    out = g.get_guidance(goal="search bridge entity", history=[{"action": "search[a]"}] * 4,
                         domain="hotpotqa")
    assert out.retrieved_ids == ["x1"] and "repeating" in out.text
