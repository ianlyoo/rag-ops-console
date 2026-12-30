from rag.vector_store import bm25, rank


def test_rank_ties_and_fusion():
    docs = {"x": "a small planet", "y": "a small moon", "z": "planet"}
    lexical = bm25("moon", docs)
    assert rank(lexical)[0] == "y"
    assert rank({"z": 0, "x": 0, "y": 0}) == ["x", "y", "z"]


def test_rare_term_and_length_normalisation():
    assert rank(bm25("Io", {"a": "Io moon of Jupiter", "b": "Io", "c": "Europa"})) == ["b", "a", "c"]
