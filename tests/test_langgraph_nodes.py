from graph.nodes import Console


def test_rewrite_retrieves_once_and_answers_original():
    history = []

    def retrieve(query, docs, hybrid):
        history.append(query)
        return ["b", "a"] if query == "expanded" else ["a", "b"]

    outputs = iter(["NO", "expanded", "YES", "B"])

    def complete(prompt, *, binary):
        if "shortest" in prompt:
            assert "Where?" in prompt
        return next(outputs)

    result = Console(retrieve, complete)("Where?", {"a": "A", "b": "B"}, "rewrite")
    assert history == ["Where?", "expanded"]
    assert result["answer"] == "B"
    assert [item["stage"] for item in result["calls"]] == ["grade", "rewrite", "grade", "answer"]
    assert result["retrieved"] == ["b", "a"]


def test_failed_regrade_abstains():
    outputs = iter(["NO", "expanded", "NO"])
    app = Console(lambda *args: ["a", "b"], lambda *args, **kwargs: next(outputs))
    result = app("Where?", {"a": "A", "b": "B"}, "rewrite")
    assert result["answer"] == ""
    assert len(result["rounds"]) == 2


def test_abstention_and_grade_boundaries():
    def search(query, docs, config):
        return ["b", "a"]

    def complete(prompt, *, binary):
        return "NO" if binary else "UNKNOWN"

    app = Console(search, complete)
    for config, stage in (("grade", "grade"), ("baseline", "answer"), ("hybrid", "answer"), ("rerank", "answer")):
        row = app("Where?", {"a": "A", "b": "B"}, config)
        assert row["answer"] == ""
        assert row["review"] == "abstained"
        assert [c["stage"] for c in row["calls"]] == [stage]
        assert len(row["rounds"]) == 1
