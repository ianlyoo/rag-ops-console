import io
import json

from monitor.dashboard import paired


def test_same_case_linked_across_configs():
    data = [
        dict(id="x", config="baseline", answer="A"),
        dict(id="y", config="baseline", answer="B"),
        dict(id="x", config="rewrite", answer="C"),
    ]
    groups = paired(io.StringIO("\n".join(map(json.dumps, data))))
    assert groups["x"]["rewrite"]["answer"] == "C"
    assert groups["x"]["baseline"]["answer"] == "A"
