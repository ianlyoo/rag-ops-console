from typing import TypedDict


class GraphState(TypedDict, total=False):
    question: str
    docs: dict[str, str]
    config: str
    rewritten: str
    retrieved: list[str]
    rounds: list[list[str]]
    calls: list[dict[str, str]]
    sufficient: bool
    answer: str
    review: str
