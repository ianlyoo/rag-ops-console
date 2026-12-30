"""The graph sees a question and ten anonymous candidates. Gold lives in the evaluator."""

from langgraph.graph import END, START, StateGraph

from graph.state import GraphState

CONFIGS = ("baseline", "grade", "rewrite", "hybrid", "rerank")


def evidence(s):
    return "\n\n".join(s["docs"][i] for i in s["retrieved"])


class Console:
    def __init__(self, retrieve, complete):
        self.search = retrieve
        self.complete = complete
        graph = StateGraph(GraphState)
        for node in (self.retrieve, self.grade, self.rewrite, self.generate, self.human_review):
            graph.add_node(node)
        graph.add_edge(START, "retrieve")
        graph.add_conditional_edges(
            "retrieve", lambda s: "grade" if s["config"] in ("grade", "rewrite") else "generate", ["grade", "generate"]
        )
        graph.add_conditional_edges("grade", self.route, ["rewrite", "generate", "human_review"])
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("generate", "human_review")
        graph.add_edge("human_review", END)
        self.app = graph.compile()

    def __call__(self, question, docs, config):
        if config not in CONFIGS:
            raise ValueError(config)
        result = self.app.invoke(dict(question=question, docs=docs, config=config, rounds=[], calls=[], answer=""))
        return {k: result[k] for k in ("answer", "retrieved", "rounds", "calls", "review")}

    def retrieve(self, s: GraphState):
        ranked = self.search(s.get("rewritten", s["question"]), s["docs"], s["config"])
        return {"retrieved": ranked, "rounds": [*s["rounds"], ranked]}

    def ask(self, s, stage, prompt):
        raw = self.complete(prompt, binary=stage == "grade")
        return raw.strip(), [*s["calls"], dict(stage=stage, output=raw)]

    def grade(self, s: GraphState):
        prompt = (
            "Can the question be answered using only these passages? Check the specific entities and relation. "
            "A related topic alone is insufficient. Reply YES or NO.\n\n"
            f"Passages:\n{evidence(s)}\n\nQuestion: {s['question']}"
        )
        decision, calls = self.ask(s, "grade", prompt)
        if decision not in ("YES", "NO"):
            raise ValueError(decision)
        return dict(sufficient=decision == "YES", calls=calls)

    @staticmethod
    def route(s):
        if s["sufficient"]:
            return "generate"
        return "rewrite" if s["config"] == "rewrite" and "rewritten" not in s else "human_review"

    def rewrite(self, s: GraphState):
        prompt = (
            "Write a short alternative search query to find missing evidence. Use specific names "
            "from the question or a useful bridge entity from these passages. Return only the query.\n\n"
            f"Passages:\n{evidence(s)}\n\nQuestion: {s['question']}"
        )
        query, calls = self.ask(s, "rewrite", prompt)
        return dict(rewritten=query, calls=calls)

    def generate(self, s: GraphState):
        prompt = (
            "Answer the question using only the two passages. Give the shortest exact answer span "
            "from the text, without commentary. For a yes-or-no question only, respond yes or no. If there is insufficient evidence, output UNKNOWN.\n\n"
            f"Passages:\n{evidence(s)}\n\nQuestion: {s['question']}"
        )
        answer, calls = self.ask(s, "answer", prompt)
        return dict(answer="" if answer.upper().strip(" .!") == "UNKNOWN" else answer, calls=calls)

    @staticmethod
    def human_review(s: GraphState):
        if not s["answer"]:
            return {"review": "abstained"}
        present = s["answer"].casefold() in evidence(s).casefold()
        return {"review": "extractive" if present else "needs_review"}
