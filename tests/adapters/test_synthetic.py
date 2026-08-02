"""The synthetic corpus, the scripted model, and the evaluation suite.

These fixtures are the substrate for every other test and for the offline
evaluation gate, so a defect here would silently invalidate the numbers the
project reports about itself.
"""

from __future__ import annotations

from helioslite.adapters.synthetic import (
    DEMO_FILES,
    ScriptedModel,
    SyntheticRepositoryReader,
    eval_suite,
)
from helioslite.domain.agent import Message, Role


class TestDemoCorpus:
    def test_the_corpus_is_not_empty(self) -> None:
        assert len(DEMO_FILES) == 5

    def test_every_file_has_a_path_and_content(self) -> None:
        assert all(f.path and f.content.strip() for f in DEMO_FILES)

    def test_paths_are_unique(self) -> None:
        # Duplicate paths would make citations ambiguous — two different files
        # claiming the same location.
        assert len({f.path for f in DEMO_FILES}) == len(DEMO_FILES)

    def test_the_corpus_spans_more_than_one_language(self) -> None:
        # A single-language corpus would never exercise the language detection
        # or the markdown-vs-code chunking split.
        assert len({f.path.rsplit(".", 1)[-1] for f in DEMO_FILES}) > 1


class TestRepositoryReader:
    async def test_yields_every_file(self, reader: SyntheticRepositoryReader) -> None:
        files = [f async for f in reader.files()]
        assert len(files) == len(DEMO_FILES)

    async def test_files_carry_the_repository_and_revision(self, reader) -> None:
        files = [f async for f in reader.files()]
        assert all(f.repository == "example-service" for f in files)
        assert all(f.revision for f in files)

    async def test_is_replayable(self, reader) -> None:
        # A one-shot generator would make the second index of a run silently
        # empty, which is exactly how a reindex bug hides.
        first = [f.path async for f in reader.files()]
        second = [f.path async for f in reader.files()]
        assert first == second

    async def test_read_fetches_one_file_by_path(self, reader) -> None:
        assert (await reader.read("src/auth.py")).path == "src/auth.py"

    async def test_read_returns_none_for_an_unknown_path(self, reader) -> None:
        # The agent guesses paths; a None is a recoverable miss, a KeyError is
        # an aborted run.
        assert await reader.read("no/such/file.py") is None


class TestScriptedModel:
    async def test_the_first_turn_searches(self) -> None:
        # Answering before looking is the behaviour the whole product exists to
        # prevent; the scripted model must model the good habit.
        model = ScriptedModel()
        response = await model.decide([Message(role=Role.USER, content="How long is a token valid?")], [])
        assert response.tool == "search_code"

    async def test_counts_its_calls(self) -> None:
        model = ScriptedModel()
        await model.decide([Message(role=Role.USER, content="q")], [])
        await model.decide([Message(role=Role.USER, content="q")], [])
        assert model.calls == 2

    async def test_reports_token_usage(self) -> None:
        model = ScriptedModel()
        response = await model.decide([Message(role=Role.USER, content="a question")], [])
        assert response.prompt_tokens > 0

    async def test_gives_up_when_observations_are_useless(self) -> None:
        model = ScriptedModel()
        response = await model.decide(
            [
                Message(role=Role.USER, content="How long is a token valid?"),
                Message(role=Role.OBSERVATION, content="No matching code found."),
            ],
            [],
        )
        assert response.answer
        assert response.tool is None

    async def test_has_a_stable_name(self) -> None:
        # Answers are attributed to a model name; if it drifts, quality
        # regressions become unattributable.
        assert ScriptedModel().name == "scripted"

    async def test_hallucination_mode_makes_an_unsupported_claim(self) -> None:
        # This mode exists to prove the verifier actually catches fabrication
        # rather than waving everything through.
        model = ScriptedModel(hallucinate=True)
        response = await model.decide(
            [
                Message(role=Role.USER, content="How does auth work?"),
                Message(role=Role.OBSERVATION, content="src/auth.py:1-3\n1| def f():\n2|     pass\n3| \n"),
            ],
            [],
        )
        assert "DynamoDB" in (response.answer or "")

    async def test_the_verifier_refuses_a_hallucinated_answer(
        self, retriever, events, repository, indexing, reader
    ) -> None:
        # The end-to-end proof: a model that fabricates must not be able to
        # produce a grounded=True answer, no matter how fluent it is.
        from helioslite.app.dto import IndexRequest
        from helioslite.app.service import KnowledgeService

        await indexing.index(reader, IndexRequest(repository="example-service"))
        service = KnowledgeService(
            retriever=retriever,
            indexing=indexing,
            model=ScriptedModel(hallucinate=True),
            events=events,
        )
        result = await service.ask("How long is an issued token valid for?")
        assert result.grounded is False
        assert result.refused is True


class TestEvalSuite:
    def test_the_suite_has_cases(self) -> None:
        assert len(eval_suite()) == 10

    def test_case_ids_are_unique(self) -> None:
        # Duplicate ids make per-case regressions impossible to attribute.
        cases = eval_suite()
        assert len({case.id for case in cases}) == len(cases)

    def test_every_case_has_a_question(self) -> None:
        assert all(case.question.strip() for case in eval_suite())

    def test_the_suite_includes_a_refusal_case(self) -> None:
        # A suite of only answerable questions cannot detect a model that has
        # learned to always answer.
        assert any(case.should_refuse for case in eval_suite())

    def test_answerable_cases_name_relevant_paths(self) -> None:
        for case in eval_suite():
            if not case.should_refuse:
                assert case.relevant_paths

    def test_gold_paths_exist_in_the_corpus(self) -> None:
        # A gold path with a typo silently caps recall below 1.0 forever and
        # looks like a retriever bug.
        corpus = {f.path for f in DEMO_FILES}
        for case in eval_suite():
            assert set(case.relevant_paths) <= corpus, case.id

    def test_the_suite_is_deterministic(self) -> None:
        assert [c.id for c in eval_suite()] == [c.id for c in eval_suite()]
