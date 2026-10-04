from pathlib import Path

from remove_known_items import (
    load_known_items,
    load_known_items_from_file,
    parse_qrels_line,
    remove_known_items_from_qrels,
    remove_known_items_from_run,
    write_lines,
)


class TestParseQrelsLine:
    def test_parses_trec_style_line(self):
        assert parse_qrels_line("q1 0 d1 2") == ("q1", "d1", 2)

    def test_returns_none_for_short_line(self):
        assert parse_qrels_line("q1 0 d1") is None


class TestLoadKnownItems:
    def test_collects_docs_with_positive_relevance(self):
        lines = ["q1 0 d1 1", "q1 0 d2 0", "q2 0 d3 1"]

        known_items = load_known_items(lines)

        assert known_items == {"q1": {"d1"}, "q2": {"d3"}}

    def test_ignores_zero_relevance_docs(self):
        lines = ["q1 0 d1 0", "q1 0 d2 0"]

        known_items = load_known_items(lines)

        assert known_items == {}

    def test_supports_multiple_known_items_per_query(self):
        lines = ["q1 0 d1 1", "q1 0 d2 1"]

        known_items = load_known_items(lines)

        assert known_items == {"q1": {"d1", "d2"}}

    def test_ignores_blank_and_malformed_lines(self):
        lines = ["", "q1 0 d1", "q1 0 d2 1"]

        known_items = load_known_items(lines)

        assert known_items == {"q1": {"d2"}}

    def test_load_known_items_from_file(self, tmp_path):
        qrels_file = tmp_path / "original.qrels"
        qrels_file.write_text("q1 0 d1 1\nq1 0 d2 0\n", encoding="utf-8")

        known_items = load_known_items_from_file(qrels_file)

        assert known_items == {"q1": {"d1"}}


class TestRemoveKnownItemsFromQrels:
    def test_removes_known_item_lines(self):
        qrels_lines = ["q1 0 d1 0", "q1 0 d2 0", "q1 0 d3 0"]
        known_items = {"q1": {"d2"}}

        result = remove_known_items_from_qrels(qrels_lines, known_items)

        assert result == ["q1 0 d1 0", "q1 0 d3 0"]

    def test_keeps_lines_for_queries_without_known_items(self):
        qrels_lines = ["q1 0 d1 0", "q2 0 d2 0"]
        known_items = {"q1": {"d1"}}

        result = remove_known_items_from_qrels(qrels_lines, known_items)

        assert result == ["q2 0 d2 0"]

    def test_no_op_when_no_known_items_match(self):
        qrels_lines = ["q1 0 d1 0", "q1 0 d2 0"]
        known_items = {"q1": {"d999"}}

        result = remove_known_items_from_qrels(qrels_lines, known_items)

        assert result == ["q1 0 d1 0", "q1 0 d2 0"]

    def test_removes_known_items_independently_per_query(self):
        qrels_lines = ["q1 0 d1 0", "q2 0 d1 0"]
        known_items = {"q1": {"d1"}}

        result = remove_known_items_from_qrels(qrels_lines, known_items)

        assert result == ["q2 0 d1 0"]


class TestRemoveKnownItemsFromRun:
    def test_removes_known_item_and_recomputes_ranks(self):
        run_lines = [
            "q1 Q0 d1 1 3.0 my_run",
            "q1 Q0 d2 2 2.0 my_run",
            "q1 Q0 d3 3 1.0 my_run",
        ]
        known_items = {"q1": {"d2"}}

        result = remove_known_items_from_run(run_lines, known_items)

        assert result == [
            "q1 Q0 d1 1 3.0 my_run",
            "q1 Q0 d3 2 1.0 my_run",
        ]

    def test_keeps_run_unaffected_when_known_item_absent(self):
        run_lines = ["q1 Q0 d1 1 3.0 my_run", "q1 Q0 d2 2 2.0 my_run"]
        known_items = {"q1": {"d999"}}

        result = remove_known_items_from_run(run_lines, known_items)

        assert result == run_lines

    def test_handles_multiple_queries_independently(self):
        run_lines = [
            "q1 Q0 d1 1 3.0 my_run",
            "q1 Q0 d2 2 2.0 my_run",
            "q2 Q0 d1 1 3.0 my_run",
            "q2 Q0 d3 2 2.0 my_run",
        ]
        known_items = {"q1": {"d1"}, "q2": {"d3"}}

        result = remove_known_items_from_run(run_lines, known_items)

        assert result == [
            "q1 Q0 d2 1 2.0 my_run",
            "q2 Q0 d1 1 3.0 my_run",
        ]

    def test_removes_entire_topic_when_only_document_is_known_item(self):
        run_lines = ["q1 Q0 d1 1 3.0 my_run"]
        known_items = {"q1": {"d1"}}

        result = remove_known_items_from_run(run_lines, known_items)

        assert result == []

    def test_skips_blank_and_malformed_lines(self):
        run_lines = ["", "q1 Q0 d1 1 3.0", "q1 Q0 d2 2 2.0 my_run"]
        known_items = {}

        result = remove_known_items_from_run(run_lines, known_items)

        assert result == ["q1 Q0 d2 1 2.0 my_run"]


class TestWriteLines:
    def test_writes_one_line_per_entry(self, tmp_path):
        output_file = tmp_path / "out.qrels"

        write_lines(["q1 0 d1 0", "q1 0 d2 0"], output_file)

        assert output_file.read_text(encoding="utf-8").splitlines() == [
            "q1 0 d1 0",
            "q1 0 d2 0",
        ]

    def test_creates_parent_directories(self, tmp_path):
        output_file = tmp_path / "nested" / "dir" / "out.run"

        write_lines(["q1 Q0 d1 1 3.0 my_run"], output_file)

        assert output_file.exists()


class TestEndToEnd:
    """Shows the known item is removed consistently from both a qrels file and a run."""

    def test_known_item_removed_from_both_qrels_and_run(self):
        original_qrels_lines = ["q1 0 known_doc 1", "q1 0 other_doc 0"]
        known_items = load_known_items(original_qrels_lines)

        judge_qrels_lines = ["q1 0 known_doc 3", "q1 0 other_doc 1"]
        filtered_qrels = remove_known_items_from_qrels(judge_qrels_lines, known_items)
        assert filtered_qrels == ["q1 0 other_doc 1"]

        run_lines = [
            "q1 Q0 known_doc 1 5.0 my_run",
            "q1 Q0 other_doc 2 4.0 my_run",
        ]
        filtered_run = remove_known_items_from_run(run_lines, known_items)
        assert filtered_run == ["q1 Q0 other_doc 1 4.0 my_run"]
