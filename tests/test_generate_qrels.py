import gzip
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

import generate_qrels
from generate_qrels import (
    ParsedJudgment,
    default_output_path,
    format_qrel_line,
    generate_qrels as generate_qrels_fn,
    main,
    parse_judgment_record,
    read_judgment_records,
    write_qrels,
)


def write_jsonl(path: Path, records: list[dict], gzip_compressed: bool = False) -> None:
    if gzip_compressed:
        with gzip.open(path, "wt", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")
    else:
        with path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")


class TestDefaultOutputPath:
    @pytest.mark.parametrize(
        ("input_name", "expected_name"),
        [
            ("batch-model-prompt.jsonl.gz", "batch-model-prompt.qrels"),
            ("batch-model-prompt.json.gz", "batch-model-prompt.qrels"),
            ("batch-model-prompt.jsonl", "batch-model-prompt.qrels"),
            ("batch-model-prompt.json", "batch-model-prompt.qrels"),
            ("batch-model-prompt", "batch-model-prompt.qrels"),
        ],
    )
    def test_strips_known_suffixes(self, tmp_path, input_name, expected_name):
        result = default_output_path(tmp_path / input_name)
        assert result == tmp_path / expected_name


class TestReadJudgmentRecords:
    def test_reads_plain_jsonl(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [{"query_id": "1", "doc_id": "a", "judgment": "0"}],
        )

        records = list(read_judgment_records(input_file))

        assert len(records) == 1
        line_number, record = records[0]
        assert line_number == 1
        assert record["query_id"] == "1"

    def test_reads_gzipped_jsonl(self, tmp_path):
        input_file = tmp_path / "input.jsonl.gz"
        write_jsonl(
            input_file,
            [{"query_id": "1", "doc_id": "a", "judgment": "0"}],
            gzip_compressed=True,
        )

        records = list(read_judgment_records(input_file))

        assert len(records) == 1

    def test_skips_blank_lines(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        input_file.write_text(
            '{"query_id": "1", "doc_id": "a", "judgment": "0"}\n\n'
            '{"query_id": "1", "doc_id": "b", "judgment": "1"}\n',
            encoding="utf-8",
        )

        records = list(read_judgment_records(input_file))

        assert len(records) == 2

    def test_raises_on_invalid_json(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        input_file.write_text("not json\n", encoding="utf-8")

        with pytest.raises(Exception, match="Invalid input record on line 1"):
            list(read_judgment_records(input_file))


class TestParseJudgmentRecord:
    def test_parses_umbrela_json_style_judgment(self):
        record = {
            "query_id": "q1",
            "doc_id": "d1",
            "query": "some query",
            "text": "some passage",
            "judgment": '{"O": 3}',
        }

        judgment = parse_judgment_record(1, record)

        assert judgment == ParsedJudgment(
            query_id="q1", doc_id="d1", relevance=3, valid=True
        )

    @pytest.mark.parametrize(
        "judgment_text",
        [
            '{"overall_score": 2}',
            '{"overall": 2}',
            '{"final_score": 2}',
            '{"score": 2}',
        ],
    )
    def test_parses_various_umbrela_json_keys(self, judgment_text):
        record = {
            "query_id": "q1",
            "doc_id": "d1",
            "query": "q",
            "text": "p",
            "judgment": judgment_text,
        }

        judgment = parse_judgment_record(1, record)

        assert judgment.relevance == 2
        assert judgment.valid is True

    def test_marks_unparseable_judgment_as_invalid_with_zero_relevance(self, capsys):
        record = {
            "query_id": "q1",
            "doc_id": "d1",
            "query": "q",
            "text": "p",
            "judgment": "not a recognizable score",
        }

        judgment = parse_judgment_record(1, record)

        assert judgment.relevance == 0
        assert judgment.valid is False

    @pytest.mark.parametrize(
        "missing_field", ["query_id", "doc_id", "judgment"]
    )
    def test_raises_on_missing_required_field(self, missing_field):
        record = {
            "query_id": "q1",
            "doc_id": "d1",
            "judgment": '{"O": 1}',
        }
        del record[missing_field]

        with pytest.raises(Exception, match=f"missing required field '{missing_field}'"):
            parse_judgment_record(1, record)

    def test_coerces_non_string_ids_to_strings(self):
        record = {
            "query_id": 42,
            "doc_id": 7,
            "query": "q",
            "text": "p",
            "judgment": '{"O": 1}',
        }

        judgment = parse_judgment_record(1, record)

        assert judgment.query_id == "42"
        assert judgment.doc_id == "7"


class TestFormatQrelLine:
    def test_formats_trec_style_line(self):
        judgment = ParsedJudgment(
            query_id="q1", doc_id="d1", relevance=2, valid=True
        )

        assert format_qrel_line(judgment) == "q1 0 d1 2"


class TestGenerateQrels:
    def test_generates_qrels_and_counts_invalid(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [
                {
                    "query_id": "q1",
                    "doc_id": "d1",
                    "query": "q",
                    "text": "p",
                    "judgment": '{"O": 3}',
                },
                {
                    "query_id": "q1",
                    "doc_id": "d2",
                    "query": "q",
                    "text": "p",
                    "judgment": "garbage",
                },
            ],
        )

        judgments, invalid_count = generate_qrels_fn(input_file)

        assert len(judgments) == 2
        assert invalid_count == 1
        assert judgments[0].relevance == 3
        assert judgments[1].relevance == 0


class TestWriteQrels:
    def test_writes_one_line_per_judgment(self, tmp_path):
        judgments = [
            ParsedJudgment(query_id="q1", doc_id="d1", relevance=3, valid=True),
            ParsedJudgment(query_id="q1", doc_id="d2", relevance=0, valid=True),
        ]
        output_file = tmp_path / "out.qrels"

        write_qrels(judgments, output_file)

        lines = output_file.read_text(encoding="utf-8").splitlines()
        assert lines == ["q1 0 d1 3", "q1 0 d2 0"]

    def test_creates_parent_directories(self, tmp_path):
        judgments = [
            ParsedJudgment(query_id="q1", doc_id="d1", relevance=1, valid=True)
        ]
        output_file = tmp_path / "nested" / "dir" / "out.qrels"

        write_qrels(judgments, output_file)

        assert output_file.exists()


class TestMainCli:
    def test_generates_qrels_file_at_default_path(self, tmp_path):
        input_file = tmp_path / "batch-model-prompt.jsonl"
        write_jsonl(
            input_file,
            [
                {
                    "query_id": "q1",
                    "doc_id": "d1",
                    "query": "q",
                    "text": "p",
                    "judgment": '{"O": 3}',
                }
            ],
        )

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file)])

        assert result.exit_code == 0, result.output
        output_file = tmp_path / "batch-model-prompt.qrels"
        assert output_file.exists()
        assert output_file.read_text(encoding="utf-8").strip() == "q1 0 d1 3"

    def test_respects_custom_output_path(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [
                {
                    "query_id": "q1",
                    "doc_id": "d1",
                    "query": "q",
                    "text": "p",
                    "judgment": '{"O": 1}',
                }
            ],
        )
        output_file = tmp_path / "custom.qrels"

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file), "--output", str(output_file)])

        assert result.exit_code == 0, result.output
        assert output_file.exists()

    def test_fails_when_output_exists_without_overwrite(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [{"query_id": "q1", "doc_id": "d1", "judgment": '{"O": 1}'}],
        )
        output_file = tmp_path / "input.qrels"
        output_file.write_text("existing", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file)])

        assert result.exit_code != 0
        assert "already exists" in result.output

    def test_overwrite_flag_replaces_existing_output(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [{"query_id": "q1", "doc_id": "d1", "judgment": '{"O": 2}'}],
        )
        output_file = tmp_path / "input.qrels"
        output_file.write_text("existing", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            main, [str(input_file), "--output", str(output_file), "--overwrite"]
        )

        assert result.exit_code == 0, result.output
        assert output_file.read_text(encoding="utf-8").strip() == "q1 0 d1 2"

    def test_reports_invalid_judgment_count_on_stderr(self, tmp_path):
        input_file = tmp_path / "input.jsonl"
        write_jsonl(
            input_file,
            [{"query_id": "q1", "doc_id": "d1", "judgment": "not parseable"}],
        )

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file)])

        assert result.exit_code == 0, result.output
        assert "1 judgment(s) could not be parsed" in result.output
