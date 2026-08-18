#!/usr/bin/env python3

import asyncio
import gzip
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from typing import Any, TextIO

import click
from minima_llm import (
    MinimaLlmConfig,
    MinimaLlmFailure,
    MinimaLlmRequest,
    OpenAIMinimaLlm,
)
from umbrela.utils import common_utils


REQUIRED_ENVIRONMENT = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
)
UMBRELA_PROMPTS = {
    "bing": "prompts/qrel_fewshot_bing.txt",
}


@dataclass(frozen=True)
class JudgmentFailure:
    line_number: int
    query_id: str
    doc_id: str
    reason: str


def check_environment(environment: Mapping[str, str] = os.environ) -> None:
    if "CACHE_DIR" in environment:
        raise click.ClickException(
            "CACHE_DIR must not be set; it is derived from the input file and model."
        )

    missing = [
        name for name in REQUIRED_ENVIRONMENT if not environment.get(name, "").strip()
    ]
    if missing:
        raise click.ClickException(
            "Missing required environment variable(s): " + ", ".join(missing)
        )


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        raise click.ClickException(f"Cannot derive a filename slug from {value!r}.")
    return slug


def default_output_path(input_file: Path, model: str, prompt: str) -> Path:
    name = input_file.name
    for suffix in (".jsonl.gz", ".json.gz", ".jsonl", ".json"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            extension = suffix
            break
    else:
        stem = input_file.stem
        extension = "".join(input_file.suffixes)

    return input_file.with_name(
        f"{stem}-{slugify(model)}-{slugify(prompt)}{extension}"
    )


def default_cache_dir(input_file: Path, model: str) -> Path:
    name = input_file.name
    for suffix in (".jsonl.gz", ".json.gz", ".jsonl", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    return (
        input_file.parent / ".minima-cache" / f"{slugify(name)}-{slugify(model)}"
    ).resolve()


def load_prompt_template(prompt: str) -> str:
    prompt_path = UMBRELA_PROMPTS[prompt]
    return (
        files("umbrela")
        .joinpath(prompt_path)
        .read_text(encoding="utf-8")
        .strip()
    )


def load_minima_config() -> MinimaLlmConfig:
    config = MinimaLlmConfig.from_env()
    return replace(
        config,
        batch=replace(config.batch, max_failures=None),
    )


def open_input(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_batches(
    input_file: Path, batch_size: int
) -> Iterator[list[tuple[int, dict[str, Any]]]]:
    batch: list[tuple[int, dict[str, Any]]] = []
    with open_input(input_file) as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                query = record["query"]
                passage = record["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise click.ClickException(
                    f"Invalid input record on line {line_number}: {error}"
                ) from error

            if not isinstance(query, str) or not isinstance(passage, str):
                raise click.ClickException(
                    f"Invalid input record on line {line_number}: "
                    "query and text must be strings"
                )

            batch.append((line_number, record))
            if len(batch) == batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


async def run_judgments(
    input_file: Path,
    output_file: Path,
    prompt: str,
    batch_size: int,
) -> tuple[int, list[JudgmentFailure]]:
    prompt_template = load_prompt_template(prompt)
    config = load_minima_config()
    backend = OpenAIMinimaLlm(config)
    temporary_output = output_file.with_name(f".{output_file.name}.tmp")
    completed = 0
    failures: list[JudgmentFailure] = []

    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(temporary_output, "wt", encoding="utf-8") as output:
            for batch in read_batches(input_file, batch_size):
                rendered_prompts = common_utils.generate_prompts(
                    [
                        (record["query"], record["text"])
                        for _, record in batch
                    ],
                    "",
                    prompt_template,
                )
                requests = []
                for (line_number, _), rendered_prompt in zip(
                    batch, rendered_prompts, strict=True
                ):
                    requests.append(
                        MinimaLlmRequest(
                            request_id=str(line_number),
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a helpful assistant.",
                                },
                                {"role": "user", "content": rendered_prompt},
                            ],
                            temperature=0.0,
                        )
                    )

                results = await backend.run_batched(requests)
                results_by_id = {result.request_id: result for result in results}

                for line_number, record in batch:
                    result = results_by_id.get(str(line_number))
                    if result is None:
                        failures.append(
                            JudgmentFailure(
                                line_number=line_number,
                                query_id=str(record.get("query_id", "")),
                                doc_id=str(record.get("doc_id", "")),
                                reason="minima-llm returned no result",
                            )
                        )
                        continue
                    if isinstance(result, MinimaLlmFailure):
                        failures.append(
                            JudgmentFailure(
                                line_number=line_number,
                                query_id=str(record.get("query_id", "")),
                                doc_id=str(record.get("doc_id", "")),
                                reason=f"{result.error_type}: {result.message}",
                            )
                        )
                        continue

                    output_record = dict(record)
                    output_record["prompt"] = prompt
                    output_record["model"] = config.model
                    output_record["judgment"] = result.text
                    output.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                    completed += 1
                output.flush()

        temporary_output.replace(output_file)
        return completed, failures
    except BaseException:
        temporary_output.unlink(missing_ok=True)
        raise
    finally:
        await backend.aclose()


@click.command()
@click.argument(
    "input_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--prompt",
    required=True,
    type=click.Choice(sorted(UMBRELA_PROMPTS), case_sensitive=False),
    help="Umbrela prompt template.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=1_000,
    show_default=True,
    help="Number of requests passed to minima-llm at a time.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def main(input_file: Path, prompt: str, batch_size: int, overwrite: bool) -> None:
    """Generate LLM judgments for every JSONL record in INPUT_FILE."""
    check_environment()
    os.environ["CACHE_DIR"] = str(
        default_cache_dir(input_file, os.environ["OPENAI_MODEL"])
    )
    output_file = default_output_path(
        input_file,
        os.environ["OPENAI_MODEL"],
        prompt,
    )
    if output_file.exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {output_file}. Use --overwrite to replace it."
        )

    try:
        completed, failures = asyncio.run(
            run_judgments(input_file, output_file, prompt, batch_size)
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error

    click.echo(f"Wrote {completed} judgments to {output_file}")
    if failures:
        click.echo(f"{len(failures)} judgments failed:", err=True)
        for failure in failures:
            click.echo(
                f"  line {failure.line_number} "
                f"(query_id={failure.query_id}, doc_id={failure.doc_id}): "
                f"{failure.reason}",
                err=True,
            )


if __name__ == "__main__":
    main()
