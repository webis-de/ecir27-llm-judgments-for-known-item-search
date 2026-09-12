#!/usr/bin/env python3

import asyncio
import gzip
import json
import os
import random
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from string import Formatter
from typing import Any, TextIO

import click
import yaml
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


@dataclass(frozen=True)
class PromptDefinition:
    name: str
    system_message: str
    template: str
    requires_target_item: bool = False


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


def default_output_path(
    input_file: Path,
    model: str,
    prompt: str,
    dry_run: int | None = None,
) -> Path:
    name = input_file.name
    for suffix in (".jsonl.gz", ".json.gz", ".jsonl", ".json"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            extension = suffix
            break
    else:
        stem = input_file.stem
        extension = "".join(input_file.suffixes)

    dry_run_suffix = f"-dry-run-{dry_run}" if dry_run is not None else ""
    return input_file.with_name(
        f"{stem}-{slugify(model)}-{slugify(prompt)}{dry_run_suffix}{extension}"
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


def load_prompt(prompt: str) -> PromptDefinition:
    builtin_name = prompt.lower()
    if builtin_name in UMBRELA_PROMPTS:
        template = (
            files("umbrela")
            .joinpath(UMBRELA_PROMPTS[builtin_name])
            .read_text(encoding="utf-8")
            .strip()
        )
        return PromptDefinition(
            name=builtin_name,
            system_message="You are a helpful assistant.",
            template=template,
        )

    prompt_path = Path(prompt)
    if not prompt_path.is_file():
        raise click.ClickException(
            f"Prompt must be a built-in name or an existing YAML file: {prompt}"
        )

    try:
        data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise click.ClickException(
            f"Invalid prompt YAML in {prompt_path}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise click.ClickException(
            f"Prompt YAML in {prompt_path} must contain a mapping."
        )

    template = data.get("prefix_user")
    system_message = data.get("system_message", "")
    if not isinstance(template, str):
        raise click.ClickException(
            f"Prompt YAML in {prompt_path} must define prefix_user as a string."
        )
    if not isinstance(system_message, str):
        raise click.ClickException(
            f"Prompt YAML in {prompt_path} must define system_message as a string."
        )

    try:
        placeholders = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }
    except ValueError as error:
        raise click.ClickException(
            f"Invalid prefix_user format in {prompt_path}: {error}"
        ) from error

    supported = {"examples", "query", "passage", "target_item"}
    required = {"query", "passage"}
    missing = required - placeholders
    unknown = placeholders - supported
    if missing:
        raise click.ClickException(
            f"Prompt YAML in {prompt_path} is missing placeholders: "
            + ", ".join(f"{{{name}}}" for name in sorted(missing))
        )
    if unknown:
        raise click.ClickException(
            f"Prompt YAML in {prompt_path} has unsupported placeholders: "
            + ", ".join(f"{{{name}}}" for name in sorted(unknown))
        )

    return PromptDefinition(
        name=slugify(prompt_path.stem),
        system_message=system_message,
        template=template.strip(),
        requires_target_item="target_item" in placeholders,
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


def read_records(input_file: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with open_input(input_file) as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                query = record["query"]
                passage = record["text"][:4000]
                record["text"] = passage
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise click.ClickException(
                    f"Invalid input record on line {line_number}: {error}"
                ) from error

            if not isinstance(query, str) or not isinstance(passage, str):
                raise click.ClickException(
                    f"Invalid input record on line {line_number}: "
                    "query and text must be strings"
                )

            yield line_number, record


def sample_records(
    records: Iterator[tuple[int, dict[str, Any]]],
    sample_size: int,
) -> list[tuple[int, dict[str, Any]]]:
    random_generator = random.Random(0)
    sample: list[tuple[int, dict[str, Any]]] = []
    record_count = 0

    for record_count, record in enumerate(records, start=1):
        if record_count <= sample_size:
            sample.append(record)
            continue

        replacement = random_generator.randrange(record_count)
        if replacement < sample_size:
            sample[replacement] = record

    if record_count < sample_size:
        raise click.ClickException(
            f"Cannot sample {sample_size} records from an input containing "
            f"{record_count} records."
        )

    return sorted(sample, key=lambda item: item[0])


def read_batches(
    input_file: Path,
    batch_size: int,
    sample_size: int | None = None,
) -> Iterator[list[tuple[int, dict[str, Any]]]]:
    records: Iterator[tuple[int, dict[str, Any]]]
    records = read_records(input_file)
    if sample_size is not None:
        records = iter(sample_records(records, sample_size))

    batch: list[tuple[int, dict[str, Any]]] = []
    for record in records:
        batch.append(record)
        if len(batch) == batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


async def run_judgments(
    input_file: Path,
    output_file: Path,
    prompt: PromptDefinition,
    batch_size: int,
    sample_size: int | None = None,
) -> tuple[int, list[JudgmentFailure]]:
    config = load_minima_config()
    backend = OpenAIMinimaLlm(config)
    temporary_output = output_file.with_name(f".{output_file.name}.tmp")
    completed = 0
    failures: list[JudgmentFailure] = []

    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(temporary_output, "wt", encoding="utf-8") as output:
            for batch in read_batches(input_file, batch_size, sample_size):
                rendered_prompts = []
                for line_number, record in batch:
                    target_item = record.get("target_item")
                    if prompt.requires_target_item and (
                        not isinstance(target_item, str) or not target_item.strip()
                    ):
                        click.secho(
                            f"Warning: Input record on line {line_number} must contain a "
                            "non-empty target_item string for this prompt. Skipping.",
                            fg="yellow",
                            err=True,
                        )
                        continue

                    rendered_prompts.append(
                        prompt.template.format(
                            examples="",
                            query=record["query"],
                            passage=record["text"],
                            target_item=target_item or "",
                        )
                    )
                requests = []
                for (line_number, _), rendered_prompt in zip(
                    batch, rendered_prompts, strict=True
                ):
                    messages = []
                    if prompt.system_message:
                        messages.append(
                            {
                                "role": "system",
                                "content": prompt.system_message,
                            }
                        )
                    messages.append({"role": "user", "content": rendered_prompt})
                    requests.append(
                        MinimaLlmRequest(
                            request_id=str(line_number),
                            messages=messages,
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
                    output_record["prompt"] = prompt.name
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
    type=str,
    help="Built-in Umbrela prompt name or custom YAML file.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=1_000,
    show_default=True,
    help="Number of requests passed to minima-llm at a time.",
)
@click.option(
    "--dry-run",
    type=click.IntRange(min=1),
    metavar="N",
    help="Judge a deterministic random sample of N query-response pairs.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def main(
    input_file: Path,
    prompt: str,
    batch_size: int,
    dry_run: int | None,
    overwrite: bool,
) -> None:
    """Generate LLM judgments for every JSONL record in INPUT_FILE."""
    check_environment()
    os.environ["CACHE_DIR"] = str(
        default_cache_dir(input_file, os.environ["OPENAI_MODEL"])
    )
    prompt_definition = load_prompt(prompt)
    output_file = default_output_path(
        input_file,
        os.environ["OPENAI_MODEL"],
        prompt_definition.name,
        dry_run,
    )
    if output_file.exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {output_file}. Use --overwrite to replace it."
        )

    try:
        completed, failures = asyncio.run(
            run_judgments(
                input_file,
                output_file,
                prompt_definition,
                batch_size,
                dry_run,
            )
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
