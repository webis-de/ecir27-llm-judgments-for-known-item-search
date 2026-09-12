#!/usr/bin/env python3

import click
from pathlib import Path
import ir_datasets
import json
import gzip
from tqdm import tqdm


@click.command()
@click.option(
    "--pool",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False),
    help="Pointing to the pool",
)
@click.option(
    "--dataset",
    required=True,
    type=str,
    help="The ir-dataset",
)
def main(pool: Path, dataset: str) -> None:
    irds = ir_datasets.load(dataset)
    docs_store = irds.docs_store()
    if dataset == "trec-tot/2023":
        queries = {}
        with open("data/tot-2023-test-queries.jsonl", "r") as f:
            for l in f:
                l = json.loads(l)
                queries[str(l["id"])] = (l["title"] + " " + l["text"]).strip()
    else:
        queries = {str(i.query_id): i.default_text() for i in irds.queries_iter()}
    
    parsed_pool = json.load(open(pool, "r"))
    
    target_file = Path(str(pool).replace('pools', 'judgment-batches').replace('pool.json', 'batch.json.gz'))
    with gzip.open(target_file, "wt") as f:
        for query in tqdm(parsed_pool.keys()):
            if str(query) not in queries:
                print(f"skip query {query}.")
                continue
            for to_judge in parsed_pool[query]:
                try:
                    f.write(
                        json.dumps(
                            {
                                "query_id": str(query),
                                "query": queries[str(query)],
                                "target_item": targets[str(query)],
                                "doc_id": to_judge,
                                "text": docs_store.get(to_judge).default_text(),
                            }
                        )
                        + "\n"
                    )
                except:
                    pass




if __name__ == "__main__":
    main()
