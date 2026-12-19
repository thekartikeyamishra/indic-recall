"""Score a small labelled query set against an index. Used to pick INDICRECALL_MIN_SIMILARITY.

python scripts/check_queries.py deploy/bharatai/schemes.jsonl deploy/bharatai/queries.jsonl
"""

import json
import os
import sys
from pathlib import Path

from indicrecall.cli import load_dotenv, read_documents
from indicrecall.embed import from_env
from indicrecall.engine import Engine


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    source, queries = map(Path, sys.argv[1:3])
    rows = [json.loads(x) for x in queries.read_text("utf-8").splitlines() if x.strip()]
    group = os.environ.get("INDICRECALL_GROUP_BY", "scheme")
    setting = os.environ.get("INDICRECALL_MIN_SIMILARITY")
    floors = [float(setting)] if setting else [None, *(x / 100 for x in range(70, 92))]
    engine = Engine(embedder=from_env())
    engine.add(read_documents(source))
    wanted = [r for r in rows if r["scheme"]]
    off_topic = [r for r in rows if not r["scheme"]]
    for floor in floors:
        top = top3 = 0
        for row in wanted:
            hits = engine.search(row["q"], 3, group_by=group, min_similarity=floor).hits
            found = [h.metadata.get(group) for h in hits]
            top += found[:1] == [row["scheme"]]
            top3 += row["scheme"] in found
            if len(floors) == 1 and found[:1] != [row["scheme"]]:
                print(f"  miss: {row['q']} -> {found}")
        empty = sum(not engine.search(r["q"], 3, min_similarity=floor).hits for r in off_topic)
        print(
            f"floor {floor}: right scheme first {top}/{len(wanted)}, in top 3 {top3}/{len(wanted)}, "
            f"off-topic queries with no results {empty}/{len(off_topic)}"
        )
    engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
