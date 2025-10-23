# index/build.py
import argparse
import os
import json
import yaml
from whoosh import index
from whoosh.fields import Schema, ID, TEXT
from whoosh.analysis import StemmingAnalyzer


def build_whoosh(documents_jsonl: str, index_dir: str) -> int:
    """
    Build a Whoosh BM25 index.

    - Indexes multiple possible text fields (content, post_content, description, text, body)
      concatenated into a single searchable 'content' field.
    - Stores title+content so the pipeline can read them back for scoring.
    - Compatible with Whoosh 2.7.4 (no unsupported writer kwargs).
    """
    os.makedirs(index_dir, exist_ok=True)

    analyzer = StemmingAnalyzer()
    schema = Schema(
        id=ID(stored=True, unique=True),
        title=TEXT(analyzer=analyzer, stored=True),
        content=TEXT(analyzer=analyzer, stored=True),  # stored=True so run.py can read it
    )

    if index.exists_in(index_dir):
        ix = index.open_dir(index_dir)
    else:
        ix = index.create_in(index_dir, schema)

    writer = ix.writer()  # Whoosh 2.7.4-safe
    added = 0

    with open(documents_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            doc_id = str(obj.get("id"))
            title = (obj.get("title") or "").strip()

            # Concatenate likely text fields to boost recall
            parts = []
            for key in ("content", "post_content", "description", "text", "body"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
            fulltext = " \n".join(parts)

            writer.update_document(id=doc_id, title=title, content=fulltext)
            added += 1

    writer.commit()
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="Path to config.yaml")
    parser.add_argument("--api_key", type=str, default="", help="Accepted but unused here")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    docs = cfg["paths"]["documents_jsonl"]
    out_dir = cfg["paths"]["index_dir"]
    n = build_whoosh(docs, out_dir)
    print(f"[index.build] Indexed {n} docs into {out_dir}")


if __name__ == "__main__":
    main()
