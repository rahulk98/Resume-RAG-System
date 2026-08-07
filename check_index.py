"""Build-time guard used by the Dockerfile: refuse to ship an index that was
built with a different embedding model than the app will use at runtime
(e.g. an old 3072-dim Gemini index vs the 384-dim local model).

Exit codes: 0 = index matches or no index shipped; 1 = dimension mismatch.
"""

import json
import os
import sys

INDEX_DIR = os.getenv("INDEX_PERSIST_DIR", "./index")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")


def main() -> int:
    path = os.path.join(INDEX_DIR, "default__vector_store.json")
    if not os.path.exists(path):
        print(
            f"No index found at {INDEX_DIR}; the app will start without one. "
            "Run `python build_index.py` and rebuild the image to ship it."
        )
        return 0
    with open(path) as f:
        embedding_dict = json.load(f).get("embedding_dict", {})
    if not embedding_dict:
        print("Index contains no embeddings; treating as empty.")
        return 0
    stored_dim = len(next(iter(embedding_dict.values())))

    from fastembed import TextEmbedding

    model_dim = len(next(iter(TextEmbedding(EMBED_MODEL_NAME).embed(["probe"]))))
    if stored_dim != model_dim:
        print(
            f"ERROR: shipped index is {stored_dim}-dim but {EMBED_MODEL_NAME} "
            f"produces {model_dim}-dim embeddings. Rebuild the index with "
            "`python build_index.py` before building the image."
        )
        return 1
    print(f"Index OK: {stored_dim}-dim matches {EMBED_MODEL_NAME}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
