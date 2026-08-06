from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.openrouter import OpenRouter
from llama_index.core import StorageContext, load_index_from_storage
from dotenv import load_dotenv
import os

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY not found in .env")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
LLM_MODEL_NAME = os.getenv("OPENROUTER_MODEL", "openrouter/free")


def query_index(query_text: str) -> str:
    # Local ONNX embedding model — must match the model used in build_index.py
    embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL_NAME)
    # rebuild storage context
    storage_context = StorageContext.from_defaults(persist_dir="./index")
    # load index
    index = load_index_from_storage(storage_context, embed_model=embed_model)

    # Initliase the LLM (free OpenRouter model)
    llm = OpenRouter(
        model=LLM_MODEL_NAME,
        api_key=OPENROUTER_API_KEY,
        max_tokens=1024,
    )

    # create a query engine and query
    query_engine = index.as_query_engine(llm=llm)
    response = query_engine.query(query_text)
    print(response)
    return response


if __name__ == "__main__":
    query_index("Tell me about Rahul in 3 sentences.")
