from llama_index.core import SimpleDirectoryReader
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.openrouter import OpenRouter
from dotenv import load_dotenv
import os

load_dotenv()
# Only needed for the test query at the end — embeddings are local and free.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
LLM_MODEL_NAME = os.getenv("OPENROUTER_MODEL", "openrouter/free")


def build_index():
    # Read all the relevant documents in docs folder
    documents = SimpleDirectoryReader("./docs").load_data()

    # Local ONNX embedding model — runs in-process, no API cost
    embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL_NAME)
    # Build the vector store index from the documents in docs folder
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

    # Store the index for reuse
    index.storage_context.persist(persist_dir="./index")

    if not OPENROUTER_API_KEY:
        print("Index built. Set OPENROUTER_API_KEY to also run a test query.")
        return

    # Initliase the LLM (free OpenRouter model)
    llm = OpenRouter(
        model=LLM_MODEL_NAME,
        api_key=OPENROUTER_API_KEY,
        max_tokens=1024,
    )

    # create a query engine and query
    query_engine = index.as_query_engine(llm=llm)
    response = query_engine.query("What are Rahul's skills?")
    print(response)


if __name__ == "__main__":
    build_index()
