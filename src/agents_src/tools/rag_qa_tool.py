import logging

from crewai.tools import tool
from llama_index.core import VectorStoreIndex , StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbeddings
from llama_index.llms.groq import Groq
from llama_index.core import settings
import chromadb
from sympy.physics.units import temperature

from src.agents_src.config.agent_settings import AgentSettings

#get logger for this module
logger = logging.getlogger(__name__)

#downloads and load embedding model
logger.info("Loading hugging face embedding model..")
embed_model = HuggingFaceEmbedding()

@tool
def rag_query_tool(query:str) -> dict:
    """
    Answer a query by retrieving relevant documents and generating a response
    return both the generated answer and the source file which the information was retrieved.

    Arg:
       query(str): The input query strings to be processed

    Returns:
        dict: A dictionary with following keys
            - 'answer': The generated and string.
            - 'source_files': list of source files names used for retrieval
    """
    settings = AgentSettings()
    vector_store_path = settings.VECTOR_STORE_DIR
    collection_name = settings.COLLECTION_NAME

    #Configure llm
    settings.llm = Groq(
        model=settings.MODEL_NAME,
        temperature=settings.MODEL_TEMPARATURE,
        api_key=settings.GROQ_API_KEY
    )

    #load chroma collection
    db = chromadb.PersistentClient(path=vector_store_path)
    chroma_collection= db.get_or_create_collection(collection_name)
    #connect to the vector store
    vector_store = ChromaVectorStore(chroma_collection=collection_name)
    storage_context = StorageContext.from_defaults(vectore_store=vectore_store)
    # Load index from Chroma
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model

    )
    # create query engine
    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    #pass the query to the query engine
    response = query_engine.query()
    source_file_names = {m.get("file_name") for m in getattr(responce,"metadata",{}).values()}

    return {"answer":response.response,
            "source_file":list(source_file_names)}
