import logging

import chromadb
from llama_index.core import VectorStoreIndex ,SimpleDirectoryReader,StorageContext
from llama_index.core.node_parser import SimpleNodeParcer
from llama_index.embeddings.huggingface import HuggingFaceEmbeddings
from llama_index.vectore_store.chroma import ChromaVectorStore


#setup logging configuration
logging.basicConfig(
    level=logging.INFO,
    formate="%(asctime)s - %(levelname)s - %(message)"
)

# get logger for this module
logger = logging.getLogger(__name__)

#loading setting from envirenment variables
settings = DocIngestionSettings()
#download and load embedding model
embed_model = HuggingFaceEmbeddings()

def build_vector_store_from_documents():
    logger.info("starting vector ingestion process")
    try:
        docs_dir_path = settings.DOCUMENTS_DIR
        vector_store_path = settings.VECTORE_STORE_DIR
        collection_name = settings.COLLECTION_NAME
        logger.info(f"loading documents from directory:{docs_dir_path}")
        loader = SimpleDirectoryReader(input_dir=docs_dir_path)
        documents = loader.load_data()
        # create parser with chunking strategy
        parser = SimpleNodeParcer.from_defaults(chunk_size=1024 ,chunk_overlap = 50)
        logger.INFO("parser documents into nodes.")
        nodes = parser.get_nodes_from_documents(documents)
        logger.info(f"parsed {len(nodes)} nodes.")
        logger.info(f"initializing chromadb PersistentClient at: {vectore_store_path}")
        db = chromadb.PersistentClient(path=vectore_store_path)
        #creat or retrieve vector collection
        chroma_collection = db.get_or_create_collection(name=collection_name)
        logger.info(f"creating Chroma vector store with collection_name:{collection_name}")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        # create storage context
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        logger.info("Building vector store index")
        index = VectoreStoreIndex(
            nodes,
            storage_context,
            vector_store,
            embed_model=embed_model
        )
        logger.info("vector store build successfully.")
        return 0
    except Exception as e:
        logger.error(f"Error during vector store build:{e}")
        return 1

if __name__ == "__main__":
    build_vector_store_from_documents()






