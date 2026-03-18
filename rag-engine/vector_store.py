"""
Vector DB to store music data.
"""

import uuid
from pathlib import Path

import chromadb
import numpy as np

# from chromadb.config import Settings

### Store embeddings inside Vector store

class VectoreStore:
    def __init__(self, collection_name: str = "music_documents", persist_directory: str = "./vectore_db") -> None:
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self) -> None:
        try:
            # Create new ChromaDB client
            Path(self.persist_directory).mkdir(exist_ok=True)
            self.client = chromadb.PersistentClient(path= self.persist_directory)

            # Get or Create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Music document embedding for RAG"}
            )

            all_records = self.collection.get()

            print(f"\nVectorStore initialized. Collection: {self.collection_name}")
            print(all_records)
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error while initializing vector store: {e}")
            raise

    def add_documents(self, documents: list[any], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("No. of document must match no. of embeddings")

        print(f"Adding {len(documents)} documents into vectore store.")

        # Prepare data for chromaDB
        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embed) in enumerate(zip(documents, embeddings, strict=True)):   # 1, (gafar, [33, 45, 56])
            # Generate unique doc id
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            # Metadatas
            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["context_lenght"] = len(doc.page_content)
            metadatas.append(metadata)

            # Document content
            documents_text.append(doc.page_content)

            # Embeddings
            embeddings_list.append(embed.tolist())

        # Add data into chromaDB collection
        try:
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=documents_text,
                embeddings=embeddings_list
            )
            print(f"\nSuccessfully added {len(documents)} documents into vector store")
            print(f"Total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error while adding documents into Vector store: {e}")
            raise


# vector_store = VectoreStore()

