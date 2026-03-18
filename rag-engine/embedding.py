"""
Embedd music data.
"""
import os

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
# from sentence_transformers import SentenceTransformer


load_dotenv()


class EmbeddingPipline:
    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        print(f"[INFO] Loaded embedding model: {model_name}")

    def embed_song_data(self, song_document_data: list[any]) -> np.ndarray:

        texts = [data.page_content for data in song_document_data]
        client = InferenceClient(token=os.getenv("HUGGING_FACE_TOKEN"))

        response = client.feature_extraction(
            model="BAAI/bge-m3",
            text= texts
        )
        embedding = response

        print(f"[INFO] Embedding shape: {embedding.shape}")
        # print(embedding[0])

        return embedding





