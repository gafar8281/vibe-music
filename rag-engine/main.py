"""
Main file.
"""
from datacollection import fetch_bulk_music_data, generate_documents
from gen_desc import get_song_description_mock_llm
from embedding import EmbeddingPipline
# from vector_store import VectoreStore
# import os

from retriver import RAGRetriever
from openai import OpenAI        
from langchain_core.documents import Document


# def simple_rag_app(query, rag_retriver, top_k= 3) -> str:
#     client = OpenAI(
#         api_key=************,
#         base_url="https://api.groq.com/openai/v1",
#     )
#     results = rag_retriver.retrieve(query, top_k=top_k)
#     context = "".join(r["content"] for r in results)

#     prompt = f"""Use the following context to answer the question concisely.
#                 Context: {context}

#                 Question: {query}

#                 Answer:
#               """

#     response = client.responses.create(
#         input=prompt,
#         model="openai/gpt-oss-20b",
#     )
#     # print(response.output_text)
#     return response.output_text


if __name__ == "__main__":

    """Data Ingestion."""
    song_data = fetch_bulk_music_data()
    # print(song_data)

    documents = []  # full song data
    for song in song_data:
        description = get_song_description_mock_llm(song)
        document = generate_documents(description, song)
        documents.append(document)

    # print(documents)
    print(len(documents))

    ## Embedding
    embedding = EmbeddingPipline()
    embedded_data = embedding.embed_song_data(documents)
    print(len(embedded_data))
    print(embedded_data)

    ## Vectorstore
    # vstore = VectoreStore()
    # vstore.add_documents(documents, embedded_data)


    """Data Retrival."""








