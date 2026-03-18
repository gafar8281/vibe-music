"""
Generate description for song using LLM.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

from groq import Groq


load_dotenv()


# def get_song_description(song_data: list[dict]) -> str:
#     client = OpenAI(
#         api_key=os.getenv("GROQ_API_KEY"),
#         base_url="https://api.groq.com/openai/v1",
#     )

#     prompt = f"""
#                 Context:
#                 Song name: "{song_data["track_name"]}"
#                 Genre: "{song_data["genre_name"]}"
#                 Artist: "{song_data["artist_name"]}"

#                 Task:
#                 Describe one suitable listening setting for this song.

#                 Constraints:
#                 - Use factual information about the song's musical style and the artist's known style.
#                 - Do NOT rely only on the song title.
#                 - Do NOT speculate or invent unknown facts.
#                 - Keep the response between 80-120 words.
#                 - Focus on one clear setting only.

#                 Format:
#                 - 1 short paragraph.
#                 - Plain text.
#             """


#     try:
#         response = client.responses.create(
#             input=prompt,
#             model="openai/gpt-oss-20b",
#         )

#     except Exception as e:
#         print(f"error: {e}")

#     # print(response.output_text)
#     return response



# Function to encode the image
# def encode_image(image_path):
#     with Path(image_path).open("rb") as image_file:
#         return base64.b64encode(image_file.read()).decode("utf-8")

# def generate_image_desc(image_path):

#     # Getting the base64 string
#     base64_image = encode_image(image_path)

#     # Custom prompt
#     prompt = """
        # You are an AI agent that helps users find music that matches their current setting.
        # Please describe the ambiance and vibe of the included image.
        # What types of music would be fitting for this setting?
        # What kind of mood is conveyed in the image?
#     """

#     client = Groq(api_key)

#     chat_completion = client.chat.completions.create(
#         messages=[
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": prompt},
#                     {
#                         "type": "image_url",
#                         "image_url": {
#                             "url": f"data:image/jpeg;base64,{base64_image}",
#                         },
#                     },
#                 ],
#             }
#         ],
#         model="meta-llama/llama-4-scout-17b-16e-instruct",
#     )

#     image_description = chat_completion.choices[0].message.content
#     return image_description


def get_song_description_mock_llm(song_data: list[dict]) -> str:

    description = f"""
        Description :
        {song_data["track_name"]} by {song_data["artist_name"]}, {song_data["genre_name"]}.
    """

    return description


def get_image_description_mock_llm(image):
    image_description = f"Description : {image["track_name"]} by {image["artist_name"]}, {image["genre_name"]}."

    return image_description

