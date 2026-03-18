"""
Fetch data from Apple itune API.
"""

import requests
from langchain_core.documents import Document


### Fetch data from API
def fetch_bulk_music_data(
    search_term: str = "music", total_to_fetch: int = 20,
) -> list[dict]:
    """
    Retrive music data from Apple music API.

    Args:
        search_term (str): Search query string.
        total_to_fetch (int): Maximum number of records to fetch.

    Returns:
        list[dict]: List of music records, each represented as a dictionary.

    """
    base_url = "https://itunes.apple.com/search"
    results_per_page = 10  # Maximum allowed by iTunes
    all_data = []

    print(f"Starting bulk fetch for: {search_term}...")

    for offset in range(0, total_to_fetch, results_per_page):
        params = {
            "term": search_term,
            "entity": "song",
            "limit": results_per_page,
            "offset": offset,
        }

        try:
            response = requests.get(base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            batch = data.get("results", [])
            if not batch:
                break  # Stop if no more results are found

            cleaned_data = []
            for dt in batch:
                artist = dt.get("artistName")
                track_name = dt.get("trackName")
                collection_name = dt.get("collectionName")
                track_view_url = dt.get("trackViewUrl")
                preview_url = dt.get("previewUrl")
                thumbnail_image = dt.get("artworkUrl100")
                genre_name = dt.get("primaryGenreName")

                dict_data = {
                    "artist_name": artist,
                    "track_name": track_name,
                    "collection_name": collection_name,
                    "track_view_url": track_view_url,
                    "preview_url": preview_url,
                    "thumbnail_image": thumbnail_image,
                    "genre_name": genre_name,
                }
                cleaned_data.append(dict_data)

            all_data.extend(cleaned_data)
            print(f"Fetched {len(all_data)} records...")

        except requests.exceptions.HTTPError as errh:
            print(f"HTTP error: {errh}")

        except requests.exceptions.Timeout as errt:
            print(f"Timeout error: {errt}")

        except requests.exceptions.ConnectionError as errc:
            print(f"Error connecting: {errc}")

        except requests.exceptions.RequestException as err:
            print(f"Oop's something went wrong: {err}")

    # print(all_data[:5])
    return all_data


def generate_documents(llm_description: str, song_data: dict) -> list[any]:
    return Document(
        page_content=llm_description,
        metadata={
            "track_name": song_data["track_name"],
            "artist": song_data["artist_name"],
            "collection_name": song_data["collection_name"],
            "genre_name": song_data["genre_name"],
            "url": song_data["preview_url"],
        }
    )

# if __name__ == "__main__":
#     fetch_bulk_music_data()



