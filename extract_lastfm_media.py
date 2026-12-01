import argparse
import csv
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://ws.audioscrobbler.com/2.0/"
CACHE_DIR = Path("lastfm_cache")
# Last.fm's blank star, returned when it has no image.
PLACEHOLDER_IMAGE = "2a96cbd8b46e442fc41c2b86b821562f"
CODING_FIELDS = ("lyric_basis", "axial_codes")
# Topic facets that are not a cluster.
NO_CLUSTER = {"mixed", "no usable text"}
# Covers chosen by hand: (artist, track) -> the album by that artist whose cover to use, looked up on
# Last.fm, or (album, image URL) to set the cover directly.
COVER_OVERRIDES = {
    ("Namasenda", "☆ (feat. Oklou)"): (
        "Unlimited Ammo", "https://lastfm-img.freetls.fastly.net/i/u/500x500/2041378b187237de7487e9a8ebb50e78.jpg"),
    ("Dylan Brady", "314 (feat. Night Lovell)"): "All I Ever Wanted",
    ("CAKE POP", "Almost Famous"): "Cake Pop 2",
}
# Pages of an artist's albums to search for a missing cover (artist.getTopAlbums).
DISCOGRAPHY_PAGES = 3
DISCOGRAPHY_PAGE_SIZE = 200


def lastfm_request(api_key, method, **params):
    request_params = {**params, "method": method, "api_key": api_key, "format": "json"}
    cache_path = CACHE_DIR / f"{hashlib.md5(json.dumps(request_params, sort_keys=True).encode()).hexdigest()}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    time.sleep(1)
    response = requests.get(
        BASE_URL,
        params=request_params,
        headers={"User-Agent": "info202-hyperpop-collection/1.0"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(f"Last.fm error {data['error']}: {data.get('message', '')}")
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def largest_image(images):
    preferred_sizes = ("extralarge", "large", "medium", "small")
    by_size = {image.get("size"): image.get("#text", "").strip() for image in images}
    url = next((by_size[size] for size in preferred_sizes if by_size.get(size)), "")
    return "" if PLACEHOLDER_IMAGE in url else url


def song_key(row):
    return tuple(unicodedata.normalize("NFC", row[field]).strip().casefold() for field in ("artist", "track"))


def title_key(title):
    """A title for matching: case- and accent-insensitive, without feature credits, brackets or punctuation."""
    title = unicodedata.normalize("NFKC", title or "").casefold()
    title = re.split(r"\s+[\(\[]?(?:feat\.?|ft\.?|featuring)\s", title)[0]
    title = re.sub(r"[\(\[].*?[\)\]]", " ", title)
    title = re.sub(r"\s*-\s*(?:single|ep)$", "", title.strip())
    return " ".join(re.findall(r"\w+", title))


def discography_cover(api_key, row, album_title):
    """The cover of an album by the same artist whose name matches the track or its album, if one has a cover."""
    wanted = {key for key in (title_key(row["track"]), title_key(album_title)) if key}
    if not wanted:
        return None
    for page in range(1, DISCOGRAPHY_PAGES + 1):
        data = lastfm_request(api_key, "artist.getTopAlbums", artist=row["artist"], limit=DISCOGRAPHY_PAGE_SIZE,
                              page=page).get("topalbums", {})
        albums = data.get("album", [])
        for album in albums:
            cover = largest_image(album.get("image", []))
            if cover and title_key(album.get("name")) in wanted:
                return {"album": album.get("name", ""), "cover_url": cover}
        if page >= int(data.get("@attr", {}).get("totalPages", 1) or 1) or len(albums) < DISCOGRAPHY_PAGE_SIZE:
            break
    return None


def album_cover(api_key, artist, album_title):
    """The cover of a named album: album.getInfo first, then the artist's album list."""
    try:
        album = lastfm_request(api_key, "album.getInfo", artist=artist, album=album_title).get("album", {})
        cover = largest_image(album.get("image", []))
        if cover:
            return {"album": album.get("name", album_title), "cover_url": cover}
    except (RuntimeError, requests.HTTPError):
        pass  # Unknown album, or album.getInfo refused (it can require Last.fm Pro); try the album list.
    return discography_cover(api_key, {"artist": artist, "track": album_title}, album_title)


def fetch_media(api_key, row):
    track = lastfm_request(api_key, "track.getInfo", artist=row["artist"], track=row["track"]).get("track", {})
    artist = lastfm_request(api_key, "artist.getInfo", artist=row["artist"]).get("artist", {})
    album = track.get("album", {})
    return {
        "album": album.get("title", ""),
        "cover_url": largest_image(album.get("image", [])),
        "artist_image_url": largest_image(artist.get("image", [])),
        "lastfm_url": track.get("url", ""),
        "artist_lastfm_url": artist.get("url", ""),
        "listeners": artist.get("stats", {}).get("listeners", ""),
        "playcount": track.get("playcount", ""),
    }


def build_song(row, media, cluster):
    artist_image = media["artist_image_url"]
    return {
        "track": row["track"],
        "artist": row["artist"],
        "artist_rank": int(row["artist_rank"]),
        "lyrics": row["lyrics"],
        **{field: row[field] for field in CODING_FIELDS},
        "cluster": cluster,
        "album": media["album"],
        "cover_url": media["cover_url"],
        "artist_image_url": "" if PLACEHOLDER_IMAGE in artist_image else artist_image,
        "lastfm_url": media["lastfm_url"],
        "artist_lastfm_url": media["artist_lastfm_url"],
        "listeners": media["listeners"],
        "playcount": media["playcount"],
    }


def main():
    parser = argparse.ArgumentParser(description="Build the frontend song manifest from the coded collection.")
    parser.add_argument("--input", default="collection.csv")
    parser.add_argument("--output", default="frontend/public/data/songs.json")
    parser.add_argument("--topics", default="results/topic_model/collection_with_topics.csv",
                        help="DMR topic model output; each song's topic_facet becomes its cluster")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("LASTFM_API_KEY")
    if not api_key:
        parser.error("LASTFM_API_KEY is not set")

    with open(args.input, newline="", encoding="utf-8-sig") as input_file:
        rows = list(csv.DictReader(input_file))

    clusters = {}
    if Path(args.topics).exists():
        with open(args.topics, newline="", encoding="utf-8-sig") as topics_file:
            for topic_row in csv.DictReader(topics_file):
                facet = topic_row["topic_facet"]
                clusters[song_key(topic_row)] = "" if facet in NO_CLUSTER else facet.lower()

    output_path = Path(args.output)
    known = {}
    if output_path.exists():
        known = {song_key(song): song for song in json.loads(output_path.read_text(encoding="utf-8"))}

    empty = dict.fromkeys(("album", "cover_url", "artist_image_url", "lastfm_url", "artist_lastfm_url", "listeners",
                          "playcount"), "")
    songs = []
    for index, row in enumerate(rows, 1):
        media = known.get(song_key(row))
        if media is None:
            try:
                media = fetch_media(api_key, row)
            except (requests.RequestException, RuntimeError) as error:
                # The request URL in an HTTP error contains the API key, so don't print it.
                detail = error if isinstance(error, RuntimeError) else type(error).__name__
                print(f"no media for {row['artist']} - {row['track']}: {detail}")
                media = empty
            else:
                print(f"[{index}/{len(rows)}] {row['artist']} - {row['track']}")
        if media is not empty and not media.get("artist_lastfm_url"):
            # Songs built before artist links were stored; artist.getInfo is usually cached.
            try:
                artist = lastfm_request(api_key, "artist.getInfo", artist=row["artist"]).get("artist", {})
                media = {**media, "artist_lastfm_url": artist.get("url", "")}
            except (requests.RequestException, RuntimeError) as error:
                detail = error if isinstance(error, RuntimeError) else type(error).__name__
                print(f"no artist link for {row['artist']}: {detail}")
                media = {**media, "artist_lastfm_url": ""}
        override = COVER_OVERRIDES.get((row["artist"], row["track"]))
        if isinstance(override, tuple):
            media = {**media, "album": override[0], "cover_url": override[1]}
        elif override:
            try:
                found = album_cover(api_key, row["artist"], override)
            except requests.RequestException as error:
                print(f"no override cover for {row['artist']} - {row['track']}: {type(error).__name__}")
                found = None
            if found:
                media = {**media, "cover_url": found["cover_url"], "album": found["album"]}
                print(f"cover from chosen album: {row['artist']} - {row['track']} -> {found['album']}")
            else:
                print(f"chosen album has no cover: {row['artist']} - {row['track']} -> {override}")
        if not media.get("cover_url"):
            try:
                found = discography_cover(api_key, row, media.get("album", ""))
            except (requests.RequestException, RuntimeError) as error:
                detail = error if isinstance(error, RuntimeError) else type(error).__name__
                print(f"no discography for {row['artist']}: {detail}")
                found = None
            if found:
                media = {**media, "cover_url": found["cover_url"], "album": media.get("album") or found["album"]}
                print(f"cover from discography: {row['artist']} - {row['track']} -> {found['album']}")
            else:
                print(f"still no cover: {row['artist']} - {row['track']}")
        songs.append(build_song(row, media, clusters.get(song_key(row), "")))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(songs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(songs)} songs to {output_path}")


if __name__ == "__main__":
    main()
