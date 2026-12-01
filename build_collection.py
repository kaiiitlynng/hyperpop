"""Build collection.csv from the coding sheet and codebook.

python build_collection.py [--coding coding/coding_v5.csv] [--codebook coding/codebook_v5.csv]

The codebook's context rules decide when a code also counts toward Queer Self-Fashioning
(QD) because of the artist's listed gender identity or sexual orientation. The coding
sheet already applies them; this script recomputes them and stops if the two disagree.
"""
import argparse

import pandas as pd

TRANS_NB = ("trans", "nonbinary")


def listed(row, prefix):
    return [v.strip() for k, v in row.items() if k.startswith(prefix) and isinstance(v, str) and v.strip()]


def lgbtq_context(row):
    gender = row["artist_gender_identity"] if isinstance(row["artist_gender_identity"], str) else ""
    orientation = row["artist_sexual_orientation"] if isinstance(row["artist_sexual_orientation"], str) else ""
    if any(t in gender for t in TRANS_NB):
        return "trans/nonbinary"
    return "LGB+ (orientation only)" if orientation else "none listed"


def context_codes(initial, row, rules):
    """Initial codes that count toward QD for this song only because of artist context."""
    has_any = isinstance(row["artist_gender_identity"], str) or isinstance(row["artist_sexual_orientation"], str)
    is_trans_nb = lgbtq_context(row) == "trans/nonbinary"
    fired = []
    for code in initial:
        rule = rules.get(code)
        if isinstance(rule, str) and (is_trans_nb if "trans / nonbinary" in rule else has_any):
            fired.append(code)
    return fired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coding", default="coding/coding_v5.csv")
    parser.add_argument("--codebook", default="coding/codebook_v5.csv")
    parser.add_argument("--previous", default="collection.csv", help="source of lyric_basis, matched by artist and track")
    parser.add_argument("--output", default="collection.csv")
    args = parser.parse_args()

    coding = pd.read_csv(args.coding, encoding="utf-8-sig")
    book = pd.read_csv(args.codebook, encoding="utf-8-sig").set_index("code")
    previous = pd.read_csv(args.previous, encoding="utf-8-sig")
    basis = {(a, str(t)): b for a, t, b in zip(previous.artist, previous.track, previous.lyric_basis)}

    rows, problems = [], []
    for _, row in coding.iterrows():
        initial, focused, axial = listed(row, "initial_code_"), listed(row, "focused_code_"), listed(row, "axial_code_")
        for code in initial + focused + axial:
            if code not in book.index:
                problems.append(f"{row.artist} - {row.track}: unknown code {code}")
        fired = context_codes(initial, row, book.context_rule)
        expected = {book.rolls_up_to[c] for c in initial} | ({"QD"} if fired else set())
        if expected != set(focused):
            problems.append(f"{row.artist} - {row.track}: focused {sorted(focused)} != rolled up {sorted(expected)}")
        if {book.rolls_up_to[f] for f in focused} != set(axial):
            problems.append(f"{row.artist} - {row.track}: axial codes don't match focused codes")

        identity = "; ".join(v for v in (row.artist_gender_identity, row.artist_sexual_orientation) if isinstance(v, str))
        direct_qd = any(book.rolls_up_to[c] == "QD" for c in initial)
        queer_reading = ""
        if fired and not direct_qd:
            queer_reading = (f"Queer Self-Fashioning through artist context ({identity}): "
                             + ", ".join(c.replace("_", " ") for c in fired))
        rows.append({
            "artist_rank": row.artist_rank,
            "artist": row.artist,
            "track": row.track,
            "lyrics": row.lyrics,
            "lyric_basis": basis.get((row.artist, str(row.track)), ""),
            "artist_gender_identity": row.artist_gender_identity,
            "artist_sexual_orientation": row.artist_sexual_orientation,
            "lgbtq_context": lgbtq_context(row),
            "initial_codes": "; ".join(c.replace("_", " ") for c in initial),
            "initial_code_keys": " ".join(initial),
            "focused_codes": "; ".join(book.name[f] for f in focused),
            "focused_code_keys": " ".join(focused),
            "axial_codes": "; ".join(book.name[a] for a in axial),
            "context_qd_codes": " ".join(fired),
            "queer_reading": queer_reading,
        })

    if problems:
        raise SystemExit("coding sheet is inconsistent with the codebook:\n" + "\n".join(problems))
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"wrote {len(out)} songs to {args.output}; "
          f"{(out.queer_reading != '').sum()} get Queer Self-Fashioning only through artist context")


if __name__ == "__main__":
    main()
