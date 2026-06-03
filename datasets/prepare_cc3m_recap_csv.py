#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


CAPTION_COLUMNS = [
    "raw_caption",
    "shortIB_captions",
    "longIB_captions",
    "shortSV_captions",
    "longSV_captions",
    "shortLLA_captions",
    "longLLA_captions",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    first = True
    usecols = ["Image Path", *CAPTION_COLUMNS]
    for chunk in pd.read_csv(args.input, usecols=usecols, chunksize=args.chunksize):
        chunk = chunk.rename(columns={"Image Path": "url"})
        chunk.insert(1, "caption", chunk["raw_caption"])
        if args.limit:
            remaining = args.limit - written
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)

        chunk.to_csv(output, index=False, mode="w" if first else "a", header=first)
        written += len(chunk)
        first = False

    print(f"wrote {written} rows to {output}")


if __name__ == "__main__":
    main()
