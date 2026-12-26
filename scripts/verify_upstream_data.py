"""Verify SHA-256 checksums of upstream benchmark files downloaded from official sources.

See docs/DATA_PROVENANCE.md for official dataset URLs, pinned versions, and license terms.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

EXPECTED_SHA256: dict[str, dict[str, str]] = {
    "ASK": {
        "sx-askubuntu-a2q.txt.gz": "46c2f034aa4fb8d89e69e5cb33ae9f422bdf6a42bb7b76c4ed20538bea496b83",
        "sx-askubuntu-c2a.txt.gz": "97eec2ef371b1b88ae430bfb33500c3c6588cfa0ecc49483a4e2f464249018bf",
        "sx-askubuntu-c2q.txt.gz": "638b48214e7792cceae5d614935264490c57281c4c91beea8515e41859a62a8a",
    },
    "FinDKG": {
        "stat.txt": "7f074f56ffdc5d705ac38f3989e5a6263419ffed13c8cdf584751ed2e6851600",
        "train.txt": "ae7d1b7b5bf8adde909fd1f554494f5c8b81f428ead51d0e3da0d62e7a46d481",
        "valid.txt": "5a232443668d162705bbd0ed88f717a001ddc6a08e56af48c4a9e6b1504ad4f6",
        "test.txt": "5ebfb1128dfdb79feb1cd72809c25ee611ec6b88d8204041073736244739199a",
    },
    "ICEWS14": {
        "stat.txt": "590d6632d8efd57bdd13dcab133dc0fcd848103f651766fe47ba4316a1db2547",
        "train.txt": "09d9ec8df4b779e9793229d240a79c762c5c6f7846b31ee5f2522413a6595d57",
        "valid.txt": "bb9462c02b6fb56f15822692ab9f80d782d6c2cc89e5ed7a83bae2c6022cab66",
        "test.txt": "a72ddd5cc3c86105d48b76620a1c08223fcdc43ef57d1eb9e10b27fd05b471ab",
    },
    "LINK": {
        "soc-redditHyperlinks-body.tsv": "9bbf57511dc0da7369c2e896d865b68f170136def4f223f4c9e9e10818f4bfb5",
        "soc-redditHyperlinks-title.tsv": "b6ea49dcbc83f948b177b341cace8c37fb8f12fc1b0e18bbfd1ba4630b699893",
    },
    "MO": {
        "sx-mathoverflow-a2q.txt.gz": "1e160dcd3e685f7467f4869451899bae0299016080ae994895a900b57812ca78",
        "sx-mathoverflow-c2a.txt.gz": "bdfa7b71ba564c8b9307ae9892ab7138c35ac5a0e4a285cb9021d1e6598a27a4",
        "sx-mathoverflow-c2q.txt.gz": "ee99942bc234cb3596e93a5c49ce8e3bd82af6dcca4adb687f287b2eef5f0a3e",
    },
    "RFA": {
        "wiki-RfA.txt.gz": "88d53196fb2564a2e20286dbba818832f718cc352bb181a2101d23d2556f0862",
    },
    "SUPER": {
        "sx-superuser-a2q.txt.gz": "1facf774af2a644c0c230a4c9d8994b2071a9b24bea9f40af5fe6f6ada3557c7",
        "sx-superuser-c2a.txt.gz": "e8dbcfdd6e62e8984694ee905e5d4a0b09f6af23afe81a1eb695f7e981800494",
        "sx-superuser-c2q.txt.gz": "10c7be82d96add560dfa04415d51727032635d0f7456686bcde4b0664b865236",
    },
    "WIKI": {
        "stat.txt": "d9632d12cb99e0531468651db78c90b063ecebfabc73a8140c6f282fabbf3657",
        "train.txt": "00ddb9f5306847da1b63e2e9461642eddac5cdb414bc3713ec4cb059d538bbba",
        "valid.txt": "eb54b19dac860d5bc0d6b2aaef498b34355a2d00a6e96d017645b8fd9b544c26",
        "test.txt": "bcb1ea576c3769af6e9b176f69dc13ea51f01bf3c2443499eb84491fe12a3243",
    },
    "POLECAT": {
        "tkgl-polecat.zip": "f36f16484e9effca2608a7e15532bf87a91c0c8f8c80c24420a1abd73fc4b1f8",
    },
    "AMZ_IND": {
        "Industrial_and_Scientific.csv.gz": "37dc32e707c6a89d2f8c4cf259fdec4e0ac1e2c7bd99c5886ee2c74c0ca99060",
    },
    "ML1M": {
        "ml-1m.zip": "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    },
    "TORONTO18": {
        "bikeshare-ridership-2018.zip": "e8abceecf4c276cf1cee7bda01a2ffcce8c1f1a0599e37fb8a5b84125d4b61ac",
    },
    "CollegeMsg": {
        "CollegeMsg.txt.gz": "50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa",
    },
    "BitcoinOTC": {
        "soc-sign-bitcoinotc.csv.gz": "6424ac981dad3a019f697fc1b9fcd85c19d8d9f039797758e9ffb6fea100c373",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_directory(data_dir: Path, datasets: list[str] | None = None) -> int:
    selected = datasets or sorted(EXPECTED_SHA256)
    mismatches = 0
    checked = 0
    missing = 0
    for ds in selected:
        if ds not in EXPECTED_SHA256:
            raise ValueError(f"Unknown dataset key: {ds}")
        for filename, expected in EXPECTED_SHA256[ds].items():
            candidates = [data_dir / ds / filename, data_dir / filename]
            found = next((p for p in candidates if p.is_file()), None)
            if found is None:
                print(f"[MISSING]  {ds}/{filename}")
                missing += 1
                continue
            actual = sha256_file(found)
            checked += 1
            if actual == expected:
                print(f"[OK]       {ds}/{filename}")
            else:
                print(f"[MISMATCH] {ds}/{filename}: expected {expected}, got {actual}")
                mismatches += 1
    print(f"Summary: {checked} verified, {missing} missing, {mismatches} mismatched.")
    return 1 if mismatches else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 digests of independently downloaded upstream dataset files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing downloaded files (either flat or organized under <DATASET>/).",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=f"Optional subset of dataset keys ({', '.join(sorted(EXPECTED_SHA256))}).",
    )
    args = parser.parse_args()
    raise SystemExit(verify_directory(args.data_dir, args.datasets))


if __name__ == "__main__":
    main()
