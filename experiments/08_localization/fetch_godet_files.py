"""Download the sentence list and the steering-vector prompt pairs of Godet's localization experiment (github.com/victorgodet/
llm-experiments, commit 950bb30) into this folder as godet_sentences.txt and godet_prompts.txt, and check their SHA-256.
They are not copied into this repository because the upstream repository carries no licence.

    python fetch_godet_files.py
"""
import hashlib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/victorgodet/llm-experiments/950bb30/"
FILES = {  # upstream name -> (local name, sha256)
    "sentences.txt": ("godet_sentences.txt", "cfef00daa4f8dabdc38029d7285e94305648dba1590fb0d445feeb108039afb9"),
    "prompts.txt": ("godet_prompts.txt", "dc3901ea5f3ea40066381b48411a1f55283077ca88844a03a7f68265835e0bd2"),
}


def main():
    for src, (dst, sha) in FILES.items():
        data = urllib.request.urlopen(BASE + src, timeout=60).read()
        got = hashlib.sha256(data).hexdigest()
        assert got == sha, f"{src}: sha256 {got} != expected {sha}"
        (HERE / dst).write_bytes(data)
        print(f"{dst}: {len(data.splitlines())} lines, sha256 ok")


if __name__ == "__main__":
    main()
