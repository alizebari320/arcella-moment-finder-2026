#!/usr/bin/env python3
"""Provision the reviewed model artifacts once, or verify local copies offline."""

import argparse
import json
from dataclasses import dataclass
from hashlib import file_digest, sha1
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


@dataclass(frozen=True)
class Model:
    option: str
    directory: str
    repo: str
    revision: str
    license: str
    files: dict[str, str]


# Git-LFS SHA-256 for large files; Hub Git blob IDs for small metadata files.
MODELS = (
    Model("siglip", "siglip2-base-patch16-224", "onnx-community/siglip2-base-patch16-224-ONNX",
          "ba1f3b0843f24bc5417d38e19c37b287d719b2f4", "Apache-2.0", {
              "config.json": "ac5e7dec175d4aa9b1ddb03e344867300f6a6451",
              "preprocessor_config.json": "2e52d8e8492b5c496ae04c37bfa09760469fb18b",
              "special_tokens_map.json": "8d6368f7e735fbe4781bf6e956b7c6ad0586df80",
              "tokenizer_config.json": "13fe208e5d89fb8ffd88805e79b35fe37069108b",
              "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
              "onnx/text_model_int8.onnx": "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
              "onnx/vision_model_int8.onnx": "0dd31785a2713f1113ef2272472165c69d580473dae38d7b47568ac587795e70",
          }),
    Model("whisper", "faster-whisper-small", "Systran/faster-whisper-small",
          "536b0662742c02347bc0e980a01041f333bce120", "MIT", {
              "config.json": "e5047537059bd8f182d9ca64c470201585015187",
              "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
              "tokenizer.json": "7818adb6de9fa3064d3ff81226fdd675be1f6344",
              "vocabulary.txt": "c9074644d9d1205686f16d411564729461324b75",
          }),
    Model("subject", "yolox-nano", "Megvii-BaseDetection/YOLOX", "0.1.1rc0", "Apache-2.0", {
        "yolox_nano.onnx": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    }),
    Model("objects", "yolox-small", "Megvii-BaseDetection/YOLOX", "0.1.1rc0", "Apache-2.0", {
        "yolox_s.onnx": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    }),
    Model("refiner", "rtdetr-v2-r18", "onnx-community/rtdetr_v2_r18vd-ONNX",
          "936f90b6a476c6da4dfe053fc521af55285976ba", "Apache-2.0", {
              "onnx/model_uint8.onnx": "4b839c46187b77fc620c770de0be6790637b98afde9b386232b0fcf74382eb3c",
           }),
    Model("grounding", "grounding-dino-tiny", "onnx-community/grounding-dino-tiny-ONNX",
          "ff690b0a8050566c290287545bd059350f3e9096", "Apache-2.0", {
              "onnx/model_uint8.onnx": "70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9",
              "tokenizer.json": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
          }),
    Model("bge", "bge-m3", "onnx-community/bge-m3-ONNX", "25b9af8e87a38eb120cfe87125383677b9cd309e", "MIT", {
        "config.json": "18da4202942b3c4780a8f04d8f1c1263eab9544b",
        "special_tokens_map.json": "b1879d702821e753ffe4245048eee415d54a9385",
        "tokenizer_config.json": "95bd7c849ee6a47d5c92805af18d187239c1ba4a",
        "tokenizer.json": "249df0778f236f6ece390de0de746838ef25b9d6954b68c2ee71249e0a9d8fd4",
        "onnx/model_int8.onnx": "2237f770aad5c71bbc1fc2d361a57f9a37400574cc9eff32626f0cdb49234730",
    }),
)


def matches(path: Path, expected: str) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    with path.open("rb") as file:
        if len(expected) == 64:
            return file_digest(file, "sha256").hexdigest() == expected
        digest = sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
        return file_digest(file, lambda: digest).hexdigest() == expected


def download(model: Model, filename: str, expected: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [get] {model.repo}@{model.revision}/{filename}", flush=True)
    with TemporaryDirectory(dir=target.parent, prefix=".download-") as staging:
        if model.option in {"subject", "objects"}:
            source = Path(staging) / filename
            url = f"https://github.com/{model.repo}/releases/download/{model.revision}/{filename}"
            with urlopen(url, timeout=90) as response, source.open("wb") as output:
                copyfileobj(response, output)
        else:
            from huggingface_hub import hf_hub_download

            source = Path(hf_hub_download(repo_id=model.repo, revision=model.revision,
                                          filename=filename, local_dir=staging))
        if not matches(source, expected):
            raise RuntimeError(f"Downloaded artifact failed verification: {model.directory}/{filename}")
        source.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-bge", action="store_true", help="omit the legacy index encoder")
    parser.add_argument("--skip-subject", action="store_true", help="omit the Show subject detector")
    parser.add_argument("--skip-refiner", action="store_true", help="omit the optional RT-DETRv2 detector")
    parser.add_argument("--skip-objects", action="store_true", help="omit the chronological object detector")
    parser.add_argument("--skip-grounding", action="store_true", help="omit the optional Grounding DINO detector")
    parser.add_argument("--check", action="store_true", help="verify local files without downloading")
    args = parser.parse_args(argv)
    root = Path(args.models_dir).expanduser().resolve()
    print(f"Models: {root}")

    failures = []
    entries = []
    for model in MODELS:
        if getattr(args, f"skip_{model.option}") or (model.option == "refiner" and args.skip_subject):
            continue
        print(f"[{model.directory}] {model.license} · {model.revision}")
        for filename, digest in model.files.items():
            path = root / model.directory / filename
            if not matches(path, digest):
                if args.check:
                    failures.append(str(path.relative_to(root)))
                    continue
                download(model, filename, digest, path)
            entries.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                            "repo": model.repo, "revision": model.revision, "license": model.license,
                            "sha256" if len(digest) == 64 else "git_blob": digest})

    if failures:
        print("Missing or checksum mismatch:", *failures, sep="\n  ")
        return 1
    if not args.check and entries:
        (root / "MANIFEST.json").write_text(json.dumps({"root": str(root), "files": entries}, indent=2),
                                             encoding="utf-8")
    total = sum(entry["bytes"] for entry in entries)
    print(f"Verified {len(entries)} files ({total / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
