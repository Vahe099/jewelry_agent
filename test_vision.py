#!/usr/bin/env python3
"""
Test script for jewelry vision analysis.
Shows raw model response, then parsed JSON result.

Usage:
    python test_vision.py img1.jpg img2.jpg img3.jpg
"""
import json
import sys

from dotenv import load_dotenv

from agents.vision_analyzer import VisionAnalyzer
from core.config import load_config
from core.llm import OpenAIClient, get_llm_client


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("Usage: python test_vision.py img1.jpg img2.jpg img3.jpg")

    image_paths = sys.argv[1:]

    # ── Config & client ──────────────────────────────────────────────────────
    print("Config: agent.json")
    config = load_config("agent.json")
    print(f"  model_provider : {config.model_provider}")
    print(f"  model          : {config.model}")
    print(f"  temperature    : {config.temperature}")
    print(f"  max_tokens     : {config.max_tokens}")

    llm = get_llm_client(config)
    print(f"  client         : {type(llm).__name__}")

    if not isinstance(llm, OpenAIClient):
        sys.exit("ERROR: vision analysis requires model_provider 'openai'")

    print()

    # ── Images ───────────────────────────────────────────────────────────────
    print("Images:")
    for p in image_paths:
        print(f"  {p}")
    print()

    analyzer = VisionAnalyzer(llm, config.stages["analyzer"])
    data_urls = analyzer._encode_images(image_paths)
    print(f"Encoded {len(data_urls)} images (base64 data URLs ready)")
    print()

    # ── Model request ────────────────────────────────────────────────────────
    print("Sending request to model...")
    stage = config.stages["analyzer"]
    raw = llm.complete_with_images(
        system=stage.system_prompt,
        image_data_urls=data_urls,
        temperature=stage.temperature,
        max_tokens=stage.max_tokens,
    )

    print("=" * 60)
    print("RAW MODEL RESPONSE")
    print("=" * 60)
    print(raw)
    print()

    # ── Parse & validate ─────────────────────────────────────────────────────
    print("=" * 60)
    print("PARSED JSON RESULT")
    print("=" * 60)
    try:
        result = analyzer._parse_vision_response(raw)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except ValueError as exc:
        print(f"PARSE ERROR:\n{exc}")
        sys.exit(1)


if __name__ == "__main__":
    load_dotenv()
    main()
