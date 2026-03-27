"""Verify that make_gepa_evaluator works end-to-end on one AIME sample."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

from aime.aime_task import SEED_PROMPT, make_aime_spec
from common.bridge import make_gepa_evaluator


def main() -> int:
    print("Loading AIME spec...")
    spec = make_aime_spec()
    print(f"  Train: {len(spec.datasets.train)}, Val: {len(spec.datasets.validation)}, Test: {len(spec.datasets.test)}")

    print("\nCreating GEPA evaluator via bridge...")
    evaluator = make_gepa_evaluator(spec, model_name="openai/gpt-4.1-mini")

    example = spec.datasets.train[0]
    print(f"\nExample ID: {example.get('id', '?')}")
    print(f"Input (first 200 chars): {str(example.get('input', ''))[:200]}...")
    print(f"Target: {example.get('target', '?')}")

    print(f"\nCalling evaluator(seed_prompt, example)...")
    score, side_info = evaluator(SEED_PROMPT, example)

    print(f"\n--- Results ---")
    print(f"Score: {score}")
    print(f"Score name: {side_info.get('score_name')}")
    print(f"Score explanation: {side_info.get('score_explanation')}")
    print(f"Output (first 500 chars): {str(side_info.get('output_text', ''))[:500]}")
    if side_info.get("error"):
        print(f"Error: {side_info['error']}")
    if side_info.get("reference_solution"):
        print(f"Reference solution available: yes")

    print(f"\nBridge evaluator works! Returned (score={score}, side_info with {len(side_info)} keys)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
