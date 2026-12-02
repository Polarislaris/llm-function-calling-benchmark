"""Shared code. All scripts import from here, so every config uses the same logic.

  data.py     clean xLAM, make splits, pick the 3 few-shot demos
  prompts.py  the one prompt format (inference and LoRA training)
  parse.py    raw model text -> function call (strict / lenient)
  metrics.py  the 5 metrics from the proposal
"""
