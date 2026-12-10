"""The label contract and customer scenario, shared by training, API and UI.

Pure Python -- no torch, no network -- so the UI tier can import it.
"""
from __future__ import annotations

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
N_CLASSES = len(CLASS_NAMES)

# Natural-language label descriptions used ONLY by the zero-shot baseline: the
# untuned base model embeds the text and each description, and picks the closest.
LABEL_DESCRIPTIONS = {
    "World": "world news about international politics, governments, elections, diplomacy, war and conflict",
    "Sports": "sports news about games, teams, players, matches, tournaments, scores and athletes",
    "Business": "business and finance news about companies, markets, stocks, earnings, the economy and trade",
    "Sci/Tech": "science and technology news about computers, software, the internet, research, space and gadgets",
}
