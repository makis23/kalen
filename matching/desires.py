"""Consensual adult sexual-preference tags.

Each tag is something a person can say they are looking for, open to, or
unwilling to do. The scorer never treats a hard limit as optional, and it
never accepts a tag outside this list. Nothing here is a minor, a non-consensual
act, or a paid arrangement.
"""

from __future__ import annotations

# Single-choice: what they want sex to be like.
PACE = ("occasional", "regular", "frequent")
MEANING = ("emotional", "physical", "both")
LEADERSHIP = ("i_take_the_lead", "they_take_the_lead", "trade_who_leads")

# Multi-select style tags. Same tag on both sides satisfies the want.
STYLE_TAGS = (
    "affectionate",
    "passionate",
    "playful",
    "slow_and_sensual",
    "rough_when_agreed",
    "oral",
    "toys",
    "roleplay",
    "long_sessions",
    "try_new_things",
    "keep_it_familiar",
    "dirty_talk",
    "massage",
    "aftercare",
    "light_bondage",
    "spontaneous",
    "planned",
)

STYLE_TAG_SET = frozenset(STYLE_TAGS)

LABELS = {
    "occasional": "Occasionally",
    "regular": "A regular part of the relationship",
    "frequent": "Often",
    "emotional": "Sex tied to emotional closeness",
    "physical": "Sex focused on physical sensation",
    "both": "Both closeness and sensation",
    "i_take_the_lead": "I take the lead",
    "they_take_the_lead": "They take the lead",
    "trade_who_leads": "We trade who leads",
    "affectionate": "Affectionate sex",
    "passionate": "Passionate, high-energy sex",
    "playful": "Playful sex",
    "slow_and_sensual": "Slow, unhurried sex",
    "rough_when_agreed": "Rougher sex, only when both agree",
    "oral": "Oral sex",
    "toys": "Using toys",
    "roleplay": "Roleplay",
    "long_sessions": "Long sessions",
    "try_new_things": "Trying new things together",
    "keep_it_familiar": "Sticking with what already works",
    "dirty_talk": "Talking during sex",
    "massage": "Massage as part of sex",
    "aftercare": "Cuddling and checking in afterwards",
    "light_bondage": "Light bondage, agreed in advance",
    "spontaneous": "Spontaneous sex",
    "planned": "Sex we plan for",
}

# How well two pace answers fit. Same answer is 1.
PACE_FIT = {
    ("occasional", "occasional"): 1.0,
    ("occasional", "regular"): 0.55,
    ("occasional", "frequent"): 0.15,
    ("regular", "regular"): 1.0,
    ("regular", "frequent"): 0.7,
    ("frequent", "frequent"): 1.0,
}

MEANING_FIT = {
    ("emotional", "emotional"): 1.0,
    ("emotional", "physical"): 0.35,
    ("emotional", "both"): 0.8,
    ("physical", "physical"): 1.0,
    ("physical", "both"): 0.8,
    ("both", "both"): 1.0,
}

# Complementary roles fit. Two people who both need to lead do not.
LEADERSHIP_FIT = {
    ("i_take_the_lead", "i_take_the_lead"): 0.2,
    ("i_take_the_lead", "they_take_the_lead"): 1.0,
    ("i_take_the_lead", "trade_who_leads"): 0.85,
    ("they_take_the_lead", "they_take_the_lead"): 0.2,
    ("they_take_the_lead", "trade_who_leads"): 0.85,
    ("trade_who_leads", "trade_who_leads"): 1.0,
}


def _lookup(table: dict[tuple[str, str], float], left: str, right: str) -> float:
    if (left, right) in table:
        return table[(left, right)]
    return table[(right, left)]


def pace_fit(left: str, right: str) -> float:
    return _lookup(PACE_FIT, left, right)


def meaning_fit(left: str, right: str) -> float:
    return _lookup(MEANING_FIT, left, right)


def leadership_fit(left: str, right: str) -> float:
    return _lookup(LEADERSHIP_FIT, left, right)
