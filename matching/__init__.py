"""Preference match scores for an adults-only dating app."""

from matching.onboarding import Member, Onboarding
from matching.schema import CATEGORIES, DIMENSIONS, MIN_AGE, Profile, split_importance
from matching.score import MatchResult, score_pair

__all__ = [
    "CATEGORIES",
    "DIMENSIONS",
    "MIN_AGE",
    "split_importance",
    "MatchResult",
    "Member",
    "Onboarding",
    "Profile",
    "score_pair",
]
