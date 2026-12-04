"""Match percentage from both people's category budgets.

Each person splits 100 points across five categories, then splits each
category's points across the specific answers inside it. A part worth 2
points is 2% of that person's score. The part's contribution is those
points times how well the other person fits. The published percentage is
the harmonic mean of the two personal scores, so a pair looks strong only
when both would be satisfied by the points they assigned.

Gender is always a gate. Age and distance hide a pair only when that
person has turned on the dealbreaker under the slider. With the
dealbreaker off, someone slightly outside the range can still be shown.
Height, education, and income are range sliders and stay weights. A sexual
hard limit stays on even when every sex factor is given 0 points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from typing import Mapping

from matching.desires import leadership_fit, meaning_fit, pace_fit
from matching.schema import (
    CANNABIS,
    CATEGORY_OF,
    DIMENSIONS,
    DRINKING,
    EDUCATION_RANK,
    FINANCIAL_RANK,
    MAX_HEIGHT_CM,
    MIN_HEIGHT_CM,
    SMOKING,
    SOCIAL_MEDIA,
    WORKOUT,
    Profile,
)

# Same goal is 1. Nearby intentions stay high. Long-term versus a fling stays low.
_GOAL_FIT = {
    ("long_term", "long_term"): 1.0,
    ("long_term", "long_term_open_to_short"): 0.85,
    ("long_term", "short_term_open_to_long"): 0.45,
    ("long_term", "short_term"): 0.15,
    ("long_term", "new_friends"): 0.25,
    ("long_term", "still_figuring_out"): 0.55,
    ("long_term_open_to_short", "long_term_open_to_short"): 1.0,
    ("long_term_open_to_short", "short_term_open_to_long"): 0.75,
    ("long_term_open_to_short", "short_term"): 0.4,
    ("long_term_open_to_short", "new_friends"): 0.3,
    ("long_term_open_to_short", "still_figuring_out"): 0.6,
    ("short_term_open_to_long", "short_term_open_to_long"): 1.0,
    ("short_term_open_to_long", "short_term"): 0.8,
    ("short_term_open_to_long", "new_friends"): 0.35,
    ("short_term_open_to_long", "still_figuring_out"): 0.65,
    ("short_term", "short_term"): 1.0,
    ("short_term", "new_friends"): 0.4,
    ("short_term", "still_figuring_out"): 0.55,
    ("new_friends", "new_friends"): 1.0,
    ("new_friends", "still_figuring_out"): 0.5,
    ("still_figuring_out", "still_figuring_out"): 0.7,
}

# Same plan is 1. Wanting children and ruling them out stays low.
_FAMILY_FIT = {
    ("wants_kids", "wants_kids"): 1.0,
    ("wants_kids", "does_not_want_kids"): 0.15,
    ("wants_kids", "has_kids_wants_more"): 0.85,
    ("wants_kids", "has_kids_no_more"): 0.25,
    ("wants_kids", "not_sure"): 0.55,
    ("does_not_want_kids", "does_not_want_kids"): 1.0,
    ("does_not_want_kids", "has_kids_wants_more"): 0.2,
    ("does_not_want_kids", "has_kids_no_more"): 0.75,
    ("does_not_want_kids", "not_sure"): 0.5,
    ("has_kids_wants_more", "has_kids_wants_more"): 1.0,
    ("has_kids_wants_more", "has_kids_no_more"): 0.4,
    ("has_kids_wants_more", "not_sure"): 0.55,
    ("has_kids_no_more", "has_kids_no_more"): 1.0,
    ("has_kids_no_more", "not_sure"): 0.55,
    ("not_sure", "not_sure"): 0.7,
}

# Monogamy against polyamory stays low. Neighbouring open arrangements stay high.
_TYPE_FIT = {
    ("monogamy", "monogamy"): 1.0,
    ("monogamy", "open_to_exploring"): 0.55,
    ("monogamy", "open_relationship"): 0.3,
    ("monogamy", "ethical_non_monogamy"): 0.25,
    ("monogamy", "polyamory"): 0.15,
    ("open_to_exploring", "open_to_exploring"): 1.0,
    ("open_to_exploring", "open_relationship"): 0.75,
    ("open_to_exploring", "ethical_non_monogamy"): 0.7,
    ("open_to_exploring", "polyamory"): 0.6,
    ("open_relationship", "open_relationship"): 1.0,
    ("open_relationship", "ethical_non_monogamy"): 0.8,
    ("open_relationship", "polyamory"): 0.7,
    ("ethical_non_monogamy", "ethical_non_monogamy"): 1.0,
    ("ethical_non_monogamy", "polyamory"): 0.85,
    ("polyamory", "polyamory"): 1.0,
}

_ANIMAL_PETS = frozenset(
    {"dog", "cat", "reptile", "amphibian", "bird", "fish", "rabbit", "hamster", "turtle", "all_the_pets", "other"}
)


@dataclass(frozen=True)
class DimensionScore:
    dimension: str
    fit: float
    weight: int
    share: float
    category: str = ""

    @property
    def contribution(self) -> float:
        return self.share * self.fit


@dataclass(frozen=True)
class MatchResult:
    eligible: bool
    match_pct: float | None
    score_for_first: float | None
    score_for_second: float | None
    block_reasons: tuple[str, ...] = ()
    breakdown_for_first: tuple[DimensionScore, ...] = field(default_factory=tuple)
    breakdown_for_second: tuple[DimensionScore, ...] = field(default_factory=tuple)


def score_pair(first: Profile, second: Profile) -> MatchResult:
    """Return eligibility and a 0–100 match percentage for two adults."""
    reasons = _block_reasons(first, second)
    if reasons:
        return MatchResult(False, None, None, None, tuple(reasons))

    components_first = _components(first, second)
    components_second = _components(second, first)
    score_first, breakdown_first = _personal_score(first, components_first)
    score_second, breakdown_second = _personal_score(second, components_second)
    match = _harmonic(score_first, score_second)
    return MatchResult(
        True,
        100.0 * match,
        100.0 * score_first,
        100.0 * score_second,
        (),
        breakdown_first,
        breakdown_second,
    )


def _block_reasons(first: Profile, second: Profile) -> list[str]:
    reasons: list[str] = []
    if second.gender not in first.seeking_genders or first.gender not in second.seeking_genders:
        reasons.append("gender_mismatch")
    if first.age_is_dealbreaker and not _age_inside(first, second.age):
        reasons.append("age_outside_first_dealbreaker")
    if second.age_is_dealbreaker and not _age_inside(second, first.age):
        reasons.append("age_outside_second_dealbreaker")
    distance = _distance_km(first, second)
    if distance is not None:
        if first.distance_is_dealbreaker and first.max_distance_km is not None and distance > first.max_distance_km:
            reasons.append("distance_outside_first_dealbreaker")
        if second.distance_is_dealbreaker and second.max_distance_km is not None and distance > second.max_distance_km:
            reasons.append("distance_outside_second_dealbreaker")
    blocked = (first.hard_limits & second.looking_for_sex) | (second.hard_limits & first.looking_for_sex)
    for tag in sorted(blocked):
        reasons.append(f"hard_limit:{tag}")
    return reasons


def _age_inside(seeker: Profile, age: int) -> bool:
    return seeker.age_min <= age <= seeker.age_max


def _components(seeker: Profile, other: Profile) -> dict[str, float | None]:
    return {
        "closeness": _scale_fit(seeker.closeness, other.closeness, "often"),
        "reassurance": _scale_fit(seeker.reassurance, other.reassurance, "steady"),
        "repair": _scale_fit(seeker.repair, other.repair, "either"),
        "communication_style": _communication_fit(seeker.communication_style, other.communication_style),
        "love_style": _same_or_half(seeker.love_style, other.love_style, 0.55),
        "interests": _interests_fit(seeker, other),
        "pets": _pets_fit(seeker, other),
        "personality_type": _same_or_half(seeker.personality_type, other.personality_type, 0.5),
        "zodiac": _same_or_half(seeker.zodiac, other.zodiac, 0.5),
        "height": _height_fit(seeker, other),
        "workout": _ordered_fit(seeker.lifestyle.get("workout"), other.lifestyle.get("workout"), WORKOUT),
        "sleep": _scale_fit(seeker.lifestyle.get("sleep"), other.lifestyle.get("sleep"), "in_a_spectrum"),
        "drinking": _ordered_fit(seeker.lifestyle.get("drinking"), other.lifestyle.get("drinking"), DRINKING),
        "smoking": _ordered_fit(seeker.lifestyle.get("smoking"), other.lifestyle.get("smoking"), SMOKING),
        "cannabis": _ordered_fit(seeker.lifestyle.get("cannabis"), other.lifestyle.get("cannabis"), CANNABIS),
        "social_media": _ordered_fit(
            seeker.lifestyle.get("social_media"), other.lifestyle.get("social_media"), SOCIAL_MEDIA
        ),
        "dietary": _diet_fit(seeker.lifestyle.get("dietary"), other.lifestyle.get("dietary")),
        "sex_pace": _named_fit(seeker.sex_pace, other.sex_pace, pace_fit),
        "sex_meaning": _named_fit(seeker.sex_meaning, other.sex_meaning, meaning_fit),
        "sex_leadership": _named_fit(seeker.sex_leadership, other.sex_leadership, leadership_fit),
        "sex_interests": _sex_interests_fit(seeker, other),
        "income": _income_fit(seeker, other),
        "money_habits": _scale_fit(seeker.money_habit, other.money_habit, "balance"),
        "education": _education_fit(seeker, other),
        "family_plans": _table_fit(seeker.family_plans, other.family_plans, _FAMILY_FIT),
        "relationship_intention": _goal_fit(seeker, other),
        "relationship_type": _table_fit(seeker.relationship_type, other.relationship_type, _TYPE_FIT),
        "age": _age_fit(seeker, other.age),
        "distance": _distance_fit(seeker, other),
        "languages": _languages_fit(seeker, other),
    }


def _personal_score(
    person: Profile,
    components: Mapping[str, float | None],
) -> tuple[float, tuple[DimensionScore, ...]]:
    scored = []
    for name in DIMENSIONS:
        points = int(person.importance[name])
        fit = components.get(name)
        if points <= 0 or fit is None:
            continue
        scored.append((name, points, fit))
    if not scored:
        return 0.0, ()
    breakdown = tuple(
        DimensionScore(
            dimension=name,
            fit=fit,
            weight=points,
            share=points / 100.0,
            category=CATEGORY_OF[name],
        )
        for name, points, fit in scored
    )
    score = sum(item.contribution for item in breakdown)
    return score, breakdown


def _harmonic(left: float, right: float) -> float:
    if left <= 0.0 or right <= 0.0:
        return 0.0
    return 2.0 * left * right / (left + right)


def _distance_km(first: Profile, second: Profile) -> float | None:
    if None in (first.latitude, first.longitude, second.latitude, second.longitude):
        return None
    return _haversine_km(first.latitude, first.longitude, second.latitude, second.longitude)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    phi1, phi2 = radians(lat1), radians(lat2)
    d_phi = radians(lat2 - lat1)
    d_lambda = radians(lon2 - lon1)
    a = sin(d_phi / 2.0) ** 2 + cos(phi1) * cos(phi2) * sin(d_lambda / 2.0) ** 2
    return 2.0 * earth_radius_km * asin(sqrt(a))


def _age_fit(seeker: Profile, age: int) -> float:
    """1 at the middle of the preferred range, falling off outside it."""
    if _age_inside(seeker, age):
        half_span = max((seeker.age_max - seeker.age_min) / 2.0, 1.0)
        midpoint = (seeker.age_min + seeker.age_max) / 2.0
        closeness = 1.0 - abs(age - midpoint) / half_span
        return 0.75 + 0.25 * closeness
    years_outside = (seeker.age_min - age) if age < seeker.age_min else (age - seeker.age_max)
    return 1.0 / (1.0 + years_outside)


def _distance_fit(seeker: Profile, other: Profile) -> float | None:
    if seeker.max_distance_km is None:
        return None
    distance = _distance_km(seeker, other)
    if distance is None:
        return None
    if distance <= seeker.max_distance_km:
        return 1.0 - 0.25 * (distance / seeker.max_distance_km)
    overshoot = (distance - seeker.max_distance_km) / seeker.max_distance_km
    return max(0.0, 1.0 - overshoot)


def _income_fit(seeker: Profile, other: Profile) -> float | None:
    """Range slider on the five income steps. Outside the range, each step lowers the fit.

    With no range, equal incomes score 1 and each step apart costs a quarter.
    """
    if other.finances is None:
        return None
    other_rank = FINANCIAL_RANK[other.finances]
    if seeker.finances_minimum is None and seeker.finances_maximum is None:
        if seeker.finances is None:
            return None
        steps = abs(FINANCIAL_RANK[seeker.finances] - other_rank)
        return 1.0 - steps / (len(FINANCIAL_RANK) - 1)
    low = 0 if seeker.finances_minimum is None else FINANCIAL_RANK[seeker.finances_minimum]
    high = len(FINANCIAL_RANK) - 1 if seeker.finances_maximum is None else FINANCIAL_RANK[seeker.finances_maximum]
    return _band_fit(other_rank, low, high, 1.0)


def _education_fit(seeker: Profile, other: Profile) -> float | None:
    if other.education is None:
        return None
    other_rank = EDUCATION_RANK[other.education]
    if seeker.education_min is None and seeker.education_max is None:
        if seeker.education is None:
            return None
        steps = abs(EDUCATION_RANK[seeker.education] - other_rank)
        return 1.0 - steps / (len(EDUCATION_RANK) - 1)
    low = 0 if seeker.education_min is None else EDUCATION_RANK[seeker.education_min]
    high = len(EDUCATION_RANK) - 1 if seeker.education_max is None else EDUCATION_RANK[seeker.education_max]
    return _band_fit(other_rank, low, high, 1.0)


def _height_fit(seeker: Profile, other: Profile) -> float | None:
    if other.height_cm is None:
        return None
    if seeker.height_min_cm is None and seeker.height_max_cm is None:
        return None
    low = MIN_HEIGHT_CM if seeker.height_min_cm is None else seeker.height_min_cm
    high = MAX_HEIGHT_CM if seeker.height_max_cm is None else seeker.height_max_cm
    return _band_fit(other.height_cm, low, high, 5.0)


def _band_fit(value: float, low: float, high: float, step: float) -> float:
    """1 at the middle of a slider range, falling off for each step outside it."""
    if low <= value <= high:
        half_span = max((high - low) / 2.0, step)
        midpoint = (low + high) / 2.0
        closeness = 1.0 - abs(value - midpoint) / half_span
        return 0.75 + 0.25 * closeness
    outside = (low - value) if value < low else (value - high)
    return 1.0 / (1.0 + outside / step)


def _ordered_fit(left: str | None, right: str | None, scale: tuple[str, ...]) -> float | None:
    """Same answer is 1. The two ends of the slider land at 0.25."""
    if left is None or right is None:
        return None
    span = len(scale) - 1
    gap = abs(scale.index(left) - scale.index(right))
    return 1.0 - 0.75 * (gap / span)


def _same_or_half(left: str | None, right: str | None, different: float) -> float | None:
    if left is None or right is None:
        return None
    if left == right:
        return 1.0
    return different


def _communication_fit(left: str | None, right: str | None) -> float | None:
    if left is None or right is None:
        return None
    if left == right:
        return 1.0
    pair = frozenset({left, right})
    if pair in {
        frozenset({"phone_caller", "video_chatter"}),
        frozenset({"phone_caller", "better_in_person"}),
        frozenset({"video_chatter", "better_in_person"}),
    }:
        return 0.75
    if pair in {frozenset({"big_texter", "bad_texter"}), frozenset({"big_texter", "better_in_person"})}:
        return 0.35
    return 0.55


def _pets_fit(seeker: Profile, other: Profile) -> float | None:
    if not seeker.pets or not other.pets:
        return None
    if ("allergic" in seeker.pets and other.pets & _ANIMAL_PETS) or (
        "allergic" in other.pets and seeker.pets & _ANIMAL_PETS
    ):
        return 0.2
    shared = seeker.pets & other.pets
    return len(shared) / len(seeker.pets | other.pets)


def _interests_fit(seeker: Profile, other: Profile) -> float | None:
    if not seeker.interests or not other.interests:
        return None
    met = sum(1 for interest in seeker.interests if interest in other.interests)
    return met / len(seeker.interests)


def _languages_fit(seeker: Profile, other: Profile) -> float | None:
    if not seeker.languages or not other.languages:
        return None
    return 1.0 if seeker.languages & other.languages else 0.0


def _diet_fit(left: str | None, right: str | None) -> float | None:
    if left is None or right is None:
        return None
    if left == right:
        return 1.0
    if "other" in (left, right):
        return 0.6
    plant_to_meat = ("vegan", "vegetarian", "pescatarian", "omnivore", "carnivore")
    if left in plant_to_meat and right in plant_to_meat:
        gap = abs(plant_to_meat.index(left) - plant_to_meat.index(right))
        return 1.0 - 0.75 * (gap / (len(plant_to_meat) - 1))
    if frozenset({left, right}) == frozenset({"kosher", "halal"}):
        return 0.7
    religious = left if left in ("kosher", "halal") else right
    other = right if religious == left else left
    if other in ("vegan", "vegetarian", "pescatarian"):
        return 0.45
    if other == "omnivore":
        return 0.55
    if other == "carnivore":
        return 0.4
    return 0.5


def _table_fit(left: str | None, right: str | None, table: dict[tuple[str, str], float]) -> float | None:
    if left is None or right is None:
        return None
    pair = (left, right)
    if pair in table:
        return table[pair]
    return table[(pair[1], pair[0])]


def _named_fit(left: str | None, right: str | None, table):
    if left is None or right is None:
        return None
    return table(left, right)


def _sex_interests_fit(seeker: Profile, other: Profile) -> float | None:
    if not seeker.looking_for_sex:
        return None
    met = sum(1 for tag in seeker.looking_for_sex if other.offers_sex(tag))
    return met / len(seeker.looking_for_sex)


def _scale_fit(left: str | None, right: str | None, middle: str) -> float | None:
    """Same answer is 1. The middle answer fits either end at 0.7. The two ends clash at 0.25."""
    if left is None or right is None:
        return None
    if left == right:
        return 1.0
    if middle in (left, right):
        return 0.7
    return 0.25


def _goal_fit(seeker: Profile, other: Profile) -> float | None:
    if seeker.relationship_goal is None or other.relationship_goal is None:
        return None
    pair = (seeker.relationship_goal, other.relationship_goal)
    if pair in _GOAL_FIT:
        return _GOAL_FIT[pair]
    return _GOAL_FIT[(pair[1], pair[0])]

