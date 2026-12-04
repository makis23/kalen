"""Profile fields for the match percentage.

A person first splits 100 points across five categories. Opening a category
then splits that category's points across the specific answers inside it.
Status and resources at 25 means that whole category is 25% important to
them. Income at 2 inside it means income is 2 of those 25 points, which is
2% of the whole match.

The categories follow the ideal-partner model of Fletcher, Simpson, Thomas
and Giles (1999): warmth and trust, attraction and vitality, and status and
resources. Commitment is its own category because Joel, Eastwick and
colleagues (PNAS 2020) found perceived commitment to be the strongest
predictor of relationship quality across 43 couple studies. Age, distance,
and language are the practical Tinder discovery settings.

Age and distance sliders keep Tinder's dealbreaker switch. Income, height,
and education are range sliders that move the percentage only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from matching.desires import LEADERSHIP, MEANING, PACE, STYLE_TAG_SET

MIN_AGE = 18
MAX_AGE = 99
MIN_HEIGHT_CM = 120
MAX_HEIGHT_CM = 230
# Tinder's maximum-distance slider is 1 to 100 miles.
MIN_DISTANCE_KM = 1.609344
MAX_DISTANCE_KM = 160.9344

# Category, then the Tinder answers inside it. Leaf points in a category sum
# to that category's points. Category points sum to 100.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "warmth": (
        "closeness",
        "reassurance",
        "repair",
        "communication_style",
        "love_style",
        "interests",
        "pets",
        "personality_type",
        "zodiac",
    ),
    "vitality": (
        "height",
        "workout",
        "sleep",
        "drinking",
        "smoking",
        "cannabis",
        "social_media",
        "dietary",
        "sex_pace",
        "sex_meaning",
        "sex_leadership",
        "sex_interests",
    ),
    "status": (
        "income",
        "money_habits",
        "education",
        "family_plans",
    ),
    "commitment": (
        "relationship_intention",
        "relationship_type",
    ),
    "practical": (
        "age",
        "distance",
        "languages",
    ),
}

DIMENSIONS = tuple(leaf for leaves in CATEGORIES.values() for leaf in leaves)
CATEGORY_OF = {leaf: category for category, leaves in CATEGORIES.items() for leaf in leaves}

CATEGORY_LABELS = {
    "warmth": "Warmth and trust",
    "vitality": "Attraction and vitality",
    "status": "Status and resources",
    "commitment": "Commitment",
    "practical": "Age, distance, and language",
}

LEAF_LABELS = {
    "closeness": "How often they want contact",
    "reassurance": "Need for reassurance",
    "repair": "How they handle a disagreement",
    "communication_style": "Communication style",
    "love_style": "Love style",
    "interests": "Interests",
    "pets": "Pets",
    "personality_type": "Personality type",
    "zodiac": "Zodiac",
    "height": "Height",
    "workout": "Workout",
    "sleep": "Sleeping habits",
    "drinking": "Drinking",
    "smoking": "Smoking",
    "cannabis": "Cannabis",
    "social_media": "Social media",
    "dietary": "Diet",
    "sex_pace": "How often they want sex",
    "sex_meaning": "What sex is for",
    "sex_leadership": "Who leads in sex",
    "sex_interests": "What they want in sex",
    "income": "Income level",
    "money_habits": "Money habits",
    "education": "Education",
    "family_plans": "Family plans",
    "relationship_intention": "Relationship intention",
    "relationship_type": "Relationship type",
    "age": "Age",
    "distance": "Distance",
    "languages": "Languages",
}

FINANCIAL_LEVELS = ("struggling", "getting_by", "stable", "comfortable", "wealthy")
FINANCIAL_RANK = {level: index for index, level in enumerate(FINANCIAL_LEVELS)}

EDUCATION_LEVELS = (
    "high_school",
    "trade_school",
    "in_college",
    "undergraduate",
    "in_grad_school",
    "graduate",
)
EDUCATION_RANK = {level: index for index, level in enumerate(EDUCATION_LEVELS)}

# One answer each. The two ends clash. The middle answer fits either end partway.
CLOSENESS = ("daily", "often", "space")
REASSURANCE = ("need_reassurance", "steady", "self_reliant")
REPAIR = ("talk_now", "either", "space_first")
MONEY_HABITS = ("security", "balance", "enjoy_now")
SLEEP = ("early_bird", "in_a_spectrum", "night_owl")

COMMUNICATION_STYLES = ("big_texter", "phone_caller", "video_chatter", "bad_texter", "better_in_person")
LOVE_STYLES = ("thoughtful_gestures", "presents", "touch", "compliments", "time_together")
FAMILY_PLANS = (
    "wants_kids",
    "does_not_want_kids",
    "has_kids_wants_more",
    "has_kids_no_more",
    "not_sure",
)
RELATIONSHIP_TYPES = (
    "monogamy",
    "open_to_exploring",
    "open_relationship",
    "ethical_non_monogamy",
    "polyamory",
)
ZODIAC = (
    "aries",
    "taurus",
    "gemini",
    "cancer",
    "leo",
    "virgo",
    "libra",
    "scorpio",
    "sagittarius",
    "capricorn",
    "aquarius",
    "pisces",
)
PERSONALITY_TYPES = (
    "intj",
    "intp",
    "entj",
    "entp",
    "infj",
    "infp",
    "enfj",
    "enfp",
    "istj",
    "isfj",
    "estj",
    "esfj",
    "istp",
    "isfp",
    "estp",
    "esfp",
)
PETS = frozenset(
    {
        "dog",
        "cat",
        "reptile",
        "amphibian",
        "bird",
        "fish",
        "rabbit",
        "hamster",
        "turtle",
        "dont_have_but_love",
        "pet_free",
        "all_the_pets",
        "wants_a_pet",
        "allergic",
        "other",
    }
)

GENDERS = frozenset({"man", "woman", "nonbinary"})

RELATIONSHIP_GOALS = frozenset(
    {
        "long_term",
        "long_term_open_to_short",
        "short_term_open_to_long",
        "short_term",
        "new_friends",
        "still_figuring_out",
    }
)

# Ordered answers used by the range and distance fits.
# Ordinary profile choices. Short labels such as these are not taken from anyone's help text.
# Drinking and smoking run from none to most, which is the order the fit uses.
DRINKING = ("sober", "sober_curious", "not_for_me", "special_occasions", "socially_on_weekends", "most_nights")
SMOKING = ("non_smoker", "trying_to_quit", "smoker_when_drinking", "social_smoker", "smoker")
WORKOUT = ("never", "sometimes", "often", "every_day")
CANNABIS = ("never", "sometimes", "socially", "often")
SOCIAL_MEDIA = ("off_the_grid", "passive_scroller", "socially_active", "influencer_status")
DIETARY = ("vegan", "vegetarian", "pescatarian", "kosher", "halal", "carnivore", "omnivore", "other")

LIFESTYLE = {
    "drinking": frozenset(DRINKING),
    "smoking": frozenset(SMOKING),
    "workout": frozenset(WORKOUT),
    "cannabis": frozenset(CANNABIS),
    "sleep": frozenset(SLEEP),
    "social_media": frozenset(SOCIAL_MEDIA),
    "dietary": frozenset(DIETARY),
}


def _proxy(mapping: Mapping[str, int] | Mapping[str, str]) -> MappingProxyType:
    return MappingProxyType(dict(mapping))


def _even_importance() -> dict[str, int]:
    """Split 100 points across every specific factor as evenly as integers allow."""
    base, extra = divmod(100, len(DIMENSIONS))
    return {name: base + (1 if index < extra else 0) for index, name in enumerate(DIMENSIONS)}


def _points(raw: Mapping[str, int], allowed: Mapping[str, object] | tuple[str, ...], label: str) -> dict[str, int]:
    names = tuple(allowed)
    points = {name: 0 for name in names}
    for name, weight in raw.items():
        if name not in points:
            raise ValueError(f"unknown {label} {name}")
        if type(weight) is not int or weight < 0 or weight > 100:
            raise ValueError(f"importance for {name} must be a whole number of points from 0 to 100")
        points[name] = weight
    return points


def split_importance(
    categories: Mapping[str, int],
    within: Mapping[str, Mapping[str, int]],
) -> dict[str, int]:
    """Turn a category split, then the split inside each category, into leaf points.

    Category points sum to 100. The parts inside a category sum to that
    category's points. Income at 2 inside a status category of 25 is stored
    as 2 points on income.
    """
    category_points = _points(categories, CATEGORIES, "importance category")
    total = sum(category_points.values())
    if total != 100:
        raise ValueError(f"category weights must sum to 100, got {total}")

    leaves = {name: 0 for name in DIMENSIONS}
    seen: set[str] = set()
    for category, parts in within.items():
        if category not in CATEGORIES:
            raise ValueError(f"unknown importance category {category}")
        seen.add(category)
        allowed = CATEGORIES[category]
        part_points = _points(parts, allowed, f"factor inside {category}")
        part_total = sum(part_points.values())
        expected = category_points[category]
        if part_total != expected:
            label = CATEGORY_LABELS[category]
            raise ValueError(
                f"{label} is {expected}% important to this person, and the parts inside it sum to {part_total}"
            )
        leaves.update(part_points)
    missing = [CATEGORY_LABELS[name] for name, points in category_points.items() if points > 0 and name not in seen]
    if missing:
        raise ValueError(f"split the points inside {', '.join(missing)}")
    return leaves


@dataclass(frozen=True)
class Profile:
    """One adult's stated preferences. Age under 18 is rejected."""

    user_id: str
    age: int
    gender: str
    seeking_genders: frozenset[str]
    age_min: int = MIN_AGE
    age_max: int = MAX_AGE
    age_is_dealbreaker: bool = False
    latitude: float | None = None
    longitude: float | None = None
    max_distance_km: float | None = None
    distance_is_dealbreaker: bool = False
    languages: frozenset[str] = field(default_factory=frozenset)
    interests: frozenset[str] = field(default_factory=frozenset)
    relationship_goal: str | None = None
    relationship_type: str | None = None
    lifestyle: Mapping[str, str] = field(default_factory=lambda: _proxy({}))
    sex_pace: str | None = None
    sex_meaning: str | None = None
    sex_leadership: str | None = None
    looking_for_sex: frozenset[str] = field(default_factory=frozenset)
    open_to_sex: frozenset[str] = field(default_factory=frozenset)
    hard_limits: frozenset[str] = field(default_factory=frozenset)
    finances: str | None = None
    finances_minimum: str | None = None
    finances_maximum: str | None = None
    finances_is_dealbreaker: bool = False
    education: str | None = None
    education_min: str | None = None
    education_max: str | None = None
    height_cm: int | None = None
    height_min_cm: int | None = None
    height_max_cm: int | None = None
    family_plans: str | None = None
    communication_style: str | None = None
    love_style: str | None = None
    personality_type: str | None = None
    zodiac: str | None = None
    pets: frozenset[str] = field(default_factory=frozenset)
    closeness: str | None = None
    reassurance: str | None = None
    repair: str | None = None
    money_habit: str | None = None
    importance: Mapping[str, int] = field(default_factory=lambda: _proxy(_even_importance()))

    def __post_init__(self) -> None:
        if not isinstance(self.age, int) or self.age < MIN_AGE or self.age > MAX_AGE:
            raise ValueError(f"age must be an integer from {MIN_AGE} to {MAX_AGE}")
        if self.gender not in GENDERS:
            raise ValueError(f"gender must be one of {sorted(GENDERS)}")
        unknown = set(self.seeking_genders) - GENDERS
        if unknown or not self.seeking_genders:
            raise ValueError("seeking_genders must be a non-empty subset of man, woman, nonbinary")
        if self.age_min < MIN_AGE or self.age_max > MAX_AGE or self.age_min > self.age_max:
            raise ValueError(f"age range must sit inside {MIN_AGE}..{MAX_AGE}")
        if self.max_distance_km is not None and not MIN_DISTANCE_KM <= self.max_distance_km <= MAX_DISTANCE_KM:
            raise ValueError("maximum distance must be from 1 to 100 miles")
        _height("height_cm", self.height_cm)
        _height("height_min_cm", self.height_min_cm)
        _height("height_max_cm", self.height_max_cm)
        if (
            self.height_min_cm is not None
            and self.height_max_cm is not None
            and self.height_min_cm > self.height_max_cm
        ):
            raise ValueError("height range minimum must be at or below the maximum")
        if self.relationship_goal is not None and self.relationship_goal not in RELATIONSHIP_GOALS:
            raise ValueError(f"unknown relationship goal {self.relationship_goal}")
        _choice("relationship_type", self.relationship_type, RELATIONSHIP_TYPES)
        _choice("family_plans", self.family_plans, FAMILY_PLANS)
        _choice("communication_style", self.communication_style, COMMUNICATION_STYLES)
        _choice("love_style", self.love_style, LOVE_STYLES)
        _choice("personality_type", self.personality_type, PERSONALITY_TYPES)
        _choice("zodiac", self.zodiac, ZODIAC)
        unknown_pets = set(self.pets) - PETS
        if unknown_pets:
            raise ValueError(f"unknown pets: {sorted(unknown_pets)}")
        lifestyle = dict(self.lifestyle)
        for category, choice in lifestyle.items():
            allowed = LIFESTYLE.get(category)
            if allowed is None or choice not in allowed:
                raise ValueError(f"unknown lifestyle answer {category}={choice}")
        object.__setattr__(self, "lifestyle", _proxy(lifestyle))
        _choice("sex_pace", self.sex_pace, PACE)
        _choice("sex_meaning", self.sex_meaning, MEANING)
        _choice("sex_leadership", self.sex_leadership, LEADERSHIP)
        for label, tags in (
            ("looking_for_sex", self.looking_for_sex),
            ("open_to_sex", self.open_to_sex),
            ("hard_limits", self.hard_limits),
        ):
            unknown_tags = set(tags) - STYLE_TAG_SET
            if unknown_tags:
                raise ValueError(f"unknown {label} tags: {sorted(unknown_tags)}")
        overlap = set(self.looking_for_sex) & set(self.hard_limits)
        if overlap:
            raise ValueError(f"a tag cannot be both wanted and a hard limit: {sorted(overlap)}")
        _choice("finances", self.finances, FINANCIAL_LEVELS)
        _choice("finances_minimum", self.finances_minimum, FINANCIAL_LEVELS)
        _choice("finances_maximum", self.finances_maximum, FINANCIAL_LEVELS)
        _range_order("income", self.finances_minimum, self.finances_maximum, FINANCIAL_RANK)
        _choice("education", self.education, EDUCATION_LEVELS)
        _choice("education_min", self.education_min, EDUCATION_LEVELS)
        _choice("education_max", self.education_max, EDUCATION_LEVELS)
        _range_order("education", self.education_min, self.education_max, EDUCATION_RANK)
        _choice("closeness", self.closeness, CLOSENESS)
        _choice("reassurance", self.reassurance, REASSURANCE)
        _choice("repair", self.repair, REPAIR)
        _choice("money_habit", self.money_habit, MONEY_HABITS)
        object.__setattr__(self, "importance", _proxy(_importance_budget(self.importance)))

    @property
    def category_importance(self) -> Mapping[str, int]:
        """Points this person gave each category. Each value is the sum of the parts inside it."""
        return MappingProxyType(
            {category: sum(int(self.importance[leaf]) for leaf in leaves) for category, leaves in CATEGORIES.items()}
        )

    def offers_sex(self, tag: str) -> bool:
        """True when this person wants the tag or is willing if the other does."""
        return tag in self.looking_for_sex or tag in self.open_to_sex


def _choice(field_name: str, value: str | None, allowed: tuple[str, ...]) -> None:
    if value is not None and value not in allowed:
        raise ValueError(f"{field_name} must be one of {allowed}")


def _height(field_name: str, value: int | None) -> None:
    if value is not None and (type(value) is not int or not MIN_HEIGHT_CM <= value <= MAX_HEIGHT_CM):
        raise ValueError(f"{field_name} must be a whole number of centimetres from {MIN_HEIGHT_CM} to {MAX_HEIGHT_CM}")


def _range_order(label: str, low: str | None, high: str | None, rank: Mapping[str, int]) -> None:
    if low is not None and high is not None and rank[low] > rank[high]:
        raise ValueError(f"{label} range minimum must be at or below the maximum")


def _importance_budget(raw: Mapping[str, int]) -> dict[str, int]:
    """Return every specific factor with a point value. The values must sum to 100.

    A factor the caller leaves out gets 0. Those points are the same points
    the person assigned inside a category: income at 2 stays 2.
    """
    points = _points(raw, DIMENSIONS, "importance dimension")
    total = sum(points.values())
    if total != 100:
        raise ValueError(f"importance weights must sum to 100, got {total}")
    return points
