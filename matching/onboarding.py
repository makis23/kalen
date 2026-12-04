"""Setup order: photos, then profile preferences, then importance.

The first screen is the photo grid. The second is the profile and discovery
data. The third gives each category a share of 100, then splits that share
across the answers inside the category. A later screen stays closed until
the earlier one is filled in. Photos stay on the card. The match percentage
uses the profile and the importance split.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

from matching.schema import (
    DIMENSIONS,
    LEAF_LABELS,
    MIN_AGE,
    Profile,
    _even_importance,
    _importance_budget,
    split_importance,
)

STEPS = ("photos", "profile", "importance")
MIN_PHOTOS = 2
MAX_PHOTOS = 9
MIN_INTERESTS_WHEN_SET = 3
MAX_BIO_LENGTH = 500
MAX_SHORT_TEXT = 80

ORIENTATIONS = frozenset(
    {"straight", "gay", "lesbian", "bisexual", "asexual", "queer", "pansexual", "questioning"}
)

IMPORTANCE_LABELS = LEAF_LABELS

_LIFESTYLE_LEAVES = {
    "drinking": "drinking",
    "smoking": "smoking",
    "workout": "workout",
    "cannabis": "cannabis",
    "sleep": "sleep",
    "social_media": "social_media",
    "dietary": "dietary",
}


@dataclass(frozen=True)
class Member:
    """A finished adult profile. `photos[0]` is the main card photo."""

    profile: Profile
    photos: tuple[str, ...]
    adult_confirmed: bool = False
    discovery_enabled: bool = True
    bio: str = ""
    job: str = ""
    company: str = ""
    school: str = ""
    city: str = ""
    height_cm: int | None = None
    pronouns: str = ""
    languages: tuple[str, ...] = ()
    sexual_orientation: str | None = None
    interests_in_order: tuple[str, ...] = ()

    @property
    def main_photo(self) -> str:
        return self.photos[0]


@dataclass(frozen=True)
class Onboarding:
    """One person's setup. Each method returns the next state."""

    user_id: str
    photos: tuple[str, ...] = ()
    adult_confirmed: bool = False
    answers: Mapping[str, object] | None = None
    about: Mapping[str, object] | None = None
    importance: Mapping[str, int] | None = None

    @property
    def current_step(self) -> str:
        if len(self.photos) < MIN_PHOTOS:
            return "photos"
        if self.answers is None:
            return "profile"
        if self.importance is None:
            return "importance"
        return "done"

    def confirm_adult(self) -> Onboarding:
        """18+ gate. Setup cannot finish until the person confirms they are an adult."""
        return replace(self, adult_confirmed=True)

    def add_photos(self, photos: tuple[str, ...] | list[str]) -> Onboarding:
        """Step 1. Two to nine photos, in the order they appear on the card."""
        ordered = tuple(photos)
        if not MIN_PHOTOS <= len(ordered) <= MAX_PHOTOS:
            raise ValueError(f"add between {MIN_PHOTOS} and {MAX_PHOTOS} photos")
        if any(type(photo_id) is not str or not photo_id.strip() for photo_id in ordered):
            raise ValueError("each photo needs the id of an uploaded picture")
        if len(set(ordered)) != len(ordered):
            raise ValueError("each photo can appear once")
        return replace(self, photos=ordered)

    def set_profile(self, **fields: object) -> Onboarding:
        """Step 2. Profile and discovery answers. Doing this again clears step 3."""
        if self.current_step == "photos":
            raise ValueError("add photos before profile preferences")
        answers, about = _profile_answers(self.user_id, fields)
        return replace(self, answers=MappingProxyType(answers), about=MappingProxyType(about), importance=None)

    def open_dimensions(self) -> frozenset[str]:
        """Specific factors this person can weight, based on the profile they already gave."""
        if self.answers is None:
            return frozenset()
        answers = self.answers
        open_dimensions = {"age"}
        if answers["relationship_goal"] is not None:
            open_dimensions.add("relationship_intention")
        if answers["relationship_type"] is not None:
            open_dimensions.add("relationship_type")
        if answers["sex_pace"] is not None:
            open_dimensions.add("sex_pace")
        if answers["sex_meaning"] is not None:
            open_dimensions.add("sex_meaning")
        if answers["sex_leadership"] is not None:
            open_dimensions.add("sex_leadership")
        if answers["looking_for_sex"]:
            open_dimensions.add("sex_interests")
        if answers["closeness"] is not None:
            open_dimensions.add("closeness")
        if answers["reassurance"] is not None:
            open_dimensions.add("reassurance")
        if answers["repair"] is not None:
            open_dimensions.add("repair")
        if answers["communication_style"] is not None:
            open_dimensions.add("communication_style")
        if answers["love_style"] is not None:
            open_dimensions.add("love_style")
        if answers["personality_type"] is not None:
            open_dimensions.add("personality_type")
        if answers["zodiac"] is not None:
            open_dimensions.add("zodiac")
        if answers["interests"]:
            open_dimensions.add("interests")
        if answers["pets"]:
            open_dimensions.add("pets")
        if answers["languages"]:
            open_dimensions.add("languages")
        if answers["family_plans"] is not None:
            open_dimensions.add("family_plans")
        if answers["money_habit"] is not None:
            open_dimensions.add("money_habits")
        if answers["finances"] is not None or answers["finances_minimum"] is not None or answers["finances_maximum"] is not None:
            open_dimensions.add("income")
        if answers["education"] is not None or answers["education_min"] is not None or answers["education_max"] is not None:
            open_dimensions.add("education")
        if answers["height_min_cm"] is not None or answers["height_max_cm"] is not None:
            open_dimensions.add("height")
        if answers["max_distance_km"] is not None:
            open_dimensions.add("distance")
        lifestyle = answers["lifestyle"]
        for key, leaf in _LIFESTYLE_LEAVES.items():
            if lifestyle.get(key) is not None:
                open_dimensions.add(leaf)
        return frozenset(open_dimensions)

    def set_importance(
        self,
        categories: Mapping[str, int],
        within: Mapping[str, Mapping[str, int]] | None = None,
    ) -> Onboarding:
        """Step 3. Category points sum to 100. The parts inside a category sum to its points."""
        if self.answers is None:
            raise ValueError("set profile preferences before importance")
        if within is None:
            budget = _importance_budget(categories)
        else:
            budget = _importance_budget(split_importance(categories, within))
        for name in DIMENSIONS:
            points = budget[name]
            if points > 0 and name not in self.open_dimensions():
                label = IMPORTANCE_LABELS[name]
                raise ValueError(
                    f"{label} is {points}% important to this person, and that part of the profile is still empty"
                )
        return replace(self, importance=MappingProxyType(budget))

    def finish(self) -> Member:
        """Build the member once photos, profile, and importance are all set."""
        if self.current_step != "done":
            raise ValueError(f"setup is on the {self.current_step} step")
        if not self.adult_confirmed:
            raise ValueError("confirm you are 18 or older")
        assert self.answers is not None and self.about is not None and self.importance is not None
        profile = Profile(user_id=self.user_id, importance=dict(self.importance), **self.answers)
        return Member(profile=profile, photos=self.photos, adult_confirmed=True, **self.about)


def _profile_answers(user_id: str, fields: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    required = ("age", "gender", "seeking_genders")
    missing = [name for name in required if name not in fields]
    if missing:
        raise ValueError(f"profile is missing {', '.join(missing)}")

    interests = tuple(fields.get("interests", ()))
    if any(type(interest) is not str or not interest.strip() for interest in interests):
        raise ValueError("each interest needs a name")
    if len(set(interests)) != len(interests):
        raise ValueError("each interest can appear once")
    if interests and len(interests) < MIN_INTERESTS_WHEN_SET:
        raise ValueError(f"add at least {MIN_INTERESTS_WHEN_SET} interests, or leave interests empty")

    languages = tuple(fields.get("languages", ()))
    if any(type(language) is not str or not language.strip() for language in languages):
        raise ValueError("each language needs a name")
    if len(languages) > 5 or len(set(languages)) != len(languages):
        raise ValueError("add up to 5 languages, each once")

    bio = _short_text("bio", fields.get("bio", ""), MAX_BIO_LENGTH)
    job = _short_text("job", fields.get("job", ""), MAX_SHORT_TEXT)
    company = _short_text("company", fields.get("company", ""), MAX_SHORT_TEXT)
    school = _short_text("school", fields.get("school", ""), MAX_SHORT_TEXT)
    city = _short_text("city", fields.get("city", ""), MAX_SHORT_TEXT)
    pronouns = _short_text("pronouns", fields.get("pronouns", ""), 40)

    height_cm = fields.get("height_cm")
    if height_cm is not None and (type(height_cm) is not int or not 120 <= height_cm <= 230):
        raise ValueError("height_cm must be a whole number of centimetres from 120 to 230")

    sexual_orientation = fields.get("sexual_orientation")
    if sexual_orientation is not None and sexual_orientation not in ORIENTATIONS:
        raise ValueError(f"sexual_orientation must be one of {sorted(ORIENTATIONS)}")

    lifestyle = dict(fields.get("lifestyle", {}))
    answers = {
        "age": fields["age"],
        "gender": fields["gender"],
        "seeking_genders": frozenset(fields["seeking_genders"]),
        "age_min": fields.get("age_min", MIN_AGE),
        "age_max": fields.get("age_max", 99),
        "age_is_dealbreaker": fields.get("age_is_dealbreaker", False),
        "latitude": fields.get("latitude"),
        "longitude": fields.get("longitude"),
        "max_distance_km": fields.get("max_distance_km"),
        "distance_is_dealbreaker": fields.get("distance_is_dealbreaker", False),
        "interests": frozenset(interests),
        "languages": frozenset(languages),
        "relationship_goal": fields.get("relationship_goal"),
        "relationship_type": fields.get("relationship_type"),
        "lifestyle": lifestyle,
        "sex_pace": fields.get("sex_pace"),
        "sex_meaning": fields.get("sex_meaning"),
        "sex_leadership": fields.get("sex_leadership"),
        "looking_for_sex": frozenset(fields.get("looking_for_sex", ())),
        "open_to_sex": frozenset(fields.get("open_to_sex", ())),
        "hard_limits": frozenset(fields.get("hard_limits", ())),
        "finances": fields.get("finances"),
        "finances_minimum": fields.get("finances_minimum"),
        "finances_maximum": fields.get("finances_maximum"),
        "finances_is_dealbreaker": fields.get("finances_is_dealbreaker", False),
        "education": fields.get("education"),
        "education_min": fields.get("education_min"),
        "education_max": fields.get("education_max"),
        "height_cm": height_cm,
        "height_min_cm": fields.get("height_min_cm"),
        "height_max_cm": fields.get("height_max_cm"),
        "family_plans": fields.get("family_plans"),
        "communication_style": fields.get("communication_style"),
        "love_style": fields.get("love_style"),
        "personality_type": fields.get("personality_type"),
        "zodiac": fields.get("zodiac"),
        "pets": frozenset(fields.get("pets", ())),
        "closeness": fields.get("closeness"),
        "reassurance": fields.get("reassurance"),
        "repair": fields.get("repair"),
        "money_habit": fields.get("money_habit"),
    }
    # Profile rejects unknown genders, ages under 18, bad tags, and a budget that is not 100.
    Profile(user_id=user_id, importance=_even_importance(), **answers)
    about = {
        "bio": bio,
        "job": job,
        "company": company,
        "school": school,
        "city": city,
        "height_cm": height_cm,
        "pronouns": pronouns,
        "languages": languages,
        "sexual_orientation": sexual_orientation,
        "interests_in_order": interests,
    }
    return answers, about


def _short_text(field_name: str, value: object, limit: int) -> str:
    if type(value) is not str:
        raise ValueError(f"{field_name} must be text")
    if len(value) > limit:
        raise ValueError(f"{field_name} must be at most {limit} characters")
    return value
