"""Photos, then profile data, then that person's importance split."""

from __future__ import annotations

import unittest

from matching.onboarding import Onboarding
from matching.score import score_pair


def _photos(count: int = 3) -> tuple[str, ...]:
    return tuple(f"photo-{index}" for index in range(count))


def _profile_fields(**overrides) -> dict:
    fields = dict(
        age=29,
        gender="woman",
        seeking_genders=frozenset({"man"}),
        age_min=26,
        age_max=36,
        max_distance_km=30,
        interests=("hiking", "cooking", "live music"),
        relationship_goal="short_term",
        sex_pace="frequent",
        sex_meaning="physical",
        sex_leadership="they_take_the_lead",
        looking_for_sex=frozenset({"passionate"}),
        finances="comfortable",
        finances_minimum="stable",
        closeness="often",
        reassurance="steady",
        repair="talk_now",
        money_habit="security",
        bio="Here for a clear match.",
        city="Athens",
    )
    fields.update(overrides)
    return fields


def _categories() -> dict[str, int]:
    return {"warmth": 30, "vitality": 30, "status": 25, "commitment": 15, "practical": 0}


def _within() -> dict[str, dict[str, int]]:
    return {
        "warmth": {"closeness": 15, "repair": 15},
        "vitality": {"sex_pace": 10, "sex_meaning": 10, "sex_leadership": 10},
        "status": {"money_habits": 25},
        "commitment": {"relationship_intention": 15},
    }


class OnboardingTests(unittest.TestCase):
    def test_steps_stay_in_order(self):
        setup = Onboarding("ada")
        self.assertEqual(setup.current_step, "photos")
        with self.assertRaises(ValueError) as caught:
            setup.set_profile(**_profile_fields())
        self.assertIn("photos", str(caught.exception))

        with_photos = setup.add_photos(_photos())
        self.assertEqual(with_photos.current_step, "profile")
        with self.assertRaises(ValueError) as caught:
            with_photos.set_importance(_categories(), _within())
        self.assertIn("profile", str(caught.exception))

        with_profile = with_photos.set_profile(**_profile_fields())
        self.assertEqual(with_profile.current_step, "importance")
        finished = with_profile.set_importance(_categories(), _within())
        self.assertEqual(finished.current_step, "done")

    def test_photo_grid_matches_a_tinder_card(self):
        setup = Onboarding("ada")
        with self.assertRaises(ValueError):
            setup.add_photos(("only-one",))
        with self.assertRaises(ValueError):
            setup.add_photos(_photos(10))
        with self.assertRaises(ValueError):
            setup.add_photos(("photo-1", "photo-1"))
        with_photos = setup.add_photos(["photo-b", "photo-a", "photo-c"])
        member = with_photos.set_profile(**_profile_fields()).set_importance(_categories(), _within()).confirm_adult().finish()
        self.assertEqual(member.photos, ("photo-b", "photo-a", "photo-c"))
        self.assertEqual(member.main_photo, "photo-b")
        self.assertEqual(member.interests_in_order, ("hiking", "cooking", "live music"))

    def test_importance_is_refused_for_an_empty_section(self):
        setup = Onboarding("ada").add_photos(_photos()).set_profile(**_profile_fields(money_habit=None))
        self.assertNotIn("money_habits", setup.open_dimensions())
        with self.assertRaises(ValueError) as caught:
            setup.set_importance(_categories(), _within())
        self.assertIn("25%", str(caught.exception))
        self.assertIn("Money habits", str(caught.exception))

    def test_changing_the_profile_asks_for_importance_again(self):
        setup = Onboarding("ada").add_photos(_photos()).set_profile(**_profile_fields()).set_importance(_categories(), _within())
        self.assertEqual(setup.current_step, "done")
        edited = setup.set_profile(**_profile_fields(city="Thessaloniki"))
        self.assertEqual(edited.current_step, "importance")
        with self.assertRaises(ValueError):
            edited.finish()

    def test_finished_member_can_be_scored(self):
        ada = (
            Onboarding("ada")
            .add_photos(_photos())
            .set_profile(**_profile_fields())
            .set_importance(_categories(), _within())
            .confirm_adult()
            .finish()
        )
        nikos = (
            Onboarding("nikos")
            .add_photos(_photos())
            .set_profile(
                **_profile_fields(
                    age=32,
                    gender="man",
                    seeking_genders=frozenset({"woman"}),
                    sex_leadership="i_take_the_lead",
                    finances="stable",
                    finances_minimum="getting_by",
                )
            )
            .set_importance(_categories(), _within())
            .confirm_adult()
            .finish()
        )
        result = score_pair(ada.profile, nikos.profile)
        self.assertTrue(result.eligible)
        self.assertGreater(result.match_pct, 0.0)
        self.assertEqual(ada.profile.category_importance["status"], 25)
        self.assertEqual(ada.profile.importance["money_habits"], 25)
        self.assertEqual(sum(ada.profile.importance.values()), 100)
        self.assertEqual(ada.bio, "Here for a clear match.")
        self.assertEqual(ada.city, "Athens")

    def test_one_or_two_interests_are_rejected(self):
        setup = Onboarding("ada").add_photos(_photos())
        with self.assertRaises(ValueError):
            setup.set_profile(**_profile_fields(interests=("hiking", "cooking")))


if __name__ == "__main__":
    unittest.main()
