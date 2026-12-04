"""Importance-weighted match scores, including sexual preferences."""

from __future__ import annotations

import unittest

from matching.schema import Profile, split_importance
from matching.score import score_pair


def _profile(**overrides) -> Profile:
    base = dict(
        user_id="u",
        age=30,
        gender="woman",
        seeking_genders=frozenset({"man"}),
        age_min=25,
        age_max=40,
        importance={
            "relationship_intention": 0,
            "sex_pace": 100,
            "closeness": 0,
            "repair": 0,
            "money_habits": 0,
        },
    )
    base.update(overrides)
    return Profile(**base)


class MatchingTests(unittest.TestCase):
    def test_under_18_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            _profile(age=17)

    def test_sexual_alignment_scores_high_when_that_is_what_they_weight(self):
        alex = _profile(
            user_id="alex",
            gender="woman",
            seeking_genders=frozenset({"man"}),
            age=30,
            age_min=28,
            age_max=36,
            sex_pace="frequent",
            sex_meaning="physical",
            sex_leadership="they_take_the_lead",
            looking_for_sex=frozenset({"passionate", "oral", "spontaneous"}),
            closeness="often",
            importance={"sex_pace": 20, "sex_meaning": 20, "sex_leadership": 20, "sex_interests": 20, "closeness": 20},
        )
        blake = _profile(
            user_id="blake",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            age=34,
            age_min=25,
            age_max=38,
            sex_pace="frequent",
            sex_meaning="physical",
            sex_leadership="i_take_the_lead",
            looking_for_sex=frozenset({"passionate", "oral", "spontaneous"}),
            open_to_sex=frozenset({"toys"}),
            closeness="often",
            importance={"sex_pace": 20, "sex_meaning": 20, "sex_leadership": 20, "sex_interests": 20, "closeness": 20},
        )
        result = score_pair(alex, blake)
        self.assertTrue(result.eligible)
        self.assertGreater(result.match_pct, 90.0)
        sex_parts = [item for item in result.breakdown_for_first if item.dimension.startswith("sex_")]
        self.assertEqual(len(sex_parts), 4)
        self.assertTrue(all(item.fit == 1.0 and item.weight == 20 for item in sex_parts))

    def test_money_habit_weight_pulls_the_score_down_when_habits_clash(self):
        cares_about_sex = _profile(
            user_id="sex",
            gender="woman",
            seeking_genders=frozenset({"man"}),
            sex_pace="regular",
            sex_leadership="i_take_the_lead",
            looking_for_sex=frozenset({"affectionate"}),
            money_habit="security",
            importance={"sex_pace": 80, "money_habits": 20},
        )
        cares_about_money = _profile(
            user_id="money",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            sex_pace="regular",
            sex_leadership="they_take_the_lead",
            looking_for_sex=frozenset({"affectionate"}),
            money_habit="enjoy_now",
            importance={"sex_pace": 20, "money_habits": 80},
        )
        result = score_pair(cares_about_sex, cares_about_money)
        self.assertTrue(result.eligible)
        self.assertGreater(result.score_for_first, 80.0)
        self.assertLess(result.score_for_second, 50.0)
        self.assertLess(result.match_pct, result.score_for_first)

    def test_age_dealbreaker_hides_the_pair_even_if_sex_matches(self):
        first = _profile(
            user_id="a",
            age_min=25,
            age_max=35,
            age_is_dealbreaker=True,
            sex_pace="regular",
            importance={"sex_pace": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            age=50,
            sex_pace="regular",
            importance={"sex_pace": 100},
        )
        result = score_pair(first, second)
        self.assertFalse(result.eligible)
        self.assertIsNone(result.match_pct)
        self.assertIn("age_outside_first_dealbreaker", result.block_reasons)

    def test_hard_limit_blocks_even_when_sexual_importance_is_zero(self):
        first = _profile(
            user_id="a",
            hard_limits=frozenset({"rough_when_agreed"}),
            looking_for_sex=frozenset({"affectionate"}),
            relationship_goal="short_term",
            importance={"relationship_intention": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            looking_for_sex=frozenset({"rough_when_agreed"}),
            relationship_goal="short_term",
            importance={"relationship_intention": 100},
        )
        result = score_pair(first, second)
        self.assertFalse(result.eligible)
        self.assertIn("hard_limit:rough_when_agreed", result.block_reasons)

    def test_open_to_a_hard_limit_does_not_block(self):
        first = _profile(
            user_id="a",
            hard_limits=frozenset({"rough_when_agreed"}),
            sex_pace="regular",
            importance={"sex_pace": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            sex_pace="regular",
            open_to_sex=frozenset({"rough_when_agreed"}),
            looking_for_sex=frozenset({"affectionate"}),
            importance={"sex_pace": 100},
        )
        result = score_pair(first, second)
        self.assertTrue(result.eligible)
        self.assertGreater(result.match_pct, 0.0)

    def test_both_wanting_to_lead_lowers_sex_leadership(self):
        first = _profile(
            user_id="a",
            sex_leadership="i_take_the_lead",
            importance={"sex_leadership": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            sex_leadership="i_take_the_lead",
            importance={"sex_leadership": 100},
        )
        result = score_pair(first, second)
        sex = next(item for item in result.breakdown_for_first if item.dimension == "sex_leadership")
        self.assertAlmostEqual(sex.fit, 0.2)
        self.assertAlmostEqual(result.match_pct, 20.0)

    def test_zero_importance_on_sex_ignores_a_poor_sex_pace(self):
        first = _profile(
            user_id="a",
            sex_pace="occasional",
            relationship_goal="short_term",
            importance={"relationship_intention": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            sex_pace="frequent",
            relationship_goal="short_term",
            importance={"relationship_intention": 100},
        )
        result = score_pair(first, second)
        self.assertTrue(result.eligible)
        self.assertAlmostEqual(result.match_pct, 100.0)
        self.assertTrue(all(item.dimension == "relationship_intention" for item in result.breakdown_for_first))

    def test_wanted_tag_can_be_met_by_open_to(self):
        first = _profile(
            user_id="a",
            looking_for_sex=frozenset({"toys", "massage"}),
            importance={"sex_interests": 100},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            open_to_sex=frozenset({"toys"}),
            looking_for_sex=frozenset({"massage"}),
            importance={"sex_interests": 100},
        )
        result = score_pair(first, second)
        sex = next(item for item in result.breakdown_for_first if item.dimension == "sex_interests")
        self.assertAlmostEqual(sex.fit, 1.0)

    def test_importance_points_must_sum_to_100(self):
        with self.assertRaises(ValueError) as caught:
            _profile(importance={"money_habits": 25, "sex_pace": 50})
        self.assertIn("got 75", str(caught.exception))
        person = _profile(
            money_habit="security",
            importance={"money_habits": 25, "sex_pace": 60, "closeness": 15},
        )
        self.assertEqual(sum(person.importance.values()), 100)
        self.assertEqual(person.importance["money_habits"], 25)
        self.assertEqual(person.importance["repair"], 0)

    def test_money_habit_points_are_that_percent_of_the_score(self):
        first = _profile(
            user_id="a",
            sex_pace="regular",
            money_habit="security",
            importance={"sex_pace": 75, "money_habits": 25},
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            sex_pace="regular",
            money_habit="enjoy_now",
            importance={"sex_pace": 100},
        )
        result = score_pair(first, second)
        self.assertTrue(result.eligible)
        money = next(item for item in result.breakdown_for_first if item.dimension == "money_habits")
        self.assertEqual(money.weight, 25)
        self.assertAlmostEqual(money.share, 0.25)
        self.assertAlmostEqual(money.fit, 0.25)
        self.assertAlmostEqual(result.score_for_first, 81.25)
        self.assertAlmostEqual(result.score_for_second, 100.0)

    def test_income_does_not_hide_a_pair(self):
        first = _profile(
            user_id="a",
            finances_minimum="comfortable",
            finances_is_dealbreaker=True,
            importance={"sex_pace": 100},
            sex_pace="regular",
        )
        second = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            finances="stable",
            sex_pace="regular",
            importance={"sex_pace": 100},
        )
        result = score_pair(first, second)
        self.assertTrue(result.eligible)
        self.assertIsNotNone(result.match_pct)

    def test_category_points_are_split_across_the_parts_inside(self):
        leaves = split_importance(
            {"warmth": 0, "vitality": 73, "status": 25, "commitment": 0, "practical": 2},
            {
                "vitality": {"sex_pace": 73},
                "status": {"income": 2, "money_habits": 23},
                "practical": {"age": 2},
            },
        )
        person = _profile(
            sex_pace="regular",
            money_habit="balance",
            finances="stable",
            finances_minimum="getting_by",
            finances_maximum="comfortable",
            importance=leaves,
        )
        self.assertEqual(person.category_importance["status"], 25)
        self.assertEqual(person.importance["income"], 2)
        self.assertEqual(person.importance["money_habits"], 23)
        with self.assertRaises(ValueError) as caught:
            split_importance(
                {"status": 25, "vitality": 75},
                {"status": {"income": 2}, "vitality": {"sex_pace": 75}},
            )
        self.assertIn("25%", str(caught.exception))
        self.assertIn("sum to 2", str(caught.exception))

    def test_height_slider_lowers_the_score_and_still_shows_the_pair(self):
        first = _profile(
            user_id="a",
            height_cm=175,
            height_min_cm=170,
            height_max_cm=180,
            importance={"height": 100},
        )
        inside = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            height_cm=175,
            height_min_cm=160,
            height_max_cm=190,
            importance={"height": 100},
        )
        outside = _profile(
            user_id="c",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            height_cm=160,
            height_min_cm=160,
            height_max_cm=190,
            importance={"height": 100},
        )
        inside_result = score_pair(first, inside)
        outside_result = score_pair(first, outside)
        self.assertTrue(inside_result.eligible)
        self.assertTrue(outside_result.eligible)
        inside_fit = next(item for item in inside_result.breakdown_for_first if item.dimension == "height")
        outside_fit = next(item for item in outside_result.breakdown_for_first if item.dimension == "height")
        self.assertEqual(inside_fit.category, "vitality")
        self.assertAlmostEqual(inside_fit.fit, 1.0)
        self.assertAlmostEqual(outside_fit.fit, 1.0 / 3.0)
        self.assertLess(outside_result.match_pct, inside_result.match_pct)

    def test_gender_mismatch_blocks(self):
        first = _profile(user_id="a", seeking_genders=frozenset({"man"}))
        second = _profile(user_id="b", gender="woman", seeking_genders=frozenset({"man"}))
        result = score_pair(first, second)
        self.assertFalse(result.eligible)
        self.assertIn("gender_mismatch", result.block_reasons)


if __name__ == "__main__":
    unittest.main()
