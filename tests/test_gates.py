"""Tinder-style gates: dealbreaker toggles, photos, block, report, deletion."""

from __future__ import annotations

import unittest
from datetime import date, timedelta

from matching.gates import RETENTION_DAYS, Gates
from matching.onboarding import Member, Onboarding
from matching.schema import Profile
from matching.score import score_pair


def _profile(**overrides) -> Profile:
    base = dict(
        user_id="u",
        age=30,
        gender="woman",
        seeking_genders=frozenset({"man"}),
        age_min=25,
        age_max=40,
        sex_pace="regular",
        importance={"sex_pace": 100},
    )
    base.update(overrides)
    return Profile(**base)


def _member(user_id: str, photos: tuple[str, ...], **overrides) -> Member:
    return Member(profile=_profile(user_id=user_id, **overrides), photos=photos, adult_confirmed=True)


def _approve_all(gates: Gates, member: Member) -> None:
    for photo_id in member.photos:
        gates.review_photo(photo_id)


class GateTests(unittest.TestCase):
    def test_age_and_distance_hide_only_when_the_dealbreaker_is_on(self):
        younger = _profile(user_id="a", age=24, age_min=18, age_max=40, age_is_dealbreaker=False)
        older = _profile(
            user_id="b",
            age=45,
            gender="man",
            seeking_genders=frozenset({"woman"}),
            age_min=30,
            age_max=50,
            age_is_dealbreaker=False,
        )
        open_range = score_pair(younger, older)
        self.assertTrue(open_range.eligible)
        self.assertIsNotNone(open_range.match_pct)

        locked = score_pair(
            _profile(user_id="a", age=24, age_min=18, age_max=40, age_is_dealbreaker=True),
            _profile(
                user_id="b",
                age=45,
                gender="man",
                seeking_genders=frozenset({"woman"}),
                age_min=30,
                age_max=50,
                age_is_dealbreaker=True,
            ),
        )
        self.assertFalse(locked.eligible)
        self.assertIsNone(locked.match_pct)

        near = _profile(user_id="a", latitude=37.98, longitude=23.73, max_distance_km=10, distance_is_dealbreaker=False)
        far = _profile(
            user_id="b",
            gender="man",
            seeking_genders=frozenset({"woman"}),
            latitude=40.64,
            longitude=22.94,
            max_distance_km=10,
            distance_is_dealbreaker=False,
        )
        self.assertTrue(score_pair(near, far).eligible)
        self.assertIsNone(
            score_pair(
                _profile(user_id="a", latitude=37.98, longitude=23.73, max_distance_km=10, distance_is_dealbreaker=True),
                _profile(
                    user_id="b",
                    gender="man",
                    seeking_genders=frozenset({"woman"}),
                    latitude=40.64,
                    longitude=22.94,
                    max_distance_km=10,
                    distance_is_dealbreaker=True,
                ),
            ).match_pct
        )

    def test_distance_slider_stops_at_100_miles(self):
        with self.assertRaises(ValueError):
            _profile(max_distance_km=200)

    def test_photos_block_report_and_deletion_follow_tinder(self):
        ada = _member("ada", ("ada:1", "ada:2"))
        leo = _member("leo", ("leo:1", "leo:2"), gender="man", seeking_genders=frozenset({"woman"}))
        gates = Gates()
        for photo_id in ada.photos:
            gates.review_photo(photo_id)
        gates.review_photo("leo:1")
        self.assertEqual(gates.review_photo("leo:2", "sexual_content"), "rejected:sexual_content")
        hidden = gates.show_match(ada, leo)
        self.assertIsNone(hidden.match_pct)
        self.assertIn("photo_rejected:sexual_content:leo:2", hidden.block_reasons)

        gates.review_photo("leo:2")
        shown = gates.show_match(ada, leo)
        self.assertTrue(shown.eligible)
        self.assertIsNotNone(shown.match_pct)

        gates.report("ada", "leo", "fake profile")
        after_report = gates.show_match(ada, leo)
        self.assertTrue(after_report.eligible)
        self.assertEqual(gates.reports, [("ada", "leo", "fake profile")])

        gates.block("ada", "leo")
        blocked = gates.show_match(ada, leo)
        self.assertIsNone(blocked.match_pct)
        self.assertIn("blocked", blocked.block_reasons)

        kept = gates.delete_account("leo", age=30, gender="man", today=date(2026, 11, 13))
        self.assertEqual(kept.purge_on, date(2026, 11, 13) + timedelta(days=RETENTION_DAYS))
        fresh = Gates()
        _approve_all(fresh, ada)
        _approve_all(fresh, leo)
        fresh.retained["leo"] = kept
        deleted = fresh.show_match(ada, leo)
        self.assertIsNone(deleted.match_pct)
        self.assertIn("deleted:leo", deleted.block_reasons)
        fresh.purge_expired(kept.purge_on)
        self.assertNotIn("leo", fresh.retained)

    def test_discovery_off_hides_a_new_person_and_a_prior_like_can_still_see_them(self):
        ada = _member("ada", ("ada:1",))
        leo = _member("leo", ("leo:1",), gender="man", seeking_genders=frozenset({"woman"}), )
        leo = Member(profile=leo.profile, photos=leo.photos, adult_confirmed=True, discovery_enabled=False)
        gates = Gates()
        _approve_all(gates, ada)
        _approve_all(gates, leo)
        self.assertIsNone(gates.show_match(ada, leo).match_pct)
        self.assertIsNotNone(gates.show_match(ada, leo, prior_like=True).match_pct)

    def test_finish_requires_the_18_plus_confirmation(self):
        setup = (
            Onboarding("ada")
            .add_photos(("ada:1", "ada:2"))
            .set_profile(
                age=29,
                gender="woman",
                seeking_genders=frozenset({"man"}),
                relationship_goal="short_term",
            )
            .set_importance({"relationship_intention": 100})
        )
        with self.assertRaises(ValueError) as caught:
            setup.finish()
        self.assertIn("18", str(caught.exception))
        self.assertTrue(setup.confirm_adult().finish().adult_confirmed)


if __name__ == "__main__":
    unittest.main()
