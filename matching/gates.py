"""Safety and discovery gates for this app.

Age and distance hide someone only when the dealbreaker under that slider
is on. A report is confidential and does not block. Blocking hides the two
profiles from each other and cannot be undone. Deleting an account hides it
immediately and keeps the profile for 90 days. Public photos cannot contain
nudity, sexual content, a minor, someone else, or sex work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from matching.onboarding import Member
from matching.score import MatchResult, score_pair

RETENTION_DAYS = 90
PHOTO_VIOLATIONS = ("nudity", "sexual_content", "minor", "not_your_photo", "sex_work")


@dataclass(frozen=True)
class RetainedAccount:
    """What Tinder keeps during the 90-day window: name stand-in, age, and gender."""

    user_id: str
    age: int
    gender: str
    deleted_on: date
    purge_on: date


@dataclass
class Gates:
    photo_status: dict[str, str] = field(default_factory=dict)
    blocks: set[tuple[str, str]] = field(default_factory=set)
    reports: list[tuple[str, str, str]] = field(default_factory=list)
    retained: dict[str, RetainedAccount] = field(default_factory=dict)

    def review_photo(self, photo_id: str, violation: str | None = None) -> str:
        """Approve a photo, or reject it when the picture breaks a public-photo rule."""
        if violation is None:
            self.photo_status[photo_id] = "approved"
            return "approved"
        if violation not in PHOTO_VIOLATIONS:
            raise ValueError(f"unknown photo violation {violation}")
        status = f"rejected:{violation}"
        self.photo_status[photo_id] = status
        return status

    def block(self, user_id: str, other_id: str) -> None:
        """Permanent. Neither person can see the other, and neither is notified."""
        self.blocks.add((user_id, other_id))

    def report(self, user_id: str, other_id: str, reason: str) -> None:
        """Confidential. The other person is not hidden and is not told who reported."""
        if not reason.strip():
            raise ValueError("a report needs a reason")
        self.reports.append((user_id, other_id, reason.strip()))

    def delete_account(self, user_id: str, *, age: int, gender: str, today: date | None = None) -> RetainedAccount:
        """Hide the profile now. Purge the retained age and gender after 90 days."""
        deleted_on = today or date.today()
        kept = RetainedAccount(
            user_id=user_id,
            age=age,
            gender=gender,
            deleted_on=deleted_on,
            purge_on=deleted_on + timedelta(days=RETENTION_DAYS),
        )
        self.retained[user_id] = kept
        self.blocks = {pair for pair in self.blocks if user_id not in pair}
        return kept

    def purge_expired(self, today: date | None = None) -> None:
        current = today or date.today()
        self.retained = {user_id: kept for user_id, kept in self.retained.items() if kept.purge_on > current}

    def reasons(self, viewer: Member, other: Member, *, prior_like: bool = False) -> tuple[str, ...]:
        found: list[str] = []
        for member in (viewer, other):
            user_id = member.profile.user_id
            if not member.adult_confirmed:
                found.append(f"under_18:{user_id}")
            if user_id in self.retained:
                found.append(f"deleted:{user_id}")
            for photo_id in member.photos:
                status = self.photo_status.get(photo_id, "pending")
                if status.startswith("rejected:"):
                    found.append(f"photo_{status}:{photo_id}")
                elif status != "approved":
                    found.append(f"photo_pending:{photo_id}")
        if not other.discovery_enabled and not prior_like:
            found.append("discovery_off")
        pair = (viewer.profile.user_id, other.profile.user_id)
        if pair in self.blocks or (pair[1], pair[0]) in self.blocks:
            found.append("blocked")
        return tuple(found)

    def show_match(self, viewer: Member, other: Member, *, prior_like: bool = False) -> MatchResult:
        """One total percentage, after the gates. A failed gate shows nothing."""
        reasons = self.reasons(viewer, other, prior_like=prior_like)
        if reasons:
            return MatchResult(False, None, None, None, reasons)
        return score_pair(viewer.profile, other.profile)
