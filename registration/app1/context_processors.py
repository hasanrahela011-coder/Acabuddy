
from .models import KarmaAccount
from .karma import (
    get_unused_credit_count,
    get_total_bonus_slots,
)


def karma_status(request):
    """
    Provide read-only Karma status to authenticated users.
    Never create or modify accounts during template rendering.
    """

    if not request.user.is_authenticated:
        return {}

    account = KarmaAccount.objects.filter(
        user=request.user
    ).first()

    if account is None:
        return {}

    unused_credits = get_unused_credit_count(account)
    total_bonus_slots = get_total_bonus_slots(account)

    credit_progress = unused_credits % 3
    answers_needed = 3 - credit_progress

    return {
        "karma_status": {
            "remaining_slots": account.remaining_slots,
            "total_bonus_slots": total_bonus_slots,
            "unused_credits": unused_credits,
            "credit_progress": credit_progress,
            "answers_needed": answers_needed,
            "progress_percent": (credit_progress / 3) * 100,
        }
    }
