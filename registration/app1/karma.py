
from django.db import transaction, IntegrityError
from django.db.models import Max, Sum, Q
from django.utils import timezone

from .models import (
    Answer,
    KarmaAccount,
    KarmaCredit,
    KarmaRedemption,
)


MIN_VERIFIED_SCORE = 0.6
CREDITS_REQUIRED = 3
BONUS_SLOTS = 5


def _account_id(account):
    return account.pk if isinstance(account, KarmaAccount) else account


# --------------------------------------------------
# 1. READ HELPERS
# --------------------------------------------------

def get_unused_credit_count(account):
    return KarmaCredit.objects.filter(
        account_id=_account_id(account),
        revoked_at__isnull=True,
        redemption__isnull=True,
    ).count()


def get_total_bonus_slots(account):
    result = KarmaRedemption.objects.filter(
        account_id=_account_id(account)
    ).aggregate(total=Sum("slots_awarded"))

    return result["total"] or 0


# --------------------------------------------------
# 2. REDEEM THREE CREDITS FOR FIVE BONUS SLOTS
# --------------------------------------------------

@transaction.atomic
def redeem_available_credits(account):

    account = KarmaAccount.objects.select_for_update().get(
        pk=_account_id(account)
    )

    created_redemptions = []

    while True:

        credits = list(
            KarmaCredit.objects.select_for_update().filter(
                account=account,
                revoked_at__isnull=True,
                redemption__isnull=True,
            ).order_by("created_at", "pk")[:CREDITS_REQUIRED]
        )

        if len(credits) < CREDITS_REQUIRED:
            break

        last_sequence = account.redemptions.aggregate(
            value=Max("sequence")
        )["value"] or 0

        redemption = KarmaRedemption.objects.create(
            account=account,
            sequence=last_sequence + 1,
            credits_used=CREDITS_REQUIRED,
            slots_awarded=BONUS_SLOTS,
        )

        updated = KarmaCredit.objects.filter(
            pk__in=[credit.pk for credit in credits],
            redemption__isnull=True,
            revoked_at__isnull=True,
        ).update(
            redemption=redemption
        )

        if updated != CREDITS_REQUIRED:
            raise RuntimeError(
                "Karma redemption credit assignment failed."
            )

        account.remaining_slots += BONUS_SLOTS
        account.total_bonus_slots_earned += BONUS_SLOTS

        account.save(update_fields=[
            "remaining_slots",
            "total_bonus_slots_earned",
            "updated_at",
        ])

        created_redemptions.append(redemption)

    return created_redemptions


# --------------------------------------------------
# 3. AWARD OR REVOKE CREDIT AFTER ANSWER VERIFICATION
# --------------------------------------------------

@transaction.atomic
def award_eligible_answer(answer):

    if not answer or not getattr(answer, "pk", None):
        return None

    try:
        answer = Answer.objects.select_related(
            "question", "user"
        ).get(pk=answer.pk)

    except Answer.DoesNotExist:
        return None

    # Determine eligibility using the persisted AI score.
    is_verified = (
        answer.ai_score is not None
        and answer.ai_score >= MIN_VERIFIED_SCORE
    )

    is_not_self_answer = (
        answer.user_id != answer.question.user_id
    )

    is_ordinary_student = (
        not answer.user.is_staff
        and not answer.user.is_superuser
    )

    is_eligible = (
        is_verified
        and is_not_self_answer
        and is_ordinary_student
    )

    # Find the student's existing Karma account.
    account = KarmaAccount.objects.filter(
        user_id=answer.user_id
    ).first()

    # Create an account only when an eligible student
    # needs to receive their first credit.
    if account is None:

        if not is_eligible:
            return None

        account, _ = KarmaAccount.objects.get_or_create(
            user_id=answer.user_id
        )

    # Lock the account before changing its Karma records.
    account = KarmaAccount.objects.select_for_update().get(
        pk=account.pk
    )

    # Find the existing credit for this student/question.
    # The database constraint allows only one record.
    credit = KarmaCredit.objects.select_for_update().filter(
        account=account,
        source_question_id=answer.question_id,
    ).first()

    # --------------------------------------------------
    # CASE 1: ANSWER IS NO LONGER ELIGIBLE
    # --------------------------------------------------

    if not is_eligible:

        # Revoke only the unused credit earned by this answer.
        # Do not revoke credits earned by another answer.
        # Do not revoke redeemed credits.
        if (
            credit is not None
            and credit.source_answer_id == answer.pk
            and credit.redemption_id is None
            and credit.revoked_at is None
        ):

            if not is_verified:
                reason = (
                    "Answer no longer meets the minimum "
                    "verification score."
                )

            elif not is_not_self_answer:
                reason = (
                    "Self-answers are not eligible for Karma."
                )

            else:
                reason = (
                    "User is no longer eligible for Karma."
                )

            credit.revoked_at = timezone.now()
            credit.revocation_reason = reason

            credit.save(update_fields=[
                "revoked_at",
                "revocation_reason",
            ])

        return None

    # --------------------------------------------------
    # CASE 2: A CREDIT ALREADY EXISTS
    # --------------------------------------------------

    # This includes active, redeemed, and previously revoked
    # credits. Never create a second credit for the same
    # student/question.
    if credit is not None:
        return None

    # --------------------------------------------------
    # CASE 3: FIRST ELIGIBLE ANSWER — AWARD CREDIT
    # --------------------------------------------------

    try:
        with transaction.atomic():

            credit = KarmaCredit.objects.create(
                account=account,
                answer=answer,
                question=answer.question,
                source_answer_id=answer.pk,
                source_question_id=answer.question_id,
            )

    except IntegrityError:

        # Another transaction may have created the credit.
        existing_credit = KarmaCredit.objects.filter(
            account=account,
            source_question_id=answer.question_id,
        ).first()

        if existing_credit is not None:
            return None

        raise

    # Redeem complete sets only after creating a new credit.
    redeem_available_credits(account)

    return credit


# --------------------------------------------------
# 4. REVOKE CREDIT WHEN AN ANSWER IS DELETED
# --------------------------------------------------

@transaction.atomic
def revoke_answer_credit(answer, reason):

    if not answer or not getattr(answer, "pk", None):
        return None

    reference = KarmaCredit.objects.filter(
        Q(answer_id=answer.pk)
        | Q(source_answer_id=answer.pk)
    ).values(
        "pk",
        "account_id"
    ).first()

    if reference is None:
        return None

    # Lock the account first to serialize this operation
    # with credit redemption.
    account = KarmaAccount.objects.select_for_update().filter(
        pk=reference["account_id"]
    ).first()

    if account is None:
        return None

    credit = KarmaCredit.objects.select_for_update().filter(
        pk=reference["pk"],
        account=account,
    ).first()

    if credit is None:
        return None

    if credit.revoked_at is None:

        credit.revoked_at = timezone.now()
        credit.revocation_reason = reason

        credit.save(update_fields=[
            "revoked_at",
            "revocation_reason",
        ])

    # A previously redeemed credit keeps its redemption.
    # No already-granted bonus slots are removed.
    return credit


# --------------------------------------------------
# 5. REVOKE CREDITS WHEN A QUESTION IS DELETED
# --------------------------------------------------

@transaction.atomic
def revoke_question_credits(question, reason):

    question_id = (
        question.pk if hasattr(question, "pk") else question
    )

    if question_id is None:
        return 0

    account_ids = list(
        KarmaCredit.objects.filter(
            Q(question_id=question_id)
            | Q(source_question_id=question_id),
            revoked_at__isnull=True,
        ).values_list(
            "account_id",
            flat=True
        ).distinct()
    )

    revoked_count = 0
    now = timezone.now()

    # Lock accounts in a consistent order to reduce
    # the possibility of deadlocks.
    for account_id in sorted(account_ids):

        account = KarmaAccount.objects.select_for_update().filter(
            pk=account_id
        ).first()

        if account is None:
            continue

        # Lock all affected credits before updating them.
        credits = list(
            KarmaCredit.objects.select_for_update().filter(
                account=account,
                revoked_at__isnull=True,
            ).filter(
                Q(question_id=question_id)
                | Q(source_question_id=question_id)
            )
        )

        for credit in credits:

            credit.revoked_at = now
            credit.revocation_reason = reason

            credit.save(update_fields=[
                "revoked_at",
                "revocation_reason",
            ])

            revoked_count += 1

    # Redeemed slots are deliberately never deducted.
    return revoked_count
