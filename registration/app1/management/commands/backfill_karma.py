
from itertools import groupby

from django.core.management.base import BaseCommand

from ...models import (
    Answer,
    KarmaAccount,
    KarmaCredit,
    KarmaRedemption,
)

from ...karma import (
    MIN_VERIFIED_SCORE,
    award_eligible_answer,
    redeem_available_credits,
)


class Command(BaseCommand):
    help = (
        "Backfill Karma credits for historical verified answers."
    )

    def handle(self, *args, **options):

        stats = {
            "accounts_processed": 0,
            "processed": 0,
            "credited": 0,
            "self_answer_excluded": 0,
            "duplicate_skipped": 0,
            "already_processed": 0,
            "redemptions_created": 0,
            "unexpected_skipped": 0,
        }

        accounts = KarmaAccount.objects.select_related(
            "user"
        ).filter(
            user__is_staff=False,
            user__is_superuser=False,
        ).order_by("pk")

        self.stdout.write(
            "Starting historical Karma credit backfill..."
        )

        for account in accounts.iterator(chunk_size=100):

            stats["accounts_processed"] += 1

            redemptions_before = KarmaRedemption.objects.filter(
                account=account
            ).count()

            answers = Answer.objects.filter(
                user_id=account.user_id,
                ai_score__gte=MIN_VERIFIED_SCORE,
            ).select_related(
                "question",
                "user",
            ).order_by(
                "question_id",
                "created_at",
                "pk",
            )

            # Group verified answers by question.
            # Ordering ensures the earliest answer comes first.
            grouped_answers = groupby(
                answers.iterator(chunk_size=500),
                key=lambda answer: answer.question_id,
            )

            for question_id, answer_group in grouped_answers:

                group = list(answer_group)

                eligible_answers = []

                # Exclude self-answers.
                for answer in group:

                    if answer.user_id == answer.question.user_id:
                        stats["self_answer_excluded"] += 1
                        continue

                    eligible_answers.append(answer)

                if not eligible_answers:
                    continue

                # One credit per student per question.
                # The first answer is the earliest qualifying answer.
                earliest_answer = eligible_answers[0]

                stats["processed"] += 1

                # Skip additional eligible answers for the same question.
                stats["duplicate_skipped"] += (
                    len(eligible_answers) - 1
                )

                # Preserve any existing ledger entry,
                # including redeemed or revoked credits.
                existing_credit = KarmaCredit.objects.filter(
                    account=account,
                    source_question_id=question_id,
                ).exists()

                if existing_credit:
                    stats["already_processed"] += 1
                    continue

                # Use the same safe service as normal answer verification.
                credit = award_eligible_answer(earliest_answer)

                if credit is not None:
                    stats["credited"] += 1

                else:
                    # Handle a possible concurrent creation safely.
                    existing_credit = KarmaCredit.objects.filter(
                        account=account,
                        source_question_id=question_id,
                    ).exists()

                    if existing_credit:
                        stats["already_processed"] += 1
                    else:
                        stats["unexpected_skipped"] += 1

                        self.stdout.write(
                            self.style.WARNING(
                                f"Could not process account "
                                f"{account.pk}, question {question_id}"
                            )
                        )

            # Redeem any complete groups of three credits.
            # This also handles previously available, unredeemed credits.
            redeem_available_credits(account)

            redemptions_after = KarmaRedemption.objects.filter(
                account=account
            ).count()

            stats["redemptions_created"] += (
                redemptions_after - redemptions_before
            )

        # Final report
        self.stdout.write("")
        self.stdout.write(
            self.style.SUCCESS(
                "Historical Karma backfill completed."
            )
        )

        self.stdout.write(
            f"Accounts processed: {stats['accounts_processed']}"
        )

        self.stdout.write(
            f"Processed student/question groups: {stats['processed']}"
        )

        self.stdout.write(
            f"New credits created: {stats['credited']}"
        )

        self.stdout.write(
            f"Self-answers excluded: {stats['self_answer_excluded']}"
        )

        self.stdout.write(
            f"Duplicate answers skipped: {stats['duplicate_skipped']}"
        )

        self.stdout.write(
            f"Already-processed groups skipped: {stats['already_processed']}"
        )

        self.stdout.write(
            f"New redemptions created: {stats['redemptions_created']}"
        )

        self.stdout.write(
            f"Unexpected skips: {stats['unexpected_skipped']}"
        )
