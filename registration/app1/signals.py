
from django.db.models.signals import pre_delete
from django.dispatch import receiver

from .models import Answer, Question
from .karma import revoke_answer_credit, revoke_question_credits


@receiver(pre_delete, sender=Answer)
def handle_answer_deletion(sender, instance, **kwargs):
    """
    Revoke the answer's Karma credit before Django
    clears the Answer foreign key.
    """
    revoke_answer_credit(
        instance,
        reason="Answer deleted"
    )


@receiver(pre_delete, sender=Question)
def handle_question_deletion(sender, instance, **kwargs):
    """
    Revoke all remaining credits associated with
    the question before Django clears its references.
    """
    revoke_question_credits(
        instance,
        reason="Question deleted"
    )
