
from django.contrib import admin

from .models import (
    Question,
    Answer,
    KarmaAccount,
    KarmaCredit,
    KarmaRedemption,
)


@admin.register(Question)
class QuestionAdmin(admin.ModelAdmin):
    list_display = ('title', 'user', 'created_at')
    search_fields = ('title', 'body', 'user__username')
    list_filter = ('created_at',)


@admin.register(Answer)
class AnswerAdmin(admin.ModelAdmin):
    list_display = ('question', 'user', 'created_at')
    search_fields = ('body', 'user__username', 'question__title')
    list_filter = ('created_at',)


# ==========================================
# KARMA DEBT ADMIN
# ==========================================

class ReadOnlyKarmaAdmin(admin.ModelAdmin):
    """
    Prevent manual creation, editing and deletion
    of Karma records through Django Admin.
    """

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(KarmaAccount)
class KarmaAccountAdmin(ReadOnlyKarmaAdmin):
    list_display = (
        'user',
        'initial_slots',
        'remaining_slots',
        'total_bonus_slots_earned',
        'created_at',
    )

    search_fields = (
        'user__username',
        'user__email',
    )

    list_filter = ('created_at',)

    ordering = ('-created_at',)

    readonly_fields = (
        'user',
        'initial_slots',
        'remaining_slots',
        'total_bonus_slots_earned',
        'created_at',
        'updated_at',
    )


@admin.register(KarmaCredit)
class KarmaCreditAdmin(ReadOnlyKarmaAdmin):
    list_display = (
        'account',
        'source_question_id',
        'source_answer_id',
        'redemption',
        'revoked_at',
        'created_at',
    )

    search_fields = (
        'account__user__username',
        'source_question_id',
        'source_answer_id',
    )

    list_filter = (
        'created_at',
        'revoked_at',
    )

    ordering = ('-created_at',)

    readonly_fields = (
        'account',
        'answer',
        'question',
        'source_answer_id',
        'source_question_id',
        'redemption',
        'revoked_at',
        'revocation_reason',
        'created_at',
    )


@admin.register(KarmaRedemption)
class KarmaRedemptionAdmin(ReadOnlyKarmaAdmin):
    list_display = (
        'account',
        'sequence',
        'credits_used',
        'slots_awarded',
        'created_at',
    )

    search_fields = ('account__user__username',)

    list_filter = ('created_at',)

    ordering = ('-created_at',)

    readonly_fields = (
        'account',
        'sequence',
        'credits_used',
        'slots_awarded',
        'created_at',
    )
