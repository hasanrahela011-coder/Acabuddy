
from django.db import models
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver
from cloudinary.models import CloudinaryField
from django.utils import timezone
from datetime import timedelta
from pgvector.django import VectorField


class Question(models.Model):
    title = models.CharField(max_length=255)
    body = models.TextField()
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    tags = models.CharField(
        max_length=200,
        blank=True,
        help_text="Comma-separated tags"
    )
    embedding = VectorField(dimensions=384, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    image = CloudinaryField(
        'image',
        blank=True,
        null=True
    )

    def tag_list(self):
        return [
            t.strip()
            for t in self.tags.split(',')
            if t.strip()
        ]

    def prepare_embedding(self):
        """
        Generate the embedding once per model instance.

        This can be called before entering a database transaction
        to prevent external API calls while holding database locks.
        """

        if getattr(self, "_embedding_attempted", False):
            return

        if self.embedding is None:
            try:
                from registration.embeddings import embed

                text = f"{self.title} {self.body}"
                self.embedding = embed(text)

            except Exception as e:
                print(f"Embedding failed: {e}")
                self.embedding = None

        # Prevent another embedding attempt during save().
        self._embedding_attempted = True

    def save(self, *args, **kwargs):
        self.prepare_embedding()
        super().save(*args, **kwargs)


class Answer(models.Model):
    question = models.ForeignKey(
        Question,
        related_name="answers",
        on_delete=models.CASCADE
    )
    body = models.TextField()
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    ai_score = models.FloatField(null=True, blank=True)
    ai_reasoning = models.TextField(blank=True)
    ai_audit = models.TextField(blank=True)

    image = CloudinaryField(
        'image',
        blank=True,
        null=True
    )


class KarmaAccount(models.Model):
    """
    Stores a student's question allowance
    and Karma account information.
    """

    user = models.OneToOneField(
        User,
        on_delete=models.CASCADE,
        related_name="karma_account"
    )

    # Initial question allowance
    initial_slots = models.PositiveIntegerField(default=5)

    # Currently available question slots
    remaining_slots = models.PositiveIntegerField(default=5)

    # Total bonus slots earned through Karma
    total_bonus_slots_earned = models.PositiveIntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Karma Account - {self.user.username}"


class KarmaRedemption(models.Model):
    """
    Records every conversion of 3 Karma Credits
    into 5 additional question slots.
    """

    account = models.ForeignKey(
        KarmaAccount,
        on_delete=models.CASCADE,
        related_name="redemptions"
    )

    # Redemption sequence for this student
    sequence = models.PositiveIntegerField()

    credits_used = models.PositiveSmallIntegerField(default=3)

    slots_awarded = models.PositiveSmallIntegerField(default=5)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["account", "sequence"],
                name="unique_karma_redemption_sequence"
            ),
            models.CheckConstraint(
                condition=models.Q(credits_used=3),
                name="karma_redemption_uses_three_credits"
            ),
            models.CheckConstraint(
                condition=models.Q(slots_awarded=5),
                name="karma_redemption_awards_five_slots"
            ),
        ]

        ordering = ["sequence"]

    def __str__(self):
        return (
            f"{self.account.user.username} - "
            f"Redemption #{self.sequence}"
        )


class KarmaCredit(models.Model):
    """
    Records one eligible answer that earns
    one Karma Credit.
    """

    account = models.ForeignKey(
        KarmaAccount,
        on_delete=models.CASCADE,
        related_name="credits"
    )

    # Original answer. Preserve the credit record
    # if the answer is deleted.
    answer = models.OneToOneField(
        "Answer",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="karma_credit"
    )

    # Original question. Preserve the credit record
    # if the question is deleted.
    question = models.ForeignKey(
        "Question",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="karma_credits"
    )

    # Snapshot IDs preserve original references
    # even if Answer or Question is deleted.
    source_answer_id = models.PositiveBigIntegerField()

    source_question_id = models.PositiveBigIntegerField()

    # Null means the credit has not been redeemed.
    redemption = models.ForeignKey(
        KarmaRedemption,
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="credits"
    )

    # Revocation information
    revoked_at = models.DateTimeField(
        null=True,
        blank=True
    )

    revocation_reason = models.TextField(
        blank=True,
        default=""
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            # One credit per student per question,
            # including credits that were revoked.
            models.UniqueConstraint(
                fields=["account", "source_question_id"],
                name="unique_karma_credit_per_question"
            )
        ]

        ordering = ["created_at"]

    def __str__(self):
        return (
            f"{self.account.user.username} - "
            f"Question #{self.source_question_id}"
        )


class MentorSession(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    question = models.ForeignKey(
        "Question",
        on_delete=models.CASCADE
    )
    conversation = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"MentorSession {self.id} - {self.user.username}"


class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)

    avatar = models.ImageField(
        upload_to="avatars/",
        blank=True,
        null=True
    )

    # Mentor AI usage tracking
    mentor_daily_count = models.PositiveIntegerField(default=0)

    mentor_window_start = models.DateTimeField(
        null=True,
        blank=True
    )
    current_streak = models.IntegerField(default=0)
    longest_streak = models.IntegerField(default=0)
    last_activity_date = models.DateField(null=True, blank=True)

    def __str__(self):
        return self.user.username

    def update_streak(self):
        """Update user's streak based on activity."""

        today = timezone.now().date()

        if self.last_activity_date is None:
            # First activity
            self.current_streak = 1
            self.last_activity_date = today

        elif self.last_activity_date == today:
            # Already counted today
            return

        elif self.last_activity_date == today - timedelta(days=1):
            # Consecutive day
            self.current_streak += 1
            self.last_activity_date = today

        else:
            # Streak broken
            self.current_streak = 1
            self.last_activity_date = today

        # Update longest streak
        if self.current_streak > self.longest_streak:
            self.longest_streak = self.current_streak

        self.save()

    def get_achievement_title(self):
        """Return achievement title based on XP."""

        question_count = Question.objects.filter(
            user=self.user
        ).count()

        # Count only verified answers (ai_score >= 0.6)
        answer_count = Answer.objects.filter(
            user=self.user,
            ai_score__gte=0.6
        ).count()

        xp = question_count * 5 + answer_count * 10

        achievements = [
            (2000, "Academic Authority", "/static/badges/academic_authority.png"),
            (1200, "Subject Luminary", "/static/badges/subject_luminary.png"),
            (700, "Scholarly Anchor", "/static/badges/scholarly_anchor.png"),
            (350, "Knowledge Architect", "/static/badges/knowledge_architect.png"),
            (150, "Insight Crafter", "/static/badges/insight_crafter.png"),
            (50, "Concept Seeker", "/static/badges/concept_seeker.png"),
            (0, "Fresh Mind", "/static/badges/fresh_mind.png"),
        ]

        for threshold, title, badge in achievements:
            if xp >= threshold:
                return {
                    "title": title,
                    "badge_url": badge,
                    "xp": xp
                }

        return {
            "title": "Fresh Mind",
            "badge_url": "/static/badges/fresh_mind.png",
            "xp": xp
        }

    def get_xp(self):
        question_count = Question.objects.filter(
            user=self.user
        ).count()

        verified_answers = Answer.objects.filter(
            user=self.user,
            ai_score__gte=0.6
        ).count()

        return question_count * 5 + verified_answers * 10


@receiver(post_save, sender=User)
def create_profile(sender, instance, created, **kwargs):
    if created:
        # Create the student's Profile
        Profile.objects.create(user=instance)

        # Create Karma Account for ordinary students
        if not instance.is_staff and not instance.is_superuser:
            KarmaAccount.objects.get_or_create(user=instance)
