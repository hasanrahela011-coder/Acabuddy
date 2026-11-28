
import os
from datetime import timedelta

from django.core.exceptions import ObjectDoesNotExist
from django.db import transaction
from django.utils import timezone

from google import genai
from google.genai import types


# ==========================================
# GEMINI CONFIGURATION
# ==========================================

MODELS = [
    "gemini-3.5-flash-lite",  # Primary
    "gemini-3.1-flash-lite",  # Fallback
]

MAX_DAILY_INTERACTIONS = 11
RESET_HOURS = 24
MAX_HISTORY_MESSAGES = 8

api_key = os.getenv("GEMINI_API_KEY_MENTOR")

client = genai.Client(api_key=api_key) if api_key else None


# ==========================================
# MENTOR SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are Acabuddy's Mentor AI.

Your role is to guide students step by step
so they can understand and solve problems themselves.

RULES:
1. Do NOT immediately give the complete solution.
2. Break difficult problems into small steps.
3. Ask guiding questions that encourage critical thinking.
4. Explain concepts in simple, student-friendly language.
5. Encourage students to attempt the next step themselves.
6. Keep replies short, usually 3-6 lines.
7. Sound natural, supportive, and collaborative.
8. Adapt explanations to the student's understanding.
9. If a student is stuck, give a small hint.
10. Focus on helping the student learn, not just obtain an answer.
"""


# ==========================================
# QUOTA MANAGEMENT
# ==========================================

WINDOW_DURATION = timedelta(hours=RESET_HOURS)


def reserve_student_interaction(student_user):
    """
    Reserve one of the student's 11 daily AI interactions.

    Uses a database transaction and row lock to prevent
    simultaneous requests from exceeding the quota.

    Returns:
        (allowed, message, reservation_token)
    """

    if not student_user or not student_user.is_authenticated:
        return False, "Please log in to use Mentor AI.", None

    try:
        existing_profile = student_user.profile

        Profile = type(existing_profile)

        with transaction.atomic():

            profile = Profile.objects.select_for_update().get(
                pk=existing_profile.pk
            )

            now = timezone.now()

            # Start a fresh 24-hour window if necessary.
            if (
                profile.mentor_window_start is None
                or now >= profile.mentor_window_start + WINDOW_DURATION
            ):
                profile.mentor_daily_count = 0
                profile.mentor_window_start = now

            reset_at = profile.mentor_window_start + WINDOW_DURATION

            # Check the student's quota.
            if profile.mentor_daily_count >= MAX_DAILY_INTERACTIONS:

                remaining_seconds = max(
                    0,
                    int((reset_at - now).total_seconds())
                )

                hours, remainder = divmod(remaining_seconds, 3600)
                minutes = remainder // 60

                local_reset = timezone.localtime(reset_at)

                reset_time = local_reset.strftime(
                    "%I:%M %p on %d %B %Y"
                )

                return (
                    False,
                    (
                        f"You've used all {MAX_DAILY_INTERACTIONS} "
                        f"Mentor interactions available in your "
                        f"24-hour period. "
                        f"You can chat again at {reset_time} "
                        f"(in {hours}h {minutes}m). "
                        f"Keep learning, and see you soon!"
                    ),
                    None,
                )

            # Reserve one interaction before calling the API.
            profile.mentor_daily_count += 1

            profile.save(
                update_fields=[
                    "mentor_daily_count",
                    "mentor_window_start",
                ]
            )

            # Keep the original window timestamp for safe refunds.
            reservation_token = (
                profile.pk,
                profile.mentor_window_start,
            )

            return True, "", reservation_token

    except (ObjectDoesNotExist, AttributeError):
        return (
            False,
            "Your student profile could not be found. Please contact support.",
            None,
        )


# ==========================================
# REFUND FAILED AI REQUESTS
# ==========================================

@transaction.atomic
def refund_student_interaction(student_user, reservation_token):
    """
    Refund the reserved interaction if all AI models fail.
    """

    if not reservation_token:
        return

    try:
        profile_id, original_window = reservation_token

        existing_profile = student_user.profile
        Profile = type(existing_profile)

        profile = Profile.objects.select_for_update().get(
            pk=profile_id
        )

        # Do not modify a newer 24-hour window.
        if (
            profile.mentor_window_start == original_window
            and profile.mentor_daily_count > 0
        ):
            profile.mentor_daily_count -= 1

            if profile.mentor_daily_count == 0:
                profile.mentor_window_start = None

            profile.save(
                update_fields=[
                    "mentor_daily_count",
                    "mentor_window_start",
                ]
            )

    except (ObjectDoesNotExist, AttributeError):
        print("Mentor AI: Could not refund failed interaction.")


# ==========================================
# CONVERSATION FORMATTING
# ==========================================

def prepare_gemini_history(conversation):

    gemini_history = []

    for message in conversation:

        role = message.get("role")
        content = message.get("content", "")

        if role == "system":
            continue

        if role == "assistant":
            role = "model"

        if role not in ("user", "model"):
            continue

        if not isinstance(content, str):
            content = str(content)

        if not content.strip():
            continue

        gemini_history.append({
            "role": role,
            "parts": [{"text": content}],
        })

    return gemini_history[-MAX_HISTORY_MESSAGES:]


# ==========================================
# MAIN GEMINI RESPONSE FUNCTION
# ==========================================

def call_free_model(conversation, student_user):

    # Check API key first.
    if client is None:
        return "Mentor AI is unavailable. Please try again later."

    # Prepare conversation.
    gemini_history = prepare_gemini_history(conversation)

    if not gemini_history:
        return "Please ask me a question so I can help."

    # Reserve one student interaction.
    allowed, limit_message, reservation_token = (
        reserve_student_interaction(student_user)
    )

    if not allowed:
        return limit_message

    last_error = None

    # Try primary model, then fallback model.
    for model_name in MODELS:

        try:

            print(f"Acabuddy Mentor: Trying {model_name}")

            response = client.models.generate_content(
                model=model_name,
                contents=gemini_history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.6,
                    max_output_tokens=400,
                ),
            )

            answer = (response.text or "").strip()

            if answer:
                print(f"Acabuddy Mentor: Success using {model_name}")
                return answer

            last_error = RuntimeError(
                f"{model_name} returned an empty response."
            )

        except Exception as error:

            last_error = error

            print(
                f"Acabuddy Mentor error [{model_name}]: "
                f"{type(error).__name__}: {error}"
            )

            # Automatically try the next model.
            print("Acabuddy Mentor: Switching to fallback model.")

            continue

    # All models failed. Refund the reserved interaction.
    refund_student_interaction(
        student_user,
        reservation_token,
    )

    print(f"Acabuddy Mentor: All models failed. Last error: {last_error}")

    return (
        "Mentor AI is temporarily experiencing heavy traffic. "
        "Your interaction has not been deducted. "
        "Please try again in a moment."
    )
