
import json
import math
import os

from dotenv import load_dotenv
from openai import OpenAI

# Gemini is an optional fallback. If its package is missing,
# OpenRouter can still work normally.
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

# Primary: OpenRouter
VERF_KEY = (
    os.getenv("verf_key")
    or os.getenv("VERF_KEY")
    or os.getenv("OPENROUTER_API_KEY")
    or ""
).strip()

VERIFIER_MODEL = os.getenv(
    "VERIFIER_MODEL",
    "openrouter/free"
)

# Fallback: Gemini
GEMINI_KEY = (
    os.getenv("GEMINI_API_KEY_VERIFIER")
    or os.getenv("GEMINI_API_KEY_MENTOR")
    or ""
).strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_VERIFIER_MODEL",
    "gemini-3.5-flash-lite"
)

openrouter_client = (
    OpenAI(
        api_key=VERF_KEY,
        base_url="https://openrouter.ai/api/v1",
        timeout=45.0,
    )
    if VERF_KEY else None
)

gemini_client = (
    genai.Client(api_key=GEMINI_KEY)
    if GEMINI_KEY and genai is not None
    else None
)


# ==========================================
# LENIENT EXAMINER PROMPT
# ==========================================

EXAMINER_PROMPT = """
You are Acabuddy's friendly and fair school-level AI examiner.

Your job is to evaluate student answers fairly.
You are NOT a strict academic examiner.

IMPORTANT PHILOSOPHY:
Reward understanding, not perfect wording.

GENERAL RULES:

1. Understand what the question is asking before grading.
2. Accept answers that are relevant and substantially correct.
3. Give partial credit generously.
4. Do not require students to reproduce a textbook answer.
5. Accept short answers if they communicate the correct idea.
6. Ignore minor grammar, spelling and formatting mistakes.
7. Do not demand unnecessary technical details.
8. Do not penalize students for using simpler language.
9. Different explanations and valid approaches must receive credit.
10. Never invent requirements that the question did not ask for.

QUESTION INTERPRETATION:

A short question can be a complete question.

Examples:
- "Explain digestion system"
- "Define photosynthesis"
- "What is Newton's third law?"
- "Describe the water cycle."

Treat these as complete academic questions.

Do NOT complain that the question lacks details if its
main educational purpose is understandable.

SPECIAL RULE FOR EXPLAIN / DESCRIBE QUESTIONS:

Be especially generous with explanatory questions.

For these questions:
- A simple explanation of the central concept deserves credit.
- A correct basic function or purpose deserves credit.
- Relevant processes, examples or components deserve extra credit.
- Missing minor details should NOT cause a zero score.
- Do not require every organ, stage, component or technical detail.
- A concise but correct explanation can receive a high score.

PARTIAL CREDIT:

Give credit when an answer contains meaningful correct information,
even if it is incomplete.

An answer with one or two correct central ideas may receive 0.60-0.70.

A mostly correct but incomplete answer may receive 0.70-0.85.

A strong and substantially complete answer may receive 0.85-1.00.

An answer that is related but very vague can receive 0.40-0.59.

An unrelated or fundamentally incorrect answer should receive 0.00-0.30.

IMPORTANT:
Do not give 0.0 just because the answer is short.
Do not give 0.0 because a reference solution contains details
that the student was never explicitly required to provide.

However, do not reward completely irrelevant answers or
statements that are fundamentally factually incorrect.

SCORING:
1.00 = Excellent and substantially complete.
0.85 = Very good, with minor omissions.
0.70 = Correct basic understanding, some missing details.
0.60 = Meaningfully relevant and partially correct.
0.40 = Weak or vague understanding.
0.20 = Barely relevant.
0.00 = Unrelated or fundamentally incorrect.

The final score must be between 0.0 and 1.0.

Return ONLY valid JSON:

{
    "score": 0.0,
    "reasoning": "Friendly, short explanation of the student's result.",
    "audit": "Briefly identify what was correct and what was missing."
}
"""


# ==========================================
# OPENROUTER REQUEST
# ==========================================

def call_openrouter(prompt, system_prompt, json_mode=False):

    if openrouter_client is None:
        raise RuntimeError("OpenRouter API key is missing.")

    request_args = {
        "model": VERIFIER_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.1,
        "max_tokens": 700,
    }

    if json_mode:
        request_args["response_format"] = {
            "type": "json_object"
        }

    response = openrouter_client.chat.completions.create(
        **request_args
    )

    if not response.choices:
        raise RuntimeError("OpenRouter returned no choices.")

    content = response.choices[0].message.content

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenRouter returned empty content.")

    return content.strip()


# ==========================================
# GEMINI FALLBACK REQUEST
# ==========================================

def call_gemini(prompt, system_prompt, json_mode=False):

    if gemini_client is None:
        raise RuntimeError("Gemini fallback is not configured.")

    config = {
        "system_instruction": system_prompt,
        "temperature": 0.1,
        "max_output_tokens": 700,
    }

    if json_mode:
        config["response_mime_type"] = "application/json"

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(**config),
    )

    if not response.text or not response.text.strip():
        raise RuntimeError("Gemini returned empty content.")

    return response.text.strip()


# ==========================================
# UNIFIED AI REQUEST WITH FALLBACK
# ==========================================

def call_llm(
    prompt,
    system_prompt,
    model=None,
    json_mode=False,
    force_gemini=False,
):
    """
    Try OpenRouter first.
    If it fails, automatically try Gemini.

    force_gemini=True allows a retry with Gemini
    when the primary model returns invalid JSON.
    """

    if force_gemini:

        try:
            print(f"Acabuddy Verifier: Trying Gemini {GEMINI_MODEL}")

            result = call_gemini(
                prompt,
                system_prompt,
                json_mode=json_mode,
            )

            print("Acabuddy Verifier: Gemini succeeded.")
            return result

        except Exception as exc:
            print(
                f"Gemini fallback failed: "
                f"{type(exc).__name__}: {exc}"
            )

            return f"Error: All available AI providers failed. {exc}"

    # PRIMARY: OPENROUTER
    if openrouter_client is not None:

        try:
            print(f"Acabuddy Verifier: Trying {model or VERIFIER_MODEL}")

            result = call_openrouter(
                prompt,
                system_prompt,
                json_mode=json_mode,
            )

            print("Acabuddy Verifier: OpenRouter succeeded.")
            return result

        except Exception as exc:
            print(
                f"OpenRouter failed: "
                f"{type(exc).__name__}: {exc}"
            )

    # FALLBACK: GEMINI
    if gemini_client is not None:

        try:
            print(f"Acabuddy Verifier: Switching to Gemini {GEMINI_MODEL}")

            result = call_gemini(
                prompt,
                system_prompt,
                json_mode=json_mode,
            )

            print("Acabuddy Verifier: Gemini fallback succeeded.")
            return result

        except Exception as exc:
            print(
                f"Gemini fallback failed: "
                f"{type(exc).__name__}: {exc}"
            )

            return f"Error: Both AI providers failed. {exc}"

    return (
        "Error: No working AI provider is configured. "
        "Check your OpenRouter and Gemini API keys."
    )


# ==========================================
# JSON PARSER
# ==========================================

def _parse_verdict(verdict_text):

    cleaned = verdict_text.strip()

    # Remove Markdown code fences.
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    # Find JSON even if the model adds surrounding text.
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    result = json.loads(cleaned[start:end + 1])

    score = float(result["score"])

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Invalid score.")

    reasoning = str(
        result.get("reasoning", "Answer evaluated.")
    ).strip()

    audit = str(
        result.get("audit", "Direct evaluation against the question.")
    ).strip()

    return score, reasoning, audit


# ==========================================
# MAIN ANSWER VERIFICATION
# ==========================================

def verify_answer(question: str, answer_text: str, domain: str):

    """
    Acabuddy answer verification.

    1. Directly evaluates the answer against the question.
    2. Uses forgiving school-level grading.
    3. Uses OpenRouter as primary.
    4. Uses Gemini automatically as fallback.
    5. Preserves the existing dispatcher result format.
    """

    if not question or not str(question).strip():

        return {
            "score": 0.0,
            "reasoning": "The question is missing.",
            "audit": "",
            "verified": False,
        }

    if not answer_text or not str(answer_text).strip():

        return {
            "score": 0.0,
            "reasoning": "Please write an answer before submitting.",
            "audit": "",
            "verified": False,
        }

    question = str(question).strip()
    answer_text = str(answer_text).strip()
    domain = str(domain or "General").strip()

    user_prompt = f"""
Evaluate this student's answer.

[SUBJECT / DOMAIN]
{domain}

[QUESTION]
{question}

[STUDENT ANSWER]
{answer_text}

IMPORTANT GRADING REMINDERS:

- First understand the actual question.
- Treat short educational questions as complete when understandable.
- For "Explain" questions, accept simple, relevant explanations.
- Reward correct basic concepts.
- Do not demand a complete textbook explanation.
- Do not invent missing requirements.
- Give partial credit generously.
- An answer can be correct even if it uses different wording.
- If the answer contains a relevant correct explanation,
  do not automatically give it a low score.

Return the required JSON verdict.
"""

    # First attempt: OpenRouter, then automatic Gemini fallback.
    verdict_text = call_llm(
        user_prompt,
        EXAMINER_PROMPT,
        json_mode=True,
    )

    if verdict_text.startswith("Error:"):

        return {
            "score": 0.0,
            "reasoning": (
                "AI verification is temporarily unavailable. "
                "Please try again later."
            ),
            "audit": verdict_text,
            "verified": False,
        }

    # Parse result.
    try:

        score, reasoning, audit = _parse_verdict(verdict_text)

    except (json.JSONDecodeError, KeyError, TypeError, ValueError):

        print(
            "Acabuddy Verifier: Primary response was not valid JSON. "
            "Retrying with Gemini."
        )

        # Retry once with Gemini if primary output is malformed.
        fallback_text = call_llm(
            user_prompt,
            EXAMINER_PROMPT,
            json_mode=True,
            force_gemini=True,
        )

        if fallback_text.startswith("Error:"):

            return {
                "score": 0.0,
                "reasoning": "AI verification failed. Please try again.",
                "audit": fallback_text,
                "verified": False,
            }

        try:

            score, reasoning, audit = _parse_verdict(fallback_text)

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:

            return {
                "score": 0.0,
                "reasoning": f"Could not read the AI verdict: {exc}",
                "audit": "",
                "verified": False,
            }

    print(f"Acabuddy Verifier final score: {score}")

    return {
        "score": score,
        "reasoning": reasoning,
        "audit": audit,
        "verified": score >= 0.60,
    }
