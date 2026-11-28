import json
import math
import os

from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables from the project's .env file.
load_dotenv()

# The OpenRouter dashboard key is labelled "verf_key".
# Put its actual secret token (sk-or-v1-...) in .env as:
# verf_key=sk-or-v1-your_actual_secret_token
VERF_KEY = os.getenv("verf_key", "").strip()

# OpenRouter's free router automatically selects an available free model.
VERIFIER_MODEL = os.getenv("VERIFIER_MODEL", "openrouter/free")

# Initialize one OpenRouter client. No Gemini client/fallback is used here.
client = (
    OpenAI(
        api_key=VERF_KEY,
        base_url="https://openrouter.ai/api/v1",
    )
    if VERF_KEY
    else None
)


def call_llm(prompt, system_prompt, model=None, json_mode=False):
    """
    Call OpenRouter using its OpenAI-compatible Chat Completions API.

    Returns assistant text, or a string beginning with 'Error:' on failure.
    """
    if client is None:
        return (
            "Error: OpenRouter key is missing. Add the actual API secret "
            "to .env as verf_key=sk-or-v1-... and restart Django."
        )

    request_args = {
        "model": model or VERIFIER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2 if json_mode else 0.0,
    }

    # The free router can choose a model that supports structured JSON output.
    if json_mode:
        request_args["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**request_args)

        if not response.choices:
            return "Error: OpenRouter returned no choices."

        content = response.choices[0].message.content

        if not isinstance(content, str) or not content.strip():
            return "Error: OpenRouter returned empty content."

        return content.strip()

    except Exception as exc:
        # Do not misrepresent provider failures as an incorrect student answer.
        print(f"OpenRouter verification request failed: {exc}")
        return f"Error: OpenRouter request failed: {exc}"


# --------------------------------------------------
# AGENT 1: THE SOLVER
# --------------------------------------------------

def solver(question, domain):
    system = f"""
You are an expert professional in {domain}.

Your task is to solve the user's problem accurately and concisely,
following accepted technical and academic standards.

1. Rely on your own knowledge to produce the reference solution.
2. Do not use any candidate answer to generate the reference solution.
3. Be concise, but include important reasoning, facts, or steps.
4. For subjective questions, explain the generally accepted academic view.
"""
    return call_llm(question, system, VERIFIER_MODEL)


# --------------------------------------------------
# AGENT 2: THE COMPARATOR
# --------------------------------------------------

def comparator(question, reference, target):
    system = """
You are a meticulous technical auditor.

Compare the Reference Solution with the Candidate Answer.
Determine whether the candidate is factually and functionally equivalent.

INSTRUCTIONS:
1. If both convey the same meaning and logic, output exactly:
   NO SEMANTIC DIFFERENCES.
2. If there are logical errors or missing facts, identify them clearly.
3. Ignore tone, formatting, grammar, and variable naming unless they
   change the meaning.
4. If the candidate uses a different but valid approach, identify it as valid.
5. Do not invent errors or omissions that are not supported by the comparison.
"""

    user_input = f"""
[QUESTION]
{question}

[REFERENCE SOLUTION]
{reference}

[CANDIDATE ANSWER]
{target}
"""
    return call_llm(user_input, system, VERIFIER_MODEL)


# --------------------------------------------------
# AGENT 3: THE CRITIC
# --------------------------------------------------

def critic(question, comparison, target):
    system = """
You are an expert domain grader.

Score the Candidate Answer based on factual accuracy and the Audit Report.

INSTRUCTIONS:
1. Prioritize meaning and correctness over wording.
2. Ignore stylistic differences unless they change the meaning.
3. Check whether the candidate contains the important facts and reasoning.
4. Do not penalize a different approach when it is valid.
5. Do not assume the audit report is correct; use the question and candidate
   answer to make the final judgement.

SCORING:
- 1.0: Correct and substantially complete.
- 0.8: Correct with minor omissions.
- 0.5: Partially correct; important concepts are missing.
- 0.0: Incorrect, irrelevant, or dangerously wrong.

Return ONLY one valid JSON object with these keys:
{"score": 0.0, "reasoning": "Concise explanation of factual accuracy"}
The score must be a finite number between 0.0 and 1.0.
"""

    user_input = f"""
[QUESTION]
{question}

[CANDIDATE ANSWER]
{target}

[AUDIT REPORT]
{comparison}
"""
    return call_llm(
        user_input,
        system,
        VERIFIER_MODEL,
        json_mode=True,
    )


# --------------------------------------------------
# JSON RESPONSE PARSER
# --------------------------------------------------

def _parse_verdict(verdict_text):
    """Parse a JSON verdict, allowing optional Markdown code fences."""
    cleaned = verdict_text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    result = json.loads(cleaned)
    score = float(result["score"])

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Score must be a finite number between 0.0 and 1.0.")

    reasoning = str(result.get("reasoning", "")).strip()
    return score, reasoning


# --------------------------------------------------
# MAIN WORKFLOW
# --------------------------------------------------

def verify_answer(question: str, answer_text: str, domain: str):
    """
    Run Solver -> Comparator -> Critic.

    Return the same dictionary contract used by the existing dispatcher.
    """
    reference_solution = solver(question, domain)
    if reference_solution.startswith("Error:"):
        return {
            "score": 0.0,
            "reasoning": reference_solution,
            "audit": "",
            "verified": False,
        }

    comparison = comparator(question, reference_solution, answer_text)
    if comparison.startswith("Error:"):
        return {
            "score": 0.0,
            "reasoning": comparison,
            "audit": "",
            "verified": False,
        }

    verdict_text = critic(question, comparison, answer_text)
    if verdict_text.startswith("Error:"):
        return {
            "score": 0.0,
            "reasoning": verdict_text,
            "audit": comparison,
            "verified": False,
        }

    try:
        score, reasoning = _parse_verdict(verdict_text)
        return {
            "score": score,
            "reasoning": reasoning,
            "audit": comparison,
            "verified": score >= 0.6,
        }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return {
            "score": 0.0,
            "reasoning": f"AI verification failed: {exc}",
            "audit": verdict_text,
            "verified": False,
        }

