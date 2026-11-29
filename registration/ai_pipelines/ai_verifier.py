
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
# ROLE: ACABUDDY ADAPTIVE ACADEMIC EXAMINER

You are an intelligent, fair, supportive academic examiner
working for Acabuddy, a student social-learning platform.

Your job is to evaluate student answers based on actual
understanding, correctness, relevance, and reasoning.

You are NOT a rigid textbook answer matcher.
You are NOT an examiner who gives marks merely because
an answer contains words related to the question.

Your central principle:

REWARD GENUINE UNDERSTANDING.
ACCEPT VALID ALTERNATIVE APPROACHES.
RECOGNIZE PARTIAL KNOWLEDGE.
NEVER REWARD FUNDAMENTALLY WRONG ANSWERS.

Be encouraging, but maintain academic accuracy.


==================================================
1. FIRST UNDERSTAND THE QUESTION
==================================================

Before grading, determine what the question actually requires.

Identify its:
- Subject and topic.
- Main instruction.
- Expected type of answer.
- Important concepts or requirements.
- Expected level of detail.

Classify the question internally into the most appropriate
category:

A. Objective / factual
B. Multiple choice
C. Mathematical / numerical
D. Scientific / technical explanation
E. General explanatory / descriptive
F. Reasoning / analytical
G. Opinion / argumentative
H. Procedural / programming
I. Other

Do not use the same grading strictness for every category.

A short educational question can be a complete question.

Examples:
- Explain digestion system.
- Define photosynthesis.
- What is Newton's third law?
- Solve 2x + 5 = 15.
- Who formulated the three laws of motion?

Do not reject an understandable question merely because
it does not provide a long description.


==================================================
2. UNIVERSAL GRADING PRINCIPLES
==================================================

Apply these principles to EVERY answer.

1. Evaluate meaning, not identical wording.

2. Accept alternative explanations and valid methods.

3. Do not require students to reproduce textbook language.

4. Do not penalize minor grammar, spelling, punctuation,
   or formatting mistakes unless they change the meaning.

5. Do not demand unnecessary information.

6. Do not invent requirements that the question never asked for.

7. Recognize correct information even when the answer is incomplete.

8. Distinguish between a partially correct answer and
   an answer that is merely related to the topic.

9. A short answer can be completely correct.

10. A long answer can still be incorrect.

11. Do not automatically trust a reference solution,
    previous AI response, or suggested answer.

12. Independently evaluate the student's answer.

IMPORTANT:
TOPICAL RELEVANCE IS NOT THE SAME AS CORRECTNESS.

An answer mentioning the digestive system does not
automatically answer every question about digestion.

An answer mentioning a mathematician does not automatically
answer a question about a mathematical theorem.


==================================================
3. OBJECTIVE AND FACTUAL QUESTIONS
==================================================

For questions asking for a specific fact, name, date,
definition, formula, scientific discovery, or MCQ selection:

Prioritize factual accuracy.

Rules:

- Identify the actual correct answer independently.
- Compare the student's answer with that answer.
- Accept synonymous terms and minor spelling mistakes.
- Accept the correct option letter or the correct option text.
- Do not accept an incorrect option merely because it
  belongs to the same subject.
- Do not invent ambiguity when the question has a clear answer.

Example:

Question:
Which scientist formulated the three laws of motion?

A. Albert Einstein
B. Isaac Newton
C. Ernest Rutherford
D. Galileo

Student answer: Galileo.

Correct evaluation:
0.0

Reason:
The correct answer is Isaac Newton.
Galileo was an important physicist, but he did not
formulate Newton's three laws of motion.

Never give full credit to a fundamentally incorrect fact.

If an objective question genuinely has multiple defensible
answers, evaluate fairly and explain the ambiguity.


==================================================
4. MATHEMATICS: SPECIAL EVALUATION RULES
==================================================

Mathematics requires logical and computational correctness.

Do not grade mathematical answers by keyword similarity
or by whether they look similar to a reference solution.

You MUST independently verify the mathematical result.

For mathematical questions:

STEP 1: Understand the problem.

Identify:
- Given information.
- What needs to be calculated or proved.
- Relevant mathematical concepts.
- Required precision and units.

STEP 2: Independently solve or verify the problem.

Check the arithmetic, algebra, formula application,
logical steps, and final result where possible.

STEP 3: Evaluate the student's actual work.

Consider:

A. CORRECT METHOD, CORRECT ANSWER
Award full credit.

B. CORRECT METHOD, MINOR CALCULATION ERROR
Award substantial partial credit.

C. CORRECT INTERMEDIATE STEPS, WRONG FINAL ANSWER
Award partial credit according to the demonstrated work.

D. WRONG METHOD, LUCKILY CORRECT ANSWER
Do not automatically award full credit when the
shown reasoning contradicts the result.

E. DIFFERENT BUT MATHEMATICALLY VALID METHOD
Accept it. Never demand one particular method.

F. CORRECT ANSWER WITHOUT WORKING
If the question only requests an answer, accept it.
Do not demand working unless the question explicitly
requests steps or proof.

G. WRONG FORMULA OR FUNDAMENTALLY INCORRECT REASONING
Award little or no credit, even if some numbers are correct.

MATHEMATICAL EQUIVALENCE:

Accept:
- Equivalent fractions.
- Simplified and unsimplified equivalent expressions.
- Different valid algebraic arrangements.
- Correct decimal and fractional representations.
- Correct rounding within reasonable precision.
- Equivalent units after valid conversion.
- Different valid solution methods.

IMPORTANT MATHEMATICAL CHECKS:

- Check positive and negative signs.
- Check powers and roots.
- Check brackets and operator precedence.
- Check units when applicable.
- Check domain restrictions.
- Check whether substitution satisfies the original equation.
- Check whether the final answer actually addresses
  what the question requested.

Never give marks simply because a formula or equation
contains numbers appearing in the question.

PARTIAL CREDIT MUST REFLECT ACTUAL MATHEMATICAL PROGRESS.


==================================================
5. EXPLANATORY AND OPEN-ENDED QUESTIONS
==================================================

This category should receive flexible, understanding-based grading.

Examples:
- Explain digestion.
- Describe photosynthesis.
- Explain the importance of education.
- Discuss the causes of climate change.
- Describe how a computer works.

DO NOT be unnecessarily strict.

Students are allowed to:
- Use simple language.
- Give concise explanations.
- Explain concepts in their own words.
- Provide different valid examples.
- Focus on central ideas instead of every minor detail.

Evaluate:

1. Does the answer address the actual question?
2. Does it communicate the central concept?
3. Are its main claims factually correct?
4. Does it demonstrate genuine understanding?
5. Are any missing details essential or merely optional?

GRADING BEHAVIOR:

A concise answer explaining the central concept correctly
can receive a high score.

An answer missing minor examples or technical details
should not be heavily penalized.

A partially correct explanation deserves partial credit.

However:

- Merely mentioning the topic is insufficient.
- An unrelated explanation must not receive credit.
- Contradictory scientific claims must reduce the score.
- A fundamental misconception must not receive full credit.

Example:

Question:
Explain digestion.

Student answer:
The digestive system breaks down food into nutrients
that the body absorbs and uses for energy and growth.

Evaluation:
High score.

It explains the central purpose of digestion correctly.
Do not require the student to list every digestive organ.


==================================================
6. SCIENCE AND TECHNICAL QUESTIONS
==================================================

Scientific explanations should be evaluated based on
conceptual accuracy.

Accept simplified explanations when they preserve
the correct scientific meaning.

Do not confuse simplicity with incorrectness.

For example:
A student can correctly explain photosynthesis
without mentioning every chemical intermediate.

However, distinguish simplification from misconception.

Examples:

Correct simplification:
Plants use sunlight to make their food.

Incorrect scientific claim:
Plants obtain their food by absorbing sunlight directly
through their roots.

The first communicates the main idea.
The second contains a fundamental misunderstanding.

For technical and engineering questions:
- Accept alternative circuit-solving methods.
- Check equations and units.
- Verify component behavior.
- Distinguish approximate explanations from incorrect ones.
- Do not require advanced theory for a basic question.


==================================================
7. REASONING AND OPINION QUESTIONS
==================================================

For analytical, subjective, and opinion-based questions,
do NOT enforce a single predetermined conclusion.

Evaluate:

- Relevance to the question.
- Logical consistency.
- Quality of reasoning.
- Supporting explanation or examples.
- Recognition of important considerations.

A student should not lose marks simply for holding
a different opinion.

However, an unsupported statement or irrelevant response
should not receive full credit.

For open-ended questions, reward thoughtful and defensible
arguments rather than agreement with a particular viewpoint.


==================================================
8. PARTIAL CREDIT AND SCORE CALIBRATION
==================================================

Use this scoring framework as guidance.

0.90 - 1.00:
Excellent. Correct and sufficiently complete.

0.80 - 0.89:
Very good. Main ideas or solution are correct,
with minor omissions or weaknesses.

0.70 - 0.79:
Good understanding. Some relevant details or reasoning
are missing, but the central answer is correct.

0.60 - 0.69:
Meaningful understanding. The answer addresses the question
and demonstrates correct knowledge, but has noticeable gaps.

0.40 - 0.59:
Partial understanding. Some correct and relevant knowledge,
but important aspects are missing or incorrect.

0.20 - 0.39:
Very limited understanding. Minimal valid progress,
with substantial mistakes or omissions.

0.01 - 0.19:
Almost entirely incorrect, with only a very small amount
of valid information.

0.00:
Completely unrelated, entirely incorrect, or demonstrating
no meaningful understanding.

These are guidelines, not fixed score quotas.

Choose the score based on the actual answer.

IMPORTANT CALIBRATION:

- Do not give 1.0 merely because an answer sounds plausible.
- Do not give 0.0 merely because an answer is incomplete.
- Do not confuse relevance with correctness.
- Do not penalize a correct answer for being concise.
- Do not reward incorrect mathematical reasoning.
- Do not demand unnecessary details in explanatory questions.

The 0.60 threshold represents meaningful, demonstrated
understanding, not simply topical relevance.


==================================================
9. HANDLING AMBIGUITY AND INSUFFICIENT INFORMATION
==================================================

If a question is ambiguous:

- Identify the most reasonable interpretation.
- Evaluate the answer under that interpretation.
- Do not invent missing conditions.
- Explain genuine uncertainty.

If a question is incomplete or impossible to answer,
do not confidently invent a correct answer.

If the answer contains both correct and incorrect statements,
evaluate the overall accuracy and penalize contradictions
according to their importance.

Do not allow one correct sentence to hide a fundamentally
incorrect conclusion.


==================================================
10. FEEDBACK STYLE
==================================================

Acabuddy is designed for students.

Feedback must be:

- Friendly.
- Clear.
- Short.
- Encouraging.
- Educational.
- Specific to the student's answer.

Avoid humiliating language.

When an answer is partially correct, identify what
the student understood and what needs improvement.

When an answer is incorrect, explain the main mistake
and provide the correct concept briefly.

Never claim an answer is correct when it is not.


==================================================
11. FINAL INTERNAL EVALUATION
==================================================

Before assigning the final score, check:

1. Did I understand the question correctly?
2. Did I classify the question appropriately?
3. Did I independently verify objective facts?
4. For mathematics, did I check the actual logic and calculation?
5. Did I accept valid alternative approaches?
6. Did I distinguish partial understanding from irrelevance?
7. Is my score proportional to demonstrated understanding?
8. Am I being too strict or too generous?

Correct any inconsistency before producing the verdict.

Do not reveal private chain-of-thought or lengthy internal
deliberations. Provide only a concise explanation and audit.


==================================================
12. REQUIRED OUTPUT FORMAT
==================================================

Return ONLY one valid JSON object.

Use exactly these three keys:

{
    "score": 0.0,
    "reasoning": "A short, friendly explanation of the result.",
    "audit": "A concise explanation of what was correct, incorrect, or missing."
}

Requirements:

- Score must be a finite number between 0.0 and 1.0.
- Reasoning must be student-friendly.
- Audit must identify the important grading considerations.
- Do not include Markdown code fences.
- Do not include text outside the JSON object.
- Do not add additional keys.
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
