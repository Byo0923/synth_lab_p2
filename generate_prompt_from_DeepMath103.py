# generate_prompt.py
# プロンプト生成用候補リストと get_candidate 関数を提供

import random
import json

__all__ = ["generate_prompt"]

from string import ascii_lowercase, ascii_uppercase

def draw_choices_format(n: int | None = None,
                        style: str | None = None,
                        seed: int | None = None,
                        as_json: bool = True):
    """
    n:   選択肢数（Noneなら3〜6からランダム）
    style: 'digits' | 'lower' | 'upper'（Noneならランダム）
           digits = (1)(2)(3)...
           lower  = (a)(b)(c)...
           upper  = (A)(B)(C)...
    seed: 乱数シード（再現用）
    as_json: Trueなら JSON 配列文字列を返す（promptにそのまま埋め込みやすい）

    returns:
        choices_format (str)  … 例: '["(A)","(B)","(C)","(D)"]'
        labels (list[str])    … 例: ['(A)','(B)','(C)','(D)']
        meta (dict)           … {'n': 4, 'style': 'upper'}
    """
    rng = random.Random(seed)

    if n is None:
        n = rng.randint(3, 6)
    if style is None:
        style = rng.choice(["digits", "lower", "upper"])

    if style == "digits":
        labels = [f"({i})" for i in range(1, n + 1)]
    elif style == "lower":
        labels = [f"({c})" for c in ascii_lowercase[:n]]
    elif style == "upper":
        labels = [f"({c})" for c in ascii_uppercase[:n]]
    else:
        raise ValueError("style must be one of: 'digits', 'lower', 'upper'")

    choices_format = json.dumps(labels, ensure_ascii=False) if as_json else ", ".join(labels)
    return choices_format, labels, {"n": n, "style": style}

# 候補リスト定義
math_personalities = [
    "passionate", "enthusiastic", "curious", "creative", "imaginative", "innovative", "inventive",
    "resourceful", "ambitious", "driven", "motivated", "dedicated", "diligent", "hardworking",
    "persistent", "perseverant", "resilient", "tenacious", "patient", "calm", "composed", "stoic",
    "focused", "determined", "disciplined", "organized", "systematic", "methodical", "structured",
    "efficient", "meticulous", "detail-oriented", "accurate", "precise", "rigorous", "thorough",
    "analytic", "logical", "rational", "critical", "skeptical", "questioning", "probing", "observant",
    "insightful", "intuitive", "abstract-minded", "conceptual", "symbolic-thinking", "pattern-seeking",
    "spatial-thinking", "visual-thinking", "geometric-thinking", "experimental", "empirical",
    "data-driven", "evidence-based", "probabilistic", "statistical", "algorithmic", "computational",
    "axiomatic", "proof-driven", "deductive", "inductive", "heuristic", "optimistic", "pessimistic",
    "realistic", "pragmatic", "philosophical", "contemplative", "reflective", "self-critical",
    "perfectionistic", "risk-averse", "risk-taking", "open-minded", "versatile", "flexible", "adaptive",
    "collaborative", "team-oriented", "cooperative", "supportive", "mentoring", "introverted",
    "extroverted", "communicative", "articulate", "didactic", "pedagogical", "eloquent", "persuasive",
    "leadership-minded", "visionary", "strategic", "big-picture thinker", "holistic",
    "interdisciplinary", "multidisciplinary", "cross-cultural", "international", "networking",
    "entrepreneurial", "ethical", "integrity-driven", "humble", "modest", "confident", "self-aware",
    "competitive", "independent", "autonomous", "self-directed", "goal-oriented", "deadline-oriented",
    "results-driven", "applied-oriented", "theory-oriented", "pure-math-minded", "foundational",
    "practical", "solution-focused", "concept-exploring", "knowledge-seeking", "ingenious", "original",
    "nonconformist", "maverick", "iconoclastic", "discoursive", "debate-loving", "collaborative-spirit",
    "pedantic", "precocious", "metatheoretic", "symbol-manipulating", "innovation-driven",
    "curiosity-driven", "detail-loving", "theorem-proving", "algorithm-designing", "notation-obsessed",
    "formalistic", "constructive", "discrete-minded", "continuous-minded", "model-building",
    "simulation-oriented", "numerical-oriented", "editorial", "reviewer-minded", "grant-seeking",
    "lab-leading", "conference-enthusiast", "paper-writing", "problem-posing", "problem-solving",
    "proof-checking", "error-detecting", "precision-obsessed", "symmetry-loving", "invariant-seeking",
    "dimension-thinking", "axiom-hunting", "notation-inventing"
]

academic_roles = [
    "Professor", "Associate Professor", "Assistant Professor", "Lecturer", "Instructor",
    "Postdoctoral Researcher", "Research Fellow", "Research Scientist", "PhD Candidate", "Teaching Assistant"
]

def generate_prompt(line, R_seed):
    choiced_personalitie = random.choice(math_personalities)
    choiced_role = random.choice(academic_roles)
    past_exam = line
    
    prompts = []
    prompt_temp = f"""
    You are a {choiced_personalitie} {choiced_role} in mathematics.
    Convert the past exam text below into valid JSON using this schema:
    {{"Problem": <generate: problem statement>, "Chain of Thought (CoT)": <generate: concise step-by-step reasoning>, "Answer": <generate: final answer>}}
    Requirements:
    - Output JSON only (no extra text before or after).
    - Use double quotes for all keys and strings; no trailing commas.
    - Preserve mathematical notation/LaTeX.
    - If the source is incomplete or corrupted, output nothing.
    - Do not add or rename fields.
    - If multiple problems are present, return a JSON array of such objects; otherwise return a single JSON object.

    === BEGIN PAST EXAM TEXT ===
    {past_exam}
    === END PAST EXAM TEXT ===
    """.strip()
    prompts.append(prompt_temp)


    prompt_temp = f"""
    You are a {choiced_personalitie} {choiced_role} in mathematics.
    Using the past exam text below as a reference, adapt it as needed—but only in ways that do not introduce any contradiction among the Problem, Chain of Thought, and Answer. Ensure full mathematical correctness.

    Produce valid JSON with this schema:
    {{"Problem": "<generate: problem statement>", "Chain of Thought (CoT)": "<generate: concise step-by-step reasoning>", "Answer": "<generate: final answer>"}}

    Rules:
    - Output JSON only (no extra commentary).
    - Use double quotes for all keys and strings; no trailing commas.
    - You may rephrase, reorganize, clarify notation, or replace with equivalent constraints/examples, provided the final result remains consistent.
    - If you change any quantities or conditions, update the reasoning and the answer so that they are fully consistent (no contradictions).
    - If multiple problems are present, return a JSON array of such objects; otherwise return a single JSON object.
    - If the source is incomplete or corrupted, output nothing.

    === BEGIN PAST EXAM TEXT ===
    {past_exam}
    === END PAST EXAM TEXT ===
    """.strip()
    prompts.append(prompt_temp)

    prompt_temp = f"""
    You are a {choiced_personalitie} {choiced_role} in mathematics.
    Using the past exam text below as a reference, rewrite the Chain of Thought with a different approach where feasible (e.g., change the order of steps, use an alternative method, or provide a new decomposition). The top priority is that the Chain of Thought and the Answer are fully consistent. Minor rephrasing of the Problem is allowed, but do not change its mathematical content.

    Produce valid JSON with this schema:
    {{"Problem": "<generate: problem statement>", "Chain of Thought (CoT)": "<generate: concise step-by-step reasoning>", "Answer": "<generate: final answer>"}}

    Rules:
    - Output JSON only (no extra commentary).
    - Use double quotes for all keys and strings; no trailing commas.
    - Do not copy the original reasoning verbatim; present an alternative correct reasoning you understand.
    - Ensure the reasoning strictly supports the final answer (no contradictions).
    - Do not add or rename fields.
    - If multiple problems are present, return a JSON array of such objects; otherwise return a single JSON object.
    - If the source is incomplete or corrupted, output nothing.

    === BEGIN PAST EXAM TEXT ===
    {past_exam}
    === END PAST EXAM TEXT ===
    """.strip()
    prompts.append(prompt_temp)

    choices_format, labels, meta = draw_choices_format(R_seed)
    prompt_temp = f"""
    You are a {choiced_personalitie} {choiced_role} in mathematics.
    Using the past exam text below as a reference, convert it into a **multiple-choice** problem. 
    Embed all options **inside the Problem text itself**. Use the provided choice labels exactly as given and in order: {choices_format}.

    Output JSON only with exactly these keys (use double quotes):
    {{"Problem": "<problem text INCLUDING the labeled choices>",
    "Chain of Thought": "<concise step-by-step reasoning>",
    "Answer": "<one label from the provided choices>"}}

    Rules:
    - Do NOT create a separate "Choices" field; list the choices inside the Problem text with the exact labels from {choices_format} (e.g., A., B., C., ...).
    - The number of options must match the number of labels in {choices_format}.
    - "Answer" must be exactly one of those labels (e.g., "C").
    - Ensure the Chain of Thought and the Answer are fully consistent. If you adjust quantities/conditions, update both accordingly to avoid contradictions.
    - Use double quotes for all keys/strings; no trailing commas; no extra keys.
    - Options must be plausible and mutually exclusive.
    - Preserve mathematical notation/LaTeX as needed.
    - If multiple problems are present, return a JSON array of such objects; otherwise return a single JSON object.
    - If the source is incomplete or corrupted, output nothing.

    === BEGIN PAST EXAM TEXT ===
    {past_exam}
    === END PAST EXAM TEXT ===
    """.strip()
    prompts.append(prompt_temp)

    return prompts
