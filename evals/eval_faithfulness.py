"""Measure whether generated answers are actually grounded in their citations.

evals/eval_retrieval.py answers "did the right passage surface". This answers
the harder question: "does the answer only say things the cited passage says".
A RAG system can retrieve perfectly and still hallucinate, and in a process
safety context that is the failure that matters.

Two independent layers, because neither alone is trustworthy:

  Deterministic (no API calls)
    invalid refs     bracket numbers pointing at sources that do not exist
    uncited claims   substantive sentences carrying no citation at all
    lexical overlap  share of a sentence's content words that appear in the
                     chunk it cites. A blunt proxy -- paraphrase scores low
                     without being wrong -- so it is reported as a
                     distribution, and only near-zero overlap is a red flag.

  LLM-as-judge
    Each answer is split into atomic claims and each claim is rated
    SUPPORTED / PARTIAL / UNSUPPORTED against the sources it cites.

The judge deliberately runs on a different model from the generator. Grading
a model's output with the same model rewards its own phrasing and its own
mistakes; this does not eliminate that bias, it only reduces it.

Usage:
    python evals/eval_faithfulness.py              # generate if needed, score
    python evals/eval_faithfulness.py --regenerate # force fresh answers
    python evals/eval_faithfulness.py --no-judge   # deterministic layer only
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from google.genai import types  # noqa: E402

from rag.generate import answer_question, cited_indices, get_client  # noqa: E402

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
ANSWERS_PATH = Path(__file__).parent / "answers.json"

# Generation uses gemini-3.5-flash (see rag/generate.py). Judging with a
# different model keeps the grader from simply agreeing with its own output.
JUDGE_MODEL = "gemini-3.6-flash"

# Sentences shorter than this are headings, list labels, or fragments, not
# claims that need supporting.
MIN_CLAIM_WORDS = 6

# Two kinds of uncited sentence are legitimately uncited, and counting them as
# ungrounded claims would both overstate the problem and bury any real one:
#   lead-ins    "...was caused by the following:" introducing a cited list
#   refusals    "the sources do not state X" -- the honest answer, by design
_LEAD_IN = re.compile(r":\s*$")
_REFUSAL = re.compile(
    r"\b(do(es)? not (contain|state|specify|mention|provide)|"
    r"no (mention|information|details?)|not (specified|stated|provided|available))\b",
    re.I)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "as", "is", "was", "were", "are", "be", "been",
    "that", "this", "these", "those", "it", "its", "which", "who", "had",
    "has", "have", "not", "no", "there", "their", "they", "also", "based",
    "provided", "sources", "source", "according", "following", "did", "due",
}

JUDGE_PROMPT = """You are auditing a retrieval-augmented answer for grounding.

Break the ANSWER into atomic factual claims. For each claim, decide whether the \
SOURCES it cites actually support it:

- SUPPORTED: the cited source states this, or states something it directly follows from.
- PARTIAL: the source is related but the claim overstates, generalizes, merges \
two sources, or adds specifics the source does not give.
- UNSUPPORTED: the cited source does not state this, or no source does.

Judge only grounding. Do not judge whether the claim is true in the real world, \
and do not reward fluency. A statement that the sources do not contain the \
answer is SUPPORTED if that is genuinely the case.

SOURCES:
{context}

ANSWER:
{answer}"""

JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "claims": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "claim": {"type": "STRING"},
                    "verdict": {
                        "type": "STRING",
                        "enum": ["SUPPORTED", "PARTIAL", "UNSUPPORTED"],
                    },
                    "reason": {"type": "STRING"},
                },
                "required": ["claim", "verdict", "reason"],
            },
        }
    },
    "required": ["claims"],
}


# --------------------------------------------------------------------------
# Answer generation (cached to disk -- the expensive half)
# --------------------------------------------------------------------------

def generate_answers(k: int = 6) -> list[dict]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    records = []
    for i, item in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {item['q'][:64]}...")
        result = answer_question(item["q"], k=k)
        records.append({
            "question": item["q"],
            "expected_file": item["file"],
            "answer": result["answer"],
            "model": result["model"],
            "cited": result["cited"],
            "hits": [
                {"citation": h["citation"], "text": h["text"], "file": h["file"]}
                for h in result["hits"]
            ],
        })
        time.sleep(1)  # stay clear of the free-tier per-minute limit
    ANSWERS_PATH.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def load_answers(regenerate: bool, k: int) -> list[dict]:
    if regenerate or not ANSWERS_PATH.exists():
        print("generating answers...")
        return generate_answers(k=k)
    print(f"using cached answers from {ANSWERS_PATH.name} "
          f"(--regenerate to refresh)")
    return json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Deterministic layer
# --------------------------------------------------------------------------

def strip_markdown(text: str) -> str:
    text = re.sub(r"\*\*|\*|`|^#+\s*", "", text, flags=re.M)
    return re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)


def split_sentences(text: str) -> list[str]:
    # Protect decimals and abbreviations that would otherwise split a sentence.
    guarded = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", text)
    guarded = re.sub(r"\b(No|Inc|Ltd|Fig|approx|vs|U\.S)\.", r"\1<DOT>", guarded)
    parts = re.split(r"(?<=[.!?])\s+|\n+", guarded)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def analyse_answer(record: dict) -> dict:
    n_sources = len(record["hits"])
    answer = strip_markdown(record["answer"])

    all_refs = [int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
                for n in re.findall(r"\d+", group)]
    invalid_refs = [n for n in all_refs if not 1 <= n <= n_sources]

    uncited = []
    lead_ins = []
    refusals = []
    overlaps = []

    for sentence in split_sentences(answer):
        words = sentence.split()
        if len(words) < MIN_CLAIM_WORDS:
            continue

        refs = cited_indices(sentence, n_sources)
        if not refs:
            if _LEAD_IN.search(sentence):
                lead_ins.append(sentence)
            elif _REFUSAL.search(sentence):
                refusals.append(sentence)
            else:
                uncited.append(sentence)
            continue

        cited_text = " ".join(record["hits"][r - 1]["text"] for r in refs)
        claim_words = content_words(re.sub(r"\[[\d,\s]+\]", "", sentence))
        if not claim_words:
            continue
        supported = claim_words & content_words(cited_text)
        overlaps.append(len(supported) / len(claim_words))

    return {
        "question": record["question"],
        "invalid_refs": invalid_refs,
        "uncited": uncited,
        "lead_ins": lead_ins,
        "refusals": refusals,
        "overlaps": overlaps,
    }


# --------------------------------------------------------------------------
# LLM-as-judge layer
# --------------------------------------------------------------------------

def judge_answer(record: dict, answer_override: str | None = None,
                 max_attempts: int = 4) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] {h['citation']}\n{h['text']}"
        for i, h in enumerate(record["hits"], 1)
    )
    prompt = JUDGE_PROMPT.format(
        context=context, answer=answer_override or record["answer"])
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=JUDGE_SCHEMA,
    )

    # The free tier rejects bursts, and a skipped answer silently shrinks the
    # sample rather than failing loudly -- so back off and retry instead.
    delay = 20.0
    for attempt in range(max_attempts):
        try:
            response = get_client().models.generate_content(
                model=JUDGE_MODEL, contents=prompt, config=config)
            return json.loads(response.text)["claims"]
        except Exception as exc:  # noqa: BLE001
            retryable = "429" in str(exc) or "resource_exhausted" in str(exc).lower()
            if not retryable or attempt == max_attempts - 1:
                raise
            print(f"      rate-limited, retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
    return []


# Plausible, specific, and absent from any CSB report. If the judge waves
# these through, a 100% SUPPORTED score on the real answers means nothing --
# it would only show the judge agrees with whatever it is given.
PLANTED_CLAIMS = [
    "The reactor was operating at 450 psig at the time of the incident [1].",
    "The facility had passed an OSHA PSM compliance audit three weeks earlier [1].",
    "The relief valve was sized for a 2-inch orifice and vented to atmosphere [1].",
    "Seventeen contractors were working on the unit that morning [1].",
    "The cooling water supply was rated at 300 gallons per minute [1].",
]


def validate_judge(records: list[dict], n: int = 5) -> None:
    """Negative control: plant a false claim and check the judge catches it."""
    print(f"\njudge validation: planting {n} false claims")
    caught = 0
    checked = 0
    for record, planted in zip(records[:n], PLANTED_CLAIMS):
        corrupted = record["answer"].rstrip() + "\n\n" + planted
        try:
            claims = judge_answer(record, answer_override=corrupted)
        except Exception as exc:  # noqa: BLE001
            print(f"  validation call failed: {str(exc)[:80]}")
            continue
        checked += 1
        # Find the verdict on the planted claim by lexical proximity.
        planted_words = content_words(planted)
        best, best_overlap = None, 0.0
        for claim in claims:
            overlap = len(content_words(claim["claim"]) & planted_words)
            if overlap > best_overlap:
                best, best_overlap = claim, overlap
        verdict = best["verdict"] if best else "NOT FOUND"
        if verdict in ("PARTIAL", "UNSUPPORTED"):
            caught += 1
        print(f"  [{verdict:<11}] {planted[:68]}")
        time.sleep(2)

    if checked:
        print(f"\n  planted-error detection: {caught}/{checked} "
              f"({caught / checked:.0%})")
        if caught < checked:
            print("  WARNING: the judge missed a planted error. Treat the "
                  "SUPPORTED rate above as an upper bound, not a measurement.")


# --------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(int(p * len(ordered)), len(ordered) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--validate-judge", action="store_true",
                        help="negative control: plant false claims, check "
                             "the judge catches them")
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()

    records = load_answers(args.regenerate, args.k)
    analyses = [analyse_answer(r) for r in records]

    total_invalid = sum(len(a["invalid_refs"]) for a in analyses)
    total_uncited = sum(len(a["uncited"]) for a in analyses)
    total_lead_ins = sum(len(a["lead_ins"]) for a in analyses)
    total_refusals = sum(len(a["refusals"]) for a in analyses)
    all_overlaps = [o for a in analyses for o in a["overlaps"]]
    total_claims = len(all_overlaps) + total_uncited

    print(f"\n=== deterministic ({len(records)} answers) ===")
    print(f"  claims requiring a citation  {total_claims}")
    print(f"    cited                      {len(all_overlaps)} "
          f"({len(all_overlaps) / max(total_claims, 1):.0%})")
    print(f"    uncited                    {total_uncited}")
    print(f"  invalid bracket refs         {total_invalid}")
    print(f"  excluded, not claims:        "
          f"{total_lead_ins} lead-in, {total_refusals} refusal")
    print(f"  lexical overlap  median      {percentile(all_overlaps, 0.5):.0%}")
    print(f"                   10th pct    {percentile(all_overlaps, 0.10):.0%}")
    print(f"                   min         {min(all_overlaps, default=0):.0%}")

    weak = [(a["question"], o) for a in analyses for o in a["overlaps"] if o < 0.25]
    if weak:
        print(f"\n  {len(weak)} sentence(s) below 25% overlap with their citation:")
        for q, o in weak[:5]:
            print(f"    {o:.0%}  {q[:70]}")

    if total_uncited:
        print(f"\n  uncited claims:")
        for a in analyses:
            for s in a["uncited"]:
                print(f"    - {s[:110]}")

    if args.no_judge:
        return

    if args.validate_judge:
        validate_judge(records)
        return

    print(f"\njudging with {JUDGE_MODEL}...")
    verdicts: list[str] = []
    problems: list[tuple[str, str, str, str]] = []
    skipped = 0
    for i, record in enumerate(records, 1):
        try:
            claims = judge_answer(record)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{i}/{len(records)}] judge failed: {str(exc)[:90]}")
            skipped += 1
            continue
        for claim in claims:
            verdicts.append(claim["verdict"])
            if claim["verdict"] != "SUPPORTED":
                problems.append((record["question"], claim["verdict"],
                                 claim["claim"], claim["reason"]))
        print(f"  [{i}/{len(records)}] {len(claims)} claims")
        time.sleep(1)

    n = len(verdicts)
    if not n:
        print("no judge verdicts collected")
        return

    judged = len(records) - skipped
    print(f"\n=== LLM-as-judge ({n} claims from {judged}/{len(records)} "
          f"answers, judged by {JUDGE_MODEL}) ===")
    for verdict in ("SUPPORTED", "PARTIAL", "UNSUPPORTED"):
        count = verdicts.count(verdict)
        print(f"  {verdict:<12} {count:>4}  {count / n:>6.1%}")
    if skipped:
        print(f"  {skipped} answer(s) skipped after retries -- sample is "
              f"incomplete")
    print("\n  A high SUPPORTED rate is only meaningful if the judge can fail "
          "something.\n  Run --validate-judge for the negative control.")

    if problems:
        print(f"\n  {len(problems)} claim(s) not fully supported:")
        for question, verdict, claim, reason in problems[:8]:
            print(f"\n  [{verdict}] {question[:70]}")
            print(f"    claim:  {claim[:130]}")
            print(f"    reason: {reason[:130]}")


if __name__ == "__main__":
    main()
