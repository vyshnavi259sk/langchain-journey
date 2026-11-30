"""
Day 19: Structured Output -- Pydantic schemas with with_structured_output()
and PydanticOutputParser.

Every day since Day 6 has ended a chain with StrOutputParser(): the model's
answer comes back as one plain string, and if anything downstream needs a
specific field out of it (a rating, a list of tags, a boolean flag) that
means regex-ing or eyeballing free text. Today's topic is making the LLM
return a *typed, validated* Python object instead -- the mechanism every
agent framework (including this project's own tool-calling days, 9-13)
relies on under the hood to turn model output into something code can use
safely.

Two different mechanisms are covered, because they solve the same problem
two different ways and it matters which one is available:

1. ``with_structured_output(PydanticModel)`` -- the modern, *recommended*
   approach. It wraps the chat model so that calling it returns an already-
   validated instance of your Pydantic model directly. Under the hood, for
   a tool-calling-capable model, this works by binding your schema as a
   single "tool" the model is forced to call (exactly the tool-calling
   machinery from Day 9), then parsing the tool-call arguments back into
   your Pydantic class -- so this day is a direct continuation of Day 9's
   ``bind_tools``, applied to data extraction instead of action-taking.

2. ``PydanticOutputParser`` -- the older, model-agnostic approach, for a
   model (or API) with no native structured-output/tool-calling support.
   ``parser.get_format_instructions()`` generates a textual description of
   the exact JSON shape required (including the schema), which gets
   injected into the prompt; the model is asked to reply in that shape as
   plain text, and ``parser.parse(raw_text)`` turns that text back into a
   validated Pydantic object -- or raises ``OutputParserException`` if the
   model didn't comply, which is the new failure mode this approach has
   that the tool-calling approach mostly avoids.

Why it matters: "the model answered" and "the model answered usefully" are
different claims. A Pydantic schema makes the *shape* of a correct answer
explicit and machine-checkable (required fields, types, value constraints
via validators) instead of hoping a human reading the text gets the same
information out of it reliably every time -- essential the moment any code
downstream (a database write, a UI render, another function call) needs to
consume the model's answer programmatically.

This project has no GROQ_API_KEY configured in this environment, so (same
offline-first pattern as every agent day since Day 9) a small deterministic
extractor stands in for the real ChatGroq call, and the demo clearly labels
which mode it ran in. The deterministic stand-in is deliberately naive
(keyword/regex based) -- its job is only to exercise the Pydantic
validation and parser plumbing end-to-end without a network call, not to be
a good review-summarizer.
"""

import os
import re

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. The Pydantic schema the model's output must satisfy
# ---------------------------------------------------------------------------
class MovieReview(BaseModel):
    """Structured summary the model should extract from a free-text review."""

    title: str = Field(description="The movie's title, as written in the review")
    rating: int = Field(description="Star rating out of 5, as an integer 1-5")
    sentiment: str = Field(description="One of: positive, negative, mixed")
    one_line_summary: str = Field(description="A single sentence summarizing the review")
    recommended: bool = Field(description="Whether the reviewer would recommend the movie")

    @field_validator("rating")
    @classmethod
    def rating_in_range(cls, v: int) -> int:
        # This is the kind of constraint free-text output can silently violate
        # (a model confidently saying "rating: 7/5") but a Pydantic model
        # catches deterministically, every time, with no extra prompting.
        if not 1 <= v <= 5:
            raise ValueError(f"rating must be between 1 and 5, got {v}")
        return v

    @field_validator("sentiment")
    @classmethod
    def sentiment_is_known(cls, v: str) -> str:
        allowed = {"positive", "negative", "mixed"}
        v_lower = v.strip().lower()
        if v_lower not in allowed:
            raise ValueError(f"sentiment must be one of {allowed}, got {v!r}")
        return v_lower


SAMPLE_REVIEWS = [
    (
        "Dune: Part Two blew me away. The sound design alone is worth the "
        "ticket price, and Villeneuve finally nails the scale this book "
        "deserves. Easily 5 out of 5, go see it on the biggest screen you can."
    ),
    (
        "I wanted to like The Gray Man but the plot is a mess and the action "
        "scenes blur together after the first twenty minutes. Some fun "
        "moments, but I can't recommend it. Maybe 2 out of 5."
    ),
    (
        "Poor Things is gorgeous to look at and Emma Stone is fantastic, but "
        "the back half drags and the ending feels rushed. Mixed feelings "
        "overall -- 3 out of 5, worth a watch but go in with tempered "
        "expectations."
    ),
]


# ---------------------------------------------------------------------------
# 2a. Modern approach: with_structured_output() (only runs with a real key)
# ---------------------------------------------------------------------------
def extract_with_structured_output(review_text: str) -> MovieReview:
    """Use ChatGroq.with_structured_output() to get a validated MovieReview
    directly -- no manual parsing step at all."""
    from langchain_groq import ChatGroq

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    structured_llm = llm.with_structured_output(MovieReview)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Extract a structured review summary from the user's text."),
            ("human", "{review}"),
        ]
    )
    chain = prompt | structured_llm
    return chain.invoke({"review": review_text})


# ---------------------------------------------------------------------------
# 2b. Deterministic offline stand-in for the with_structured_output() path
# ---------------------------------------------------------------------------
def _fake_llm_extract(review_text: str) -> dict:
    """A naive, keyword/regex-based stand-in for what an LLM tool-call would
    return, so the Pydantic validation path is exercised with no network
    call. Deliberately simple -- the point of this day is the schema and
    parser plumbing, not review-summarization quality."""
    rating_match = re.search(r"(\d)\s*(?:out of|/)\s*5", review_text)
    rating = int(rating_match.group(1)) if rating_match else 3

    positive_words = ["blew me away", "fantastic", "gorgeous", "nails", "easily 5"]
    negative_words = ["mess", "drags", "can't recommend", "blur together"]
    has_positive = any(w in review_text.lower() for w in positive_words)
    has_negative = any(w in review_text.lower() for w in negative_words)

    if has_positive and has_negative:
        sentiment = "mixed"
    elif has_negative:
        sentiment = "negative"
    elif has_positive:
        sentiment = "positive"
    else:
        sentiment = "mixed"

    title_match = re.match(r"^([A-Z][\w:,' ]{2,40}?)\s+(?:blew|is|I wanted)", review_text)
    title = title_match.group(1).strip() if title_match else review_text.split(".")[0][:40]

    recommended = rating >= 3 and sentiment != "negative"

    first_sentence = review_text.split(".")[0].strip() + "."

    return {
        "title": title,
        "rating": rating,
        "sentiment": sentiment,
        "one_line_summary": first_sentence,
        "recommended": recommended,
    }


def extract_offline(review_text: str) -> MovieReview:
    """Runs the deterministic extractor and validates its output through the
    *same* Pydantic model a real with_structured_output() call would use --
    proving the validation contract is identical regardless of what produced
    the raw field values."""
    raw = _fake_llm_extract(review_text)
    return MovieReview.model_validate(raw)


# ---------------------------------------------------------------------------
# 3. PydanticOutputParser: the model-agnostic, prompt-based approach
# ---------------------------------------------------------------------------
def build_format_instructed_prompt() -> tuple[ChatPromptTemplate, PydanticOutputParser]:
    """Builds the PydanticOutputParser + a prompt carrying its format
    instructions, for a model with no native tool-calling/structured-output
    support (an older model, or a raw completion API like day4.py's direct
    Groq HTTP call)."""
    parser = PydanticOutputParser(pydantic_object=MovieReview)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Extract a structured review summary from the user's text.\n"
                "{format_instructions}",
            ),
            ("human", "{review}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def demo_pydantic_output_parser_success():
    """Shows PydanticOutputParser.parse() succeeding on well-formed JSON text
    -- standing in for what a model's raw text reply would look like if it
    followed the format instructions correctly."""
    parser = PydanticOutputParser(pydantic_object=MovieReview)
    # This is what a model's raw string reply would look like if it followed
    # parser.get_format_instructions() correctly.
    well_formed_reply = """
    {
        "title": "Dune: Part Two",
        "rating": 5,
        "sentiment": "positive",
        "one_line_summary": "A visually stunning, well-paced sequel.",
        "recommended": true
    }
    """
    review = parser.parse(well_formed_reply)
    return review


def demo_pydantic_output_parser_failure():
    """Shows the two distinct ways this can fail, and that both are caught
    deterministically instead of propagating a confusing downstream error:

    1. Malformed JSON entirely (the model didn't follow the format at all)
       -> OutputParserException from the parser itself.
    2. Valid JSON, but a field violates the schema's own constraints (rating
       out of range, unknown sentiment) -> ValidationError from Pydantic,
       surfaced through the parser.
    """
    parser = PydanticOutputParser(pydantic_object=MovieReview)

    not_json_at_all = "Sure! This movie was great, I'd give it a solid 5 stars."
    try:
        parser.parse(not_json_at_all)
        raise AssertionError("expected OutputParserException, got no error")
    except OutputParserException as e:
        malformed_result = f"OutputParserException (malformed text): {type(e).__name__}"

    invalid_schema_json = """
    {
        "title": "Some Movie",
        "rating": 9,
        "sentiment": "lukewarm",
        "one_line_summary": "It was fine.",
        "recommended": true
    }
    """
    try:
        parser.parse(invalid_schema_json)
        raise AssertionError("expected a validation failure, got no error")
    except (OutputParserException, ValidationError) as e:
        invalid_result = f"{type(e).__name__} (schema violation: rating=9, sentiment='lukewarm')"

    return malformed_result, invalid_result


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def main():
    using_real_llm = bool(GROQ_API_KEY)
    mode = "live ChatGroq.with_structured_output()" if using_real_llm else "offline deterministic stand-in"
    print(f"=== Day 19: Structured Output (mode: {mode}) ===\n")

    print("--- Part 1: with_structured_output() across sample reviews ---")
    for i, review_text in enumerate(SAMPLE_REVIEWS, start=1):
        try:
            if using_real_llm:
                result = extract_with_structured_output(review_text)
            else:
                result = extract_offline(review_text)
        except Exception as exc:
            # Network/API errors shouldn't crash the whole demo; fall back to
            # the offline extractor so the rest of the script still runs.
            print(f"  [review {i}] live call failed ({exc!r}), falling back to offline extractor")
            result = extract_offline(review_text)

        print(f"  [review {i}] {result.model_dump()}")

    print("\n--- Part 2: PydanticOutputParser -- format instructions ---")
    prompt, parser = build_format_instructed_prompt()
    rendered = prompt.format_messages(review=SAMPLE_REVIEWS[0])
    print("  (system message format instructions, first 300 chars):")
    print("  " + rendered[0].content.replace("\n", "\n  ")[:300] + " ...")

    print("\n--- Part 3: PydanticOutputParser.parse() on well-formed text ---")
    parsed = demo_pydantic_output_parser_success()
    print(f"  parsed -> {parsed.model_dump()}")
    assert isinstance(parsed, MovieReview)
    assert parsed.rating == 5

    print("\n--- Part 4 (exercise): two distinct parser failure modes ---")
    malformed_result, invalid_result = demo_pydantic_output_parser_failure()
    print(f"  {malformed_result}")
    print(f"  {invalid_result}")

    print("\nAll assertions passed. See day19_structured_output.py for the"
          " with_structured_output() vs. PydanticOutputParser comparison.")


if __name__ == "__main__":
    main()
