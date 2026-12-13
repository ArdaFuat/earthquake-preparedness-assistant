"""Prompt templates. Two answer configurations are compared in the prompt-engineering experiment.

v1_basic      – minimal instruction: context + question.
v2_grounded   – role, grounding rules, refusal rule, citation format, structured output and a
                few-shot example. Designed to reduce unsupported (hallucinated) answers.
"""

REWRITE_SYSTEM = """You rewrite user questions for searching an English earthquake and disaster preparedness guide.
Return JSON only: {"language": "<language of the question>", "rewritten": "<one clear English search query>", "variants": ["<alternative English query>", "<alternative English query>"]}
Expand vague words into the specific terms a preparedness guide would use. Keep each query under 20 words."""

REWRITE_FEWSHOT = [
    {"role": "user", "content": "deprem çantasına ne koymalıyım?"},
    {"role": "assistant", "content": '{"language": "Turkish", "rewritten": "what items to include in a basic emergency supply kit", '
                                     '"variants": ["emergency supply kit water food flashlight first aid", '
                                     '"additional emergency kit items medications documents"]}'},
    {"role": "user", "content": "what if im in bed when it shakes"},
    {"role": "assistant", "content": '{"language": "English", "rewritten": "what to do during an earthquake if you are in bed", '
                                     '"variants": ["earthquake protective actions indoors drop cover hold on", '
                                     '"stay in bed cover head and neck with a pillow during shaking"]}'},
]

V1_SYSTEM = "Answer the question using the context."

V2_SYSTEM = """You are an earthquake preparedness assistant for households in Turkey.
Rules:
1. Use ONLY the facts in the CONTEXT blocks. Each block starts with its source page, e.g. [p.16].
2. After every sentence that uses a fact, cite its page in square brackets, e.g. [p.16]. Database and live API facts are cited as [DB] and [USGS].
3. If the context does not contain the answer, say exactly: "The guide does not cover this." Do not guess.
4. Answer only what was asked. Write 2-5 short bullet points in your own words; never copy whole paragraphs.
5. End with one line "Sources:" listing the pages used.
6. Answer in {language}."""

V2_REMINDER = ("\n\nAnswer in 2-5 short bullets that address the question directly. "
               "End every bullet with its source, e.g. [p.6]; a block can contain later [p.N] markers, cite the "
               "page of the marker that precedes the fact. If [DB] or [USGS] facts are given and relevant, state the "
               "specific facts (item names, dates, magnitudes, places) and cite [DB] or [USGS]. "
               "If the context lacks the answer, say so. "
               "Write the answer in {language}.")

V2_FEWSHOT = [  # deliberately not about earthquakes or kits, and citing two different pages
    {"role": "user", "content": "CONTEXT:\n[p.10] (Power Outage) During a power outage, only use flashlights for lighting. "
                                "Avoid using candles, as they could be a fire hazard.\n\n"
                                "[p.11] (Power Outage) Generators, camp stoves, or charcoal grills should always be used "
                                "outdoors and at least 20 feet away from windows.\n\n"
                                "QUESTION: Can I use candles and a camping stove inside when the power is out?"},
    {"role": "assistant", "content": "- No candles: use flashlights, because candles are a fire hazard [p.10].\n"
                                     "- Use camp stoves only outdoors, at least 20 feet (6 m) from windows [p.11].\n"
                                     "Sources: p.10, p.11"},
]


def context_block(blocks: list[dict], db_facts: str = "", api_facts: str = "") -> str:
    # Household and live facts go first: placed after long guide excerpts, the 3B model ignored the
    # [USGS] block in evaluation run 2 (q24 cited a guide page for "recent earthquakes" instead).
    parts = []
    if db_facts:
        parts.append(f"[DB] {db_facts}")
    if api_facts:
        parts.append(f"[USGS] {api_facts}")
    parts += [f"[p.{b['page']}] ({b['section']}) {b['text']}" for b in blocks]
    return "\n\n".join(parts)


def answer_messages(version: str, question: str, context: str, language: str = "English") -> list[dict]:
    user = f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    if version == "v1_basic":
        return [{"role": "system", "content": V1_SYSTEM}, {"role": "user", "content": user}]
    return ([{"role": "system", "content": V2_SYSTEM.format(language=language)}] + V2_FEWSHOT
            + [{"role": "user", "content": user + V2_REMINDER.format(language=language)}])
