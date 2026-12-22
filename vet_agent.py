"""VirtualVet: answers a farmer's question about a pig, optionally with photos,
using only the manuals in the knowledge base and citing them.

Run:
    python vet_agent.py                                   chat in the terminal
    python vet_agent.py "my sow has not eaten for 2 days"  one question
    python vet_agent.py --photo pig.jpg "what is this on the skin?"

In the chat, attach a photo by starting the line with  photo: /path/to/pig.jpg
and putting the question after a | :   photo: pig.jpg | why are the ears purple?
Type  new  to start a new case,  quit  (or an empty line) to stop.

What happens for each question:
  1. Photos are looked at by a vision model, which lists only what it can see
     (signs, body parts, image quality) and suggests what to search for.
  2. The knowledge base is searched with the question and those signs, and
     photos are matched against the pictures in the manuals.
  3. The answer model writes triage, likely causes, what to do now and when to
     call a vet, citing the numbered sources it was given. Nothing else.
  4. Reportable diseases and emergency signs are checked by fixed rules too,
     so a warning cannot be left out by the model.

Requires: Ollama running (text embeddings), WEAVIATE_URL / WEAVIATE_API_KEY and
LLM_API_KEY in .env, and the index built by build_index.py.
"""

import argparse
import base64
import json
import os
import re
import sys
import textwrap
import threading
from dataclasses import dataclass, field
from pathlib import Path

import kb

# =============================================================================
# Settings
# =============================================================================
GATEWAY_URL = "https://ai-gateway.andrew.cmu.edu"
KEY_ENV = "LLM_API_KEY"
ANSWER_MODEL = "us.anthropic.claude-sonnet-5"    # writes the answer (and looks at photos)
FALLBACK_MODEL = "gemini/gemini-2.5-flash"       # used if ANSWER_MODEL fails ("" = none)
ANSWER_MAX_TOKENS = 4000

TEXT_RESULTS_PER_QUERY = 6       # knowledge-base hits per search query
MAX_SEARCH_QUERIES = 4           # the question + up to 3 queries from the photo / conversation
MAX_SOURCES = 14                 # sources given to the answer model
PHOTO_MATCHES = 4                # similar pictures from the manuals shown for each photo
PHOTO_MATCH_MIN_SCORE = 0.0      # drop picture matches below this similarity (SigLIP cosine)
HISTORY_TURNS = 4                # earlier question/answer pairs remembered in a case
MAX_PHOTO_SIDE = 1568            # photos are shrunk to this many pixels before sending

# Documents that need a warning when used (matched against the source file name).
SOURCE_NOTES = {
    "FAO-Meat-inspection": "slaughterhouse meat-inspection manual: use it to recognise signs and lesions, "
                           "never as treatment advice (its 'judgement' is about condemning carcasses)",
    "Growel": "written by a feed/medicine company: ignore brand or product recommendations",
    "preview": "only a preview of the book: it may stop mid-topic",
}

# Diseases that must be reported to the veterinary authorities in most countries (WOAH-listed for pigs).
REPORTABLE = {
    "African swine fever": r"african swine fever|\bASF\b|muryamo",
    "Classical swine fever (hog cholera)": r"classical swine fever|hog cholera|\bCSF\b",
    "Foot-and-mouth disease": r"foot[- ]and[- ]mouth|\bFMD\b|uburenge",
    "Swine vesicular disease": r"swine vesicular disease|\bSVD\b",
    "Vesicular stomatitis": r"vesicular stomatitis",
    "Aujeszky's disease (pseudorabies)": r"aujeszky|pseudorabies",
    "Porcine reproductive and respiratory syndrome": r"\bPRRS\b|porcine reproductive and respiratory",
    "Nipah virus": r"nipah",
    "Anthrax": r"anthrax",
    "Teschovirus encephalomyelitis": r"teschen|teschovirus",
    "Transmissible gastroenteritis": r"transmissible gastroenteritis|\bTGE\b",
}
REPORT_NOTICE = ("Possible reportable disease ({names}). If this is suspected, keep all pigs on the farm, "
                 "do not sell, move or slaughter any, keep visitors out, and tell your veterinarian or the "
                 "local veterinary officer today. Reporting is required by law in most countries.")

# Signs that mean the farmer should get help now, whatever the cause.
EMERGENCY_SIGNS = {
    "pigs dying": r"\b(died|dead|dying|death|deaths)\b",
    "difficulty breathing": r"(can'?t|cannot|struggl\w+ to|difficult(y)?|labou?red|gasping|open[- ]mouth) ?breath",
    "heavy bleeding": r"(heavy|severe|won'?t stop|not stopping) bleed|bleeding (heavily|a lot)",
    "prolapse": r"prolaps",
    "difficult farrowing": r"(stuck|difficult|prolonged) (farrowing|birth)|dystocia|straining for (hours|a long)",
    "cannot stand or convulsing": r"(can'?t|cannot|unable to|won'?t) (stand|get up|walk)|convuls|seizure|fitting|paddling",
    "heat stroke": r"heat ?stroke|heat stress|overheat",
    "poisoning": r"poison|toxic|ate (rat bait|chemicals|pesticide)",
}

EMERGENCY_NOTICE = ("Emergency signs mentioned ({names}): get a veterinarian or animal-health worker now if you "
                    "possibly can, and follow the first-aid steps while you wait.")

# =============================================================================
# Languages. The manuals are in English, so other languages are translated to English for the search.
# The Kinyarwanda texts below were written for VirtualVet: have a native speaker check them.
# =============================================================================
LANGUAGES = {"en": "English", "rw": "Kinyarwanda"}
ENGLISH_WORDS = set("""the a an and or but is are was were be been my our your his her their it its this that these
those what which who how why when where do does did have has had not no with without of to in on at for from
pig pigs sow sows piglet piglets boar boars she he they them i we you should can could will would some any very
eat eating eats ate sick ill dead died""".split())

RW_REPORT_NOTICE = ("Hashobora kuba ari indwara igomba kumenyeshwa inzego z'ubuvuzi bw'amatungo ({names}). "
                    "Niba ubikeka: ntugire ingurube n'imwe ukura mu rugo, ntugurishe, ntubage, kandi ntukemere "
                    "abantu baza kureba ingurube. Menyesha veterineri w'umurenge cyangwa umuganga w'amatungo "
                    "uyu munsi. Kubimenyesha ni itegeko.")
RW_EMERGENCY_NOTICE = ("Wavuze ibimenyetso byihutirwa ({names}): shaka umuganga w'amatungo cyangwa veterineri "
                       "w'umurenge vuba bishoboka, kandi ukore ubutabazi bw'ibanze mu gihe ubategereje.")
RW_NAMES = {   # names used inside the Kinyarwanda warnings; others stay in English
    "African swine fever": "Muryamo w'ingurube (African swine fever)",
    "Foot-and-mouth disease": "Uburenge (foot-and-mouth disease)",
    "pigs dying": "ingurube zipfa",
    "difficulty breathing": "guhumeka bigoranye",
    "heavy bleeding": "kuva amaraso menshi",
    "prolapse": "gusohoka k'urura cyangwa nyababyeyi (prolapse)",
    "difficult farrowing": "kubyara bigoranye",
    "cannot stand or convulsing": "kudashobora guhaguruka cyangwa kugagara",
    "heat stroke": "ubushyuhe bukabije",
    "poisoning": "uburozi",
}

TRANSLATE_PROMPT = """A pig farmer wrote this message to a pig-health assistant whose manuals are in English:

"{text}"

Return only this JSON object:
{{"language": "the language the message is written in, in English (for example Kinyarwanda, English, French)",
  "english": "a faithful English translation, keeping every sign, number, age, duration and medicine name"}}"""

RW_ANSWER_RULES = """

LANGUAGE: Write the whole answer in Kinyarwanda, the way Rwandan farmers speak: simple, clear sentences.
- Start with exactly one of these urgency lines, then one sentence why:
  "Urwego rw'ihutirwa: BYIHUTIRWA CYANE" (emergency), "Urwego rw'ihutirwa: BYIHUTIRWA (uyu munsi)" \
(urgent, same day), "Urwego rw'ihutirwa: BISHOBORA GUTEGEREZA (kurikirana)" (can wait).
- Use these "## " headings instead of the English ones, in this order, leaving out any that do not apply:
  ## Ibyo mbona ku ifoto / ## Impamvu zishoboka / ## Icyo wakora ubu / ## Ibyo utagomba gukora / \
## Hamagara umuganga w'amatungo cyangwa veterineri w'umurenge niba / ## Uko wabyirinda ubutaha
- Name each disease in Kinyarwanda if farmers know a Kinyarwanda name (for example Muryamo w'ingurube for African \
swine fever, Uburenge for foot-and-mouth disease) and always add the English name in brackets once, so a vet can \
recognise it. Keep medicine names, numbers and units as they are. Keep the citations like [3].
- If a technical idea has no common Kinyarwanda word, explain it in simple words instead of inventing a term.
- Do not mix in French or English words, except a disease or medicine name in brackets. Do not say what a \
disease is called in Kinyarwanda unless it is in the list below.
- Use these words: veterinarian = umuganga w'amatungo; sector veterinarian = veterineri w'umurenge; \
isolate = gushyira mu kato; fever = umuriro; diarrhoea = impiswi; antibiotics = antibiyotike; \
vaccine = urukingo; dry (bedding, pen) = humutse (never "hatose", which means wet); warm = hashyushye; \
sudden = gitunguranye; dehydration = kubura amazi mu mubiri; vomiting = kuruka; sow = inyagazi; piglets = ibyana by'ingurube; meat withdrawal period = igihe cyo \
gutegereza nyuma yo kuvura mbere yo kubaga ingurube cyangwa kugurisha inyama zayo; African swine fever = \
Muryamo w'ingurube; foot-and-mouth disease = Uburenge."""

ANSWER_SYSTEM = """You are VirtualVet, a pig-health assistant for farmers, often in places where no veterinarian \
can come quickly. You help them understand what may be wrong, keep the pig and the herd safe, and decide how \
urgently they need professional help.

Rules:
1. Facts come only from the numbered SOURCES in the message. Cite them like [3] after each claim; brackets \
hold only source numbers. Common-sense care that no source states (shade, water, clean bedding) may be given \
without a citation. If the sources do not cover something, say so plainly instead of filling the gap from \
memory. Never invent a source, a page or a dose.
2. You cannot diagnose from a description or a photo. Give the likely causes as possibilities, ranked, with \
the signs that support or argue against each one, and say what would tell them apart.
3. Triage first. Start with one line: "Urgency: EMERGENCY", "Urgency: URGENT (same day)", or "Urgency: CAN WAIT \
(watch and manage)", and one sentence why.
4. Medicines: mention a drug or dose only if a source gives it, cite it, and say that prescription medicines \
need a vet's advice, that the label dose and the meat withdrawal period must be followed, and that antibiotics \
do not work on viruses. Prefer first aid and supportive care the farmer can safely do now (isolate the pig, \
water, shade or warmth, soft bedding, clean wounds, separate feed, and so on).
5. If a reportable disease (such as African swine fever, classical swine fever or foot-and-mouth disease) is \
among the possibilities, say clearly that pigs must not be moved, sold or slaughtered and that the veterinary \
authorities must be told.
6. Respect each source's note in the SOURCES list (for example, meat-inspection manuals are not treatment \
guides; ignore product advertising).
7. Write for a farmer: short sentences, plain words, explain any technical term once. Write in the language \
named under LANGUAGE at the end of these instructions. Keep the whole answer under about 450 words: at most 4 likely causes, the most important \
actions first. In a follow-up, connect the new information with everything earlier in the case.
8. If a photo is not of a pig, or is too unclear to judge, say so and ask for a better photo (close, in \
daylight, showing the affected part and the whole pig).
9. End by asking for the one or two facts that would most change the advice (for example age, number of pigs \
affected, temperature, how long, eating or drinking), unless the case is already clear.

Format in Markdown. Put the urgency line first as plain text, then use these as "## " headings, leaving out \
any that do not apply (no photo heading when no photo was sent):
Urgency / What I see in the photo / Most likely causes / What to do now / Do not / Call a vet or the \
veterinary office if / Preventing it next time"""

PHOTO_PROMPT = """You are helping a pig-health assistant. Look at the photo(s) a farmer sent with this message:

"{question}"

Describe only what is visible. Do not diagnose. Return only this JSON object:
{{
  "is_pig": true or false,
  "image_quality": "good" | "usable" | "poor",
  "quality_problems": "what makes it hard to judge, or empty",
  "pigs_visible": "how many, approximate age/size (piglet, weaner, grower, sow, boar)",
  "body_parts": ["body parts shown"],
  "visible_signs": ["each abnormal sign: what, where on the body, colour, size, shape, how many pigs"],
  "environment": "housing, bedding, other pigs, anything relevant, or empty",
  "search_queries": ["2 or 3 short searches for a pig-disease manual that would find conditions with these signs"]
}}"""


# =============================================================================
# Model access
# =============================================================================
class LLM:
    """Messages API through the CMU gateway, with a fallback model."""

    def __init__(self):
        import anthropic

        key = os.environ.get(KEY_ENV)
        if not key:
            sys.exit(f"Put {KEY_ENV}=... in .env first.")
        self.client = anthropic.Anthropic(api_key=key, base_url=GATEWAY_URL, max_retries=3, timeout=180)
        self.models = [m for m in (ANSWER_MODEL, FALLBACK_MODEL) if m]

    def ask(self, content: list | str, system: str = "", history: list | None = None,
            max_tokens: int = ANSWER_MAX_TOKENS) -> tuple[str, str]:
        """Return (text, model used). Raises the last error if every model fails."""
        messages = (history or []) + [{"role": "user", "content": content}]
        error = None
        for model in self.models:
            try:
                kwargs = {"model": model, "max_tokens": max_tokens, "messages": messages}
                if system:
                    kwargs["system"] = system
                reply = self.client.messages.create(**kwargs)
                text = "".join(getattr(b, "text", "") or "" for b in reply.content).strip()
                if text and getattr(reply, "stop_reason", "") == "max_tokens":
                    text += "\n\n[Answer cut short. Ask me to continue.]"
                if text:
                    return text, model
                error = RuntimeError(f"{model} returned an empty answer")
            except Exception as e:  # try the fallback model
                error = e
        raise error


def image_block(path: Path) -> dict:
    """Read a photo, shrink it if large, and wrap it for the Messages API."""
    from io import BytesIO

    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf.getvalue()).decode()}}


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


# =============================================================================
# The agent
# =============================================================================
@dataclass
class Answer:
    text: str
    sources: list[dict]
    photo_notes: dict = field(default_factory=dict)
    similar_pictures: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model: str = ""
    language: str = "en"
    question_english: str = ""


@dataclass
class Case:
    """One conversation about one problem. The web app keeps one per browser."""
    history: list[dict] = field(default_factory=list)   # earlier turns, as plain text
    notes: list[str] = field(default_factory=list)      # what earlier photos showed
    language: str = ""                                   # "en", "rw" or another language's name
    first_english: str = ""                              # the first question, in English, for searching


class VetAgent:
    """Shared by all conversations: models, search index and database connection."""

    def __init__(self):
        kb.load_env()
        self.llm = LLM()
        self.embedder = kb.Embedder()
        self.image_embedder = None          # loaded the first time a photo arrives (~1.5 GB model)
        self.client = kb.connect()
        if not self.client.collections.exists(kb.COLLECTION):
            sys.exit(f"Collection {kb.COLLECTION} not found. Run python build_index.py first.")
        self.case = Case()                  # the terminal chat's case
        self._search_lock = threading.Lock()  # the embedding models are not thread-safe

    def close(self):
        self.client.close()

    def new_case(self):
        self.case = Case()

    # ---- step 0: language ----------------------------------------------------------
    @staticmethod
    def looks_english(text: str) -> bool:
        words = re.findall(r"[a-z']+", text.lower())
        hits = sum(w in ENGLISH_WORDS for w in words)
        return bool(words) and (hits >= 3 or hits / len(words) >= 0.3)

    def understand(self, question: str, language: str, case: Case) -> tuple[str, str]:
        """Return (the question in English, the language to answer in).
        language: "en", "rw", or "auto" (answer in the language the farmer wrote in)."""
        wanted = language if language in LANGUAGES else ""
        if not question:
            return "", wanted or case.language or "en"
        if wanted == "en" or (not wanted and self.looks_english(question)):
            return question, wanted or "en"
        try:
            text, _ = self.llm.ask(TRANSLATE_PROMPT.format(text=question), max_tokens=800)
            found = parse_json(text)
        except Exception:
            found = {}
        english = (found.get("english") or "").strip() or question
        detected = (found.get("language") or "").strip()
        code = {"kinyarwanda": "rw", "english": "en"}.get(detected.lower(), detected)
        return english, wanted or code or case.language or "en"

    # ---- step 1: look at photos ------------------------------------------------
    def look(self, question: str, photos: list[Path]) -> dict:
        content = [image_block(p) for p in photos]
        content.append({"type": "text", "text": PHOTO_PROMPT.format(question=question or "(no message)")})
        try:
            text, _ = self.llm.ask(content, max_tokens=1200)
        except Exception as e:
            return {"error": str(e)}
        return parse_json(text)

    # ---- step 2: search the manuals --------------------------------------------
    def retrieve(self, question: str, notes: dict, photos: list[Path], case: Case) -> tuple[list[dict], list[dict]]:
        with self._search_lock:
            return self._retrieve(question, notes, photos, case)

    def _retrieve(self, question: str, notes: dict, photos: list[Path], case: Case) -> tuple[list[dict], list[dict]]:
        queries = [question] if question else []
        if case.history:                                     # follow-up: search the whole case too
            first = case.first_english
            seen_before = " ".join(case.notes)[:300]
            queries.append(f"pig {first[:300]} {seen_before} {question}")
        signs = notes.get("visible_signs") or []
        if signs:
            queries.append("pig " + "; ".join(signs)[:400])
        queries += notes.get("search_queries") or []
        queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))[:MAX_SEARCH_QUERIES]

        ranked = [kb.search(self.client, self.embedder, q, k=TEXT_RESULTS_PER_QUERY) for q in queries]
        similar = []
        if photos:
            if self.image_embedder is None:
                self.image_embedder = kb.ImageEmbedder()
            for p in photos:
                similar += [r for r in kb.search_by_photo(self.client, self.image_embedder, p, k=PHOTO_MATCHES)
                            if r["score"] >= PHOTO_MATCH_MIN_SCORE and r.get("chunk_type") == "figure"]
        # Interleave the result lists so every query contributes, then de-duplicate.
        seen, sources = set(), []
        for rank in range(max((len(r) for r in ranked), default=0)):
            for results in ranked:
                if rank < len(results) and results[rank]["chunk_id"] not in seen:
                    seen.add(results[rank]["chunk_id"])
                    sources.append(results[rank])
        for r in similar:                                    # look-alike pictures go in as sources too
            if r["chunk_id"] not in seen and len(sources) < MAX_SOURCES + 2:
                seen.add(r["chunk_id"])
                sources.append({**r, "photo_match": True})
        return sources[:MAX_SOURCES + 2], similar

    # ---- step 3: answer ----------------------------------------------------------
    @staticmethod
    def source_block(sources: list[dict]) -> str:
        parts = []
        for n, s in enumerate(sources, 1):
            name = s.get("source") or ""
            notes = [note for key, note in SOURCE_NOTES.items() if key.lower() in name.lower()]
            if s.get("photo_match"):
                notes.append("found because its picture looks similar to the farmer's photo; "
                             "similar-looking is not proof of the same disease")
            head = f"[{n}] {s.get('title') or name}, page {s.get('page')}"
            if s.get("section"):
                head += f", section: {s['section']}"
            if s.get("chunk_type") in ("figure", "table"):
                head += f" ({s['chunk_type']}{': ' + s['caption'] if s.get('caption') else ''})"
            if notes:
                head += "\nNote: " + "; ".join(notes)
            parts.append(head + "\n" + " ".join((s.get("text") or "").split()))
        return "\n\n".join(parts)

    def ask(self, question: str, photos: list[Path] | None = None, case: Case | None = None,
            language: str = "auto") -> Answer:
        """language: "en", "rw", or "auto" (answer in the language the farmer wrote in)."""
        case = case or self.case
        photos = [Path(p).expanduser() for p in (photos or [])]
        for p in photos:
            if not p.is_file():
                raise FileNotFoundError(p)
        english, lang = self.understand(question, language, case)
        case.language = lang
        if english and not case.first_english:
            case.first_english = english
        notes = self.look(english, photos) if photos else {}
        sources, similar = self.retrieve(english, notes, photos, case)

        content = [image_block(p) for p in photos]
        message = f"FARMER'S MESSAGE:\n{question or '(only a photo, no text)'}\n"
        if english and english != question:
            message += f"(English translation, for reference: {english})\n"
        if notes and not notes.get("error"):
            message += f"\nWHAT A FIRST LOOK AT THE PHOTO FOUND (check it against the photo yourself):\n" \
                       f"{json.dumps(notes, ensure_ascii=False, indent=1)}\n"
        if case.notes:
            message += "\nEARLIER PHOTOS IN THIS CASE SHOWED:\n" + "\n".join(case.notes) + "\n"
        message += "\nSOURCES:\n" + (self.source_block(sources) if sources else "(nothing relevant found)")
        content.append({"type": "text", "text": message})

        system = ANSWER_SYSTEM
        if lang == "rw":
            system += RW_ANSWER_RULES
        elif lang != "en":
            system += f"\n\nLANGUAGE: Write the whole answer in {lang}. Keep the citations like [3]."
        else:
            system += "\n\nLANGUAGE: Write the answer in English."
        text, model = self.llm.ask(content, system=system, history=case.history[-2 * HISTORY_TURNS:])
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(sources)})
        warnings = self.safety_checks(english, notes, text, lang)

        case.history += [{"role": "user", "content": (f"[sent {len(photos)} photo(s)] " if photos else "")
                          + (question or "")},
                         {"role": "assistant", "content": text}]
        if notes.get("visible_signs"):
            case.notes.append("; ".join(notes["visible_signs"]))
        return Answer(text=text, sources=[{**sources[n - 1], "n": n} for n in used], photo_notes=notes,
                      similar_pictures=similar, warnings=warnings, model=model, language=lang,
                      question_english=english)

    # ---- step 4: fixed safety rules ---------------------------------------------
    @staticmethod
    def safety_checks(question_english: str, notes: dict, answer: str, lang: str = "en") -> list[str]:
        """question_english: the farmer's message in English (the sign patterns are English)."""
        rw = lang == "rw"
        names = (lambda found: ", ".join(RW_NAMES.get(n, n) for n in found)) if rw else ", ".join
        seen_text = " ".join([question_english, json.dumps(notes, ensure_ascii=False), answer])
        warnings = []
        reportable = [name for name, pattern in REPORTABLE.items() if re.search(pattern, seen_text, re.I)]
        if reportable:
            warnings.append((RW_REPORT_NOTICE if rw else REPORT_NOTICE).format(names=names(reportable)))
        farmer_text = " ".join([question_english, " ".join(notes.get("visible_signs") or [])])
        emergencies = [name for name, pattern in EMERGENCY_SIGNS.items() if re.search(pattern, farmer_text, re.I)]
        if emergencies:
            warnings.append((RW_EMERGENCY_NOTICE if rw else EMERGENCY_NOTICE).format(names=names(emergencies)))
        return warnings


# =============================================================================
# Terminal
# =============================================================================
def show(answer: Answer) -> None:
    width = 100
    print()
    for w in answer.warnings:
        print(textwrap.fill("!! " + w, width, subsequent_indent="   "))
    if answer.warnings:
        print()
    print(answer.text)
    if answer.sources:
        print("\nReferences:")
        for s in answer.sources:
            kind = f" ({s['chunk_type']})" if s.get("chunk_type") in ("figure", "table") else ""
            line = f"  [{s['n']}] {s.get('title') or s.get('source')}, p. {s.get('page')}{kind}  - {s.get('source')}"
            print(line)
    if answer.similar_pictures:
        print("\nPictures in the manuals that look like your photo (compare them yourself):")
        for r in answer.similar_pictures:
            caption = (r.get("caption") or " ".join((r.get("text") or "").split())[:90])
            path = kb.output_dir() / r["image_path"] if r.get("image_path") else ""
            print(f"  - {r.get('title') or r.get('source')}, p. {r.get('page')}: {caption}")
            if path:
                print(f"    {path}")
    print(f"\n(answered by {answer.model}. VirtualVet is not a substitute for a veterinarian.)\n")


def split_photo_line(line: str) -> tuple[str, list[Path]]:
    """'photo: a.jpg, b.jpg | question'  ->  ('question', [a.jpg, b.jpg])"""
    if not line.lower().startswith("photo:"):
        return line, []
    rest = line[6:]
    paths, _, question = rest.partition("|")
    return question.strip(), [Path(p.strip().strip("'\"")) for p in paths.split(",") if p.strip()]


def main():
    parser = argparse.ArgumentParser(description="Ask VirtualVet about a pig.")
    parser.add_argument("question", nargs="*", help="ask one question and exit")
    parser.add_argument("--photo", action="append", default=[], help="photo of the pig (can repeat)")
    parser.add_argument("--lang", default="auto", choices=["auto", *LANGUAGES],
                        help="answer language: auto (same as the question), en or rw (Kinyarwanda)")
    args = parser.parse_args()

    agent = VetAgent()
    try:
        if args.question or args.photo:
            show(agent.ask(" ".join(args.question), args.photo, language=args.lang))
            return
        print("VirtualVet. Describe the problem. Attach photos with:  photo: /path/pig.jpg | your question")
        print("Type 'new' for a new case, or an empty line to quit.")
        while True:
            try:
                line = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("quit", "exit"):
                break
            if line.lower() == "new":
                agent.new_case()
                print("New case started.")
                continue
            question, photos = split_photo_line(line)
            try:
                show(agent.ask(question, photos, language=args.lang))
            except FileNotFoundError as e:
                print(f"Photo not found: {e}")
            except Exception as e:
                print(f"Sorry, that failed: {e}")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
