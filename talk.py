"""One turn of the conversation, in fast mode: Voxtral does everything.

    recording -> what was said -> look something up? -> answer, one sentence at a time

Voxtral Mini is a small model (3B). On its own it forgets to search, searches badly and invents facts.
Most of this file works around that. Smart mode (brain.py) gives the same job to a bigger model instead.
"""
import re
import threading
import time

import brain
import web
from grounding import invented, names, numbers

LANGUAGES = {"fr": "French", "en": "English"}
MONTHS = {"fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
          "en": "January February March April May June July August September October November December".split()}
# Said word for word: left to itself, the model makes the answer up.
SERVICE_DOWN = {"fr": "Désolé, je n'arrive pas à obtenir cette information pour le moment.",
                "en": "Sorry, I can't get that information right now."}
NOT_FOUND = {"fr": "J'ai cherché, mais je n'ai pas trouvé de réponse sûre.",
             "en": "I searched, but I did not find a reliable answer."}
WHICH_CITY = {"fr": "Pour quelle ville ?", "en": "For which city?"}

# --- Prompts ---

# Every example counts: changing one word here changed the score of the tests.
ROUTER = """You route the last message of a conversation. Answer with exactly one line:
WEATHER: <city>   if it asks about the weather, temperature, rain or what to wear in a city. If no city is known: WEATHER: ?
HEADLINES   if it asks for the news in general, without a topic
SEARCH: <search words>   if it needs the internet: news on a topic, sports results, prices, opening hours, recent events, facts about living people, or the user asks to search
NONE   for greetings, statements, small talk, jokes, opinions, advice, maths and common knowledge

Examples:
User: Is it cold outside?
WEATHER: ?
User: Il va neiger à Grenoble ce week-end ?
WEATHER: Grenoble
User: How much is a Tesla Model 3?
SEARCH: Tesla Model 3 price
User: Qui a gagné le Tour de France cette année ?
SEARCH: vainqueur Tour de France {year}
User: Quel temps à Nice ?
Assistant: Il fait 15 degrés à Nice.
User: Et après-demain ?
WEATHER: Nice
User: Merci, bonne journée !
NONE
User: What's in the news?
HEADLINES
User: Donne-moi les actualités.
HEADLINES
User: Any news about Boeing?
SEARCH: Boeing news
User: Quelle chaleur, j'adore l'été !
NONE
User: What is the tallest mountain?
NONE
User: Combien font douze plus trois ?
NONE

Today is {today}. Now the conversation to route:
{conversation}

Route the last user message (WEATHER, HEADLINES, SEARCH or NONE):"""

QUERY = """You write search engine queries. Read the conversation and give the query that answers the last user message: 3 to 8 words, with the subject of the conversation in it. Add {year} if it is about what is new or current (we are in {month}). If the last message needs no search (thanks, small talk, feelings), write NONE."""
# Given as earlier turns of a chat. Written inside the prompt, a small model copies them.
QUERY_EXAMPLES = [
    ("Which phones are good at the moment?", "The Pixel 11 is a good one.", "And for old people?",
     "best phones for old people {year}"),
    ("Je cherche une voiture électrique.", "La Zoé est très appréciée.", "Non, une qui est sortie cette année.",
     "nouvelles voitures électriques {year}"),
    ("Je cherche une voiture électrique.", "La Renault 5 est très appréciée.", "Elle coûte combien ?",
     "prix Renault 5 électrique"),
    ("Which phones are good at the moment?", "The Pixel 11 is a good one.", "I already have it.",
     "best phones {year}"),
    ("Who wrote Dracula?", "Bram Stoker.", "Great, you are clever!", "NONE"),
    ("Quel vélo choisir ?", "Le modèle Elops est bien.", "J'ai mal à la tête.", "NONE")]

ANSWER = """(I said: "{heard}")
This is a spoken conversation. Today is {today}. Reply to what I said, in {language}, in one to three short sentences, warm and natural, like a friend on the phone. No lists, no formatting, no emoji, no web addresses.{context}
Reply in {language}."""

NOT_LOOKED_UP = """ You are able to look things up online, but did not for this message: if I ask for current facts, say that you have not checked, and never make them up."""

LOOKED_UP = """ What I want to know: {query}.

You have just looked this up:
<<<
{found}
>>>
The answer to what I asked is normally in there: read it carefully and answer from it, not from memory, with the concrete facts: names, numbers, times. Only give names, titles and dates that are written in there. If the answer is not in there, say that you did not find it."""

# --- Rules for what the model gets wrong too often ---

ASKS_WEATHER = re.compile(r"quel(le)?s? temps (fait|fera|va)|m[ée]t[ée]o|(va|vont).{0,6} (pleuvoir|neiger)|"
                          r"quelle temp[ée]rature|the weather|(going to|will it) (rain|snow)", re.I)
ASKS_NEWS = re.compile(rf"^\W*((donne|dis|give|tell)\b.{{0,25}}|(quelles sont|c['’]est quoi|what['’]?s|what are|any)"
                       rf".{{0,20}})({web.NEWS})(\s+(du jour|today|aujourd['’]hui))?\W*$", re.I)
ASKS_NEWS_ABOUT = re.compile(rf"({web.NEWS})\s+(sur|about|on|concernant)\s", re.I)
ASKS_TO_SEARCH = re.compile(r"(cherch|regard|v[ée]rifi).{0,30}(internet|en ligne|\bweb\b)|"
                            r"(search|look|check).{0,30}(internet|online|\bweb\b)|\blook (it|that) up", re.I)
CLOSING = re.compile(r"^\W*(non,? |ok,? |oui,? |no,? |yes,? )?(merci|thank|au revoir|bonne (soir|nuit|journ)|bye|goodbye|good night)|"
                     r"\d\s*(fois|x|plus|moins|times|minus)\s*\d", re.I)
NOW = re.compile(r"en ce moment|actuellement|cette semaine|ce (mois|week)|right now|currently|this (month|week)", re.I)
# "I don't know", "I have not checked": this is not said, a search is made instead.
UNSURE = re.compile(
    r"last update|real[- ]time|temps r[ée]el|(haven['’]t|have not|didn['’]t|did not) (check|look)|"
    r"(don['’]t|do not) (know|have (the |any |access|information|current))|(can['’]t|cannot|unable to) (access|browse|"
    r"search|look|check|provide)|not sure|n['’]ai pas (v[ée]rifi|cherch|regard|acc[èe]s|d['’]information|cette info)|"
    r"(ne |n['’])(sais|connais|suis) pas (?!d['’]accord)|(ne )?peux pas (acc[ée]der|v[ée]rifier|chercher|r[ée]pondre|"
    r"(vous |te )?donner)", re.I)
STUCK = re.compile(r"(\b\w[^\n]{2,60}?)(?:[\s,]*\1){2,}")  # the transcription repeats itself


def conversation(history, heard):
    lines = [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in history[-3:]]
    return "\n".join([*lines, f"User: {heard}"])


def past_lookups(history):
    return [x for h in history for x in h.get("lookups", [])]


def is_closing(heard):
    return len(heard) < 40 and CLOSING.search(heard)


def decide(voxtral, heard, history, language):
    """What to look up: ("WEATHER", city), ("NEWS", ""), ("SEARCH", words) or None."""
    if is_closing(heard):
        return None
    reply = voxtral.chat([{"role": "user", "content": ROUTER.format(
        year=time.strftime("%Y"), today=time.strftime("%A %d %B %Y"), conversation=conversation(history[-2:], heard))}], 30, 0)
    kind, _, detail = reply.split("\n")[0].partition(":")
    before = {x["kind"] for x in past_lookups(history[-2:])}
    retry = ASKS_TO_SEARCH.search(heard) or history and UNSURE.search(history[-1]["assistant"])
    if ASKS_NEWS.search(heard) or kind == "HEADLINES" and not ASKS_NEWS_ABOUT.search(heard):
        return "NEWS", ""
    city = detail.strip(" <>?.")
    if kind == "WEATHER" and (city or "?" in heard):  # not "It is sunny, I am happy"
        return kind, city
    if kind in ("NONE", "WEATHER") and (ASKS_WEATHER.search(heard) or "WEATHER" in before and web.DAY.search(heard) and len(heard) < 50):
        return "WEATHER", ""
    # The router misses many follow-ups ("and for children?"): after a search, they are nearly always searched too.
    if kind in ("SEARCH", "HEADLINES") or retry or "SEARCH" in before:
        words = search_words(voxtral, heard, history, language) or retry and history and history[-1]["user"]
        return ("SEARCH", words) if words else None
    return None


def search_words(voxtral, heard, history, language):
    """The words to search for, or None if there is nothing to search. They matter more than anything else:
    "films en salle décembre 2026" finds the answer, "films en France" does not."""
    year = time.strftime("%Y")
    month = f"{MONTHS[language][time.localtime().tm_mon - 1]} {year}"
    messages = []
    for user, reply, then, query in QUERY_EXAMPLES:
        messages += [{"role": "user", "content": f"User: {user}\nAssistant: {reply}\nUser: {then}"},
                     {"role": "assistant", "content": "QUERY: " + query.format(year=year)}]
    messages[0]["content"] = QUERY.format(year=year, month=time.strftime("%B %Y")) + "\n\n" + messages[0]["content"]
    messages.append({"role": "user", "content": conversation(history, heard)})
    words = re.sub(r'[*"<>]|^\W*query\W*', "", voxtral.chat(messages, 30, 0).split("\n")[0], flags=re.I).strip(" '.:")
    if not words or words.startswith("NONE"):
        return None
    # The month finds better pages than the year alone. "And for children?" is still about now.
    if NOW.search(heard) or year in words and any(NOW.search(h["user"]) for h in history[-2:]):
        if month.split()[0] not in words:
            words = " ".join(words.replace(year, "").split()) + " " + month
    return words


def sentences(pieces):
    """Groups pieces of text into sentences, so that each can be checked and spoken as soon as it is written."""
    text = ""
    for piece in pieces:
        text += piece.replace("*", "")
        while m := re.search(r"[.!?…](?=\s)|\n", text[12:]):
            yield text[:12 + m.end()]
            text = text[12 + m.end():]
    if text.strip():
        yield text


def turn(voxtral, wavs, history, language, use_web, city, smart, stop):
    """Yields {"heard"}, then {"lookup"} and {"found"} if something is looked up, then {"content"} sentences."""
    start = time.time()
    heard = " ".join(voxtral.transcribe(w, language).strip('"«» ') for w in wavs)
    heard = STUCK.sub(r"\1", heard).strip()
    yield {"heard": heard}
    if not re.search(r"\w", heard) or stop.is_set():
        return
    answer = (brain.answer(heard, history, language, use_web, city, stop) if smart else
              fast_answer(voxtral, wavs, heard, history, language, use_web, city, stop))
    first = None
    for event in answer:
        first = first or "content" in event and time.time() - start
        yield event
    print(f"{'smart' if smart else 'fast'} turn: first sentence after {first or 0:.1f} s", flush=True)


def fast_answer(voxtral, wavs, heard, history, language, use_web, city, stop):
    prompt = lambda context: ANSWER.format(heard=heard, today=time.strftime("%A %d %B %Y"), context=context,
                                           language=LANGUAGES[language])
    looked_up = decide(voxtral, heard, history, language) if use_web else None

    if not looked_up:
        # Voxtral hears the recording itself, with the conversation so far and the last pages it read.
        notes = [x["text"][:2000] for x in past_lookups(history)][-1:]
        context = "".join(f"\n\nYou read this online earlier:\n<<<\n{n}\n>>>\n" for n in notes) + NOT_LOOKED_UP
        if is_closing(heard):
            context = ""  # or "thank you" gets "sorry, I have not checked"
        messages = [m for h in history for m in ({"role": "user", "content": h["user"]},
                                                 {"role": "assistant", "content": h["assistant"]})]
        messages.append({"role": "user", "content": [*({"type": "audio", "path": w} for w in wavs),
                                                     {"type": "text", "text": prompt(context)}]})
        for i, sentence in enumerate(sentences(voxtral.stream(messages, stop))):
            if use_web and i == 0 and UNSURE.search(sentence):
                words = search_words(voxtral, heard, history, language)
                if words:
                    looked_up = "SEARCH", words
                    break
            yield {"content": sentence}
        if not looked_up:
            return

    kind, words = looked_up
    if kind == "WEATHER" and not words:
        words = next((x["query"] for x in reversed(past_lookups(history)) if x["kind"] == "WEATHER"), city)
        if not words:
            yield {"content": WHICH_CITY[language]}
            return
    yield {"lookup": {"kind": kind, "query": words}}
    found = web.lookup(kind, words, language, heard, " ".join(h["assistant"] for h in history),
                       again=sum(x["query"] == words for x in past_lookups(history)))
    if not found:
        yield {"content": SERVICE_DOWN[language]}
        return
    yield {"found": {"kind": kind, "query": words, "text": found}}

    # Only the text this time: with the recording or its earlier answers, the model repeats those instead of reading.
    context = LOOKED_UP.format(query=words or "two or three of these headlines, each in one sentence", found=found)
    sources = " ".join([found, heard, words, time.strftime("%A %d %B %Y"), *(h["user"] for h in history)])
    said = ""
    for sentence in sentences(voxtral.stream([{"role": "user", "content": prompt(context)}], stop)):
        if kind != "WEATHER" and invented(sentence, sources):
            print("not spoken, it is not in the pages:", sentence.strip(), flush=True)
            continue
        said += sentence
        yield {"content": sentence}
    if not stop.is_set() and (not said or UNSURE.search(said)) and not names(said) and not numbers(said):
        yield {"content": " " + NOT_FOUND[language]}
