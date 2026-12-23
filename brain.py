"""Smart mode: Gemma 4 26B decides what to look up and writes the answer. Voxtral still listens and speaks.

It runs in its own program (llama.cpp), started by voxtral.sh. The model stays in RAM and writes on the CPU;
the GPU only helps it read long texts. Being bigger, it needs far fewer rules than Voxtral (see talk.py).
"""
import contextlib
import itertools
import json
import re
import threading
import time

import requests

import talk
import web

URL = "http://127.0.0.1:8093/v1/chat/completions"
SYSTEM = """You are a voice assistant in a spoken conversation. What you write is read aloud. Today is {today}.
Answer in {language}, in one to three short sentences, warm and natural, like a friend on the phone. Make the first sentence very short, with the answer in it. No lists, no formatting, no emoji, no web addresses. The user's words come from speech recognition and may contain small mistakes: understand what was meant."""
ONLINE = """

You can look things up. To do so, answer with exactly one of these lines and nothing else:
WEATHER: <city>
NEWS
SEARCH: <precise search words, in the language of the user, with the month or year if it is about something current>
Look up everything that may have changed since your training or that you are not sure of: weather, news, prices, films and shows, sports, opening hours, products, people in office, facts about living people. Also when the user says that you are wrong or asks you to check: then use different search words. Search again when what you already read does not contain the answer. Do not look up small talk, maths or common knowledge.
{city} What you find is given to you between <<< and >>>. Then answer with the facts written there, never with invented ones. If the answer is not in there, search once more with other words, or say that you did not find it."""
REMINDER = """

(If this needs something current or uncertain, write only the WEATHER, NEWS or SEARCH line now. Never say that you will look, never offer to look and never ask what kind: just write the line.)"""
COMMAND = re.compile(r"^\W*(WEATHER|NEWS|SEARCH)\b\W*([^\n]*)")
# "Let me check", "je vais regarder": the lookup is then made, instead of only being announced.
PROMISE = re.compile(r"\bje (vais |peux )?(te |vous |y )?(regarde|cherche|v[ée]rifie)|que je (te |vous )?(regarde|cherche|"
                     r"v[ée]rifie)|(i['’]ll|i will|let me|i can|want me to) (just )?(look|check|search|find)", re.I)


def hang_up(response, stop):
    stop.wait()  # also set at the end of every turn, see server.py
    with contextlib.suppress(Exception):  # already finished
        response.raw.shutdown()


def stream(messages, stop):
    with requests.post(URL, stream=True, timeout=120, json={
            "messages": messages, "stream": True, "max_tokens": 250, "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False}}) as r:
        r.raise_for_status()
        # When the user interrupts, hang up at once, even while Gemma is still reading: it then stops working.
        threading.Thread(target=hang_up, args=(r, stop), daemon=True).start()
        for line in r.iter_lines():
            if stop.is_set():
                return  # closes the connection, which stops the generation
            if line.startswith(b"data: {"):
                for choice in json.loads(line[6:])["choices"]:
                    yield choice["delta"].get("content") or ""


def as_messages(lookup, question):
    """A lookup, as Gemma saw it: its command, then what was found."""
    return [{"role": "assistant", "content": f"{lookup['kind']}: {lookup['query']}"},
            {"role": "user", "content": f"<<<\n{lookup['text']}\n>>>\nNow answer what I said: {question}"}]


def answer(heard, history, language, use_web, city, stop):
    """Yields the same events as talk.turn."""
    system = SYSTEM.format(today=time.strftime("%A %d %B %Y"), language=talk.LANGUAGES[language])
    if use_web:
        system += ONLINE.format(city=f"If no city is said, the user is in {city}." if city else
                                "For the weather only, ask for the city if you do not know it. For everything else, "
                                "search at once for the whole country instead of asking.")
    messages = [{"role": "system", "content": system}]
    for i, h in enumerate(history):
        messages.append({"role": "user", "content": h["user"]})
        if i >= len(history) - 3:  # the pages read for the last 3 answers stay in the conversation
            messages += [m for x in h.get("lookups", []) for m in as_messages(x, h["user"])]
        messages.append({"role": "assistant", "content": h["assistant"]})
    messages.append({"role": "user", "content": heard + (REMINDER if use_web else "")})

    for lookups in range(3):  # at most two lookups, then the answer
        text = talk.sentences(stream(messages, stop))
        start, command = "", None
        if use_web:  # the beginning is read before it is spoken: it may be a command, or only a promise
            start = "".join(itertools.islice(text, 1 if lookups else 2))
            command = COMMAND.match(start)
            if not command and not lookups and PROMISE.search(start):
                command = COMMAND.match("".join(stream(messages + [
                    {"role": "assistant", "content": start},
                    {"role": "user", "content": "Do it now: write only the WEATHER, NEWS or SEARCH line."}], stop)))
        if stop.is_set():
            return
        if not command:
            if start:
                yield {"content": start}
            yield from ({"content": sentence} for sentence in text)
            return
        if lookups == 2:
            break
        kind, words = command[1], "" if command[1] == "NEWS" else command[2].strip(" <>\"'.*")
        yield {"lookup": {"kind": kind, "query": words}}
        # It gets the whole week of weather: unlike Voxtral, it finds the right day.
        text = web.lookup(kind, words, language, "this week" if kind == "WEATHER" else heard,
                          " ".join(h["assistant"] for h in history)) or "The service is not answering."
        found = {"kind": kind, "query": words, "text": text}
        yield {"found": found}
        messages += as_messages(found, heard)
    yield {"content": talk.NOT_FOUND[language]}
