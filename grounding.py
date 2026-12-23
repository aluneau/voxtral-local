"""Finds what a small model invented: names and numbers of an answer that are in none of the pages it read."""
import difflib
import re
import unicodedata

# Capitalized, but not names to look for in the pages.
COMMON = set("""monday tuesday wednesday thursday friday saturday sunday january february march april june july august
september october november december france french english celsius internet google europe christmas noel""".split())


def plain(text):
    text = unicodedata.normalize("NFD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


def numbers(text):
    """Numbers of three digits or more, written one way: "1 299,50" and "1,299.50" are the same."""
    found = re.findall(r"\d+(?:[  \u202f.,]\d{3})*(?:[.,]\d{1,2})?(?!\d)", text)
    return {d for n in found if len(d := re.sub(r"\D", "", re.sub(r"[.,]00?$", "", n))) >= 3}


def names(text):
    """Words of quoted titles, and capitalized words that do not start a sentence."""
    text = text.strip().strip('"«»“” ')  # a whole sentence in quotes is not a title
    quoted = re.findall(r'["«“]([^"»”]{2,80})["»”]', text)
    inside = re.findall(r"(?<![.!?:…\n\-*])(?<!^)[ '’(\"«“]+([A-ZÀ-Ý][\w\-]{3,})", text)
    return set(re.findall(r"[a-z]{4,}", plain(" ".join(quoted + inside)))) - COMMON


def invented(sentence, sources):
    words = set(re.findall(r"[a-z]{3,}", plain(sources)))
    known = numbers(sources) | set(re.findall(r"\d{3,}", sources))
    return ([w for w in names(sentence) - words if not difflib.get_close_matches(w, words, 1, 0.8)]
            + list(numbers(sentence) - known))
