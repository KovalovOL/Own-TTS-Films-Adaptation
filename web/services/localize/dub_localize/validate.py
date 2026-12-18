"""Checks the LLM cannot be trusted with: they are done in code on every answer.

Each check returns problems as short English sentences; they are shown on the monitor and sent back to the model
in the revise request. `hard` problems must be fixed; `soft` ones are asked once and then accepted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

VOWELS = "аеєиіїоуюяАЕЄИІЇОУЮЯ"
_WORD = re.compile(r"[А-Яа-яЄєІіЇїҐґЁёЫыЭэЪъ'’ʼ-]+")

# common Russian words that are not Ukrainian (lower case); seen in LLM output or typical of surzhyk
RUSSISMS = {
    "спокойно", "конечно", "сейчас", "щас", "тоже", "ничего", "хорошо", "что", "это", "когда", "только", "пожалуйста",
    "здесь", "почему", "где", "кто", "нет", "очень", "вообще", "всё", "ещё", "мне", "его", "её", "она", "он", "они",
    "сразу", "ладно", "сказал", "был", "была", "было", "быстро", "тебя", "меня", "себя", "который",
    "которая", "надо", "нужно", "иди", "смотри", "слушай", "привет", "спасибо",
}
# past-tense first person: a woman must not say "я ...в", a man must not say "я ...ла"
_MASC_PAST = re.compile(r"^\w{2,}(ав|яв|ив|ів|ув|ов|їв)(ся)?$")
_FEM_PAST = re.compile(r"^\w{2,}(ала|яла|ила|іла|ула|ола|їла|ла)(ся)?$")
_NOT_VERBS = {"нав", "свій", "лев", "острів", "злива", "плала", "сила", "мала", "ціла", "біла", "гола", "мила",
              "вила", "весла", "тепла", "зла", "скла", "села", "кола", "дала"}  # nouns/adjectives that look like verbs
_PARTICLES = {"ж", "же", "б", "би", "не", "вже", "ще", "теж", "й", "і", "так", "тоді", "просто", "аж", "навіть", "одразу"}


def syllables(text: str) -> int:
    return sum(ch in VOWELS for ch in text)


def uk_words(text: str) -> int:
    return len(_WORD.findall(text or ""))


@dataclass
class Check:
    hard: list[str] = field(default_factory=list)
    soft: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.hard

    def all(self) -> list[str]:
        return self.hard + self.soft


def check_line(uk: str, max_syllables: int, gender: str | None, slot_s: float, emotions: set[str], emotion: str | None,
               en_words: int | None = None) -> Check:
    c = Check()
    uk = (uk or "").strip()
    if not uk:
        c.hard.append("empty line")
        return c
    n = syllables(uk)
    if n > max_syllables:
        c.hard.append(f"too long: {n} syllables, at most {max_syllables}")
    elif slot_s >= 1.2 and n < 0.5 * max_syllables:
        c.soft.append(f"too short: {n} syllables for a {slot_s:.1f} s slot (aim for {round(0.8 * max_syllables)}-{max_syllables})")
    if en_words:
        w = uk_words(uk)
        tol = max(1, round(0.3 * en_words))  # Ukrainian is often a word or two shorter: allow ~30%
        if abs(w - en_words) > tol:
            c.soft.append(f"{w} words, the original has {en_words} (aim for {max(1, en_words - tol)}-{en_words + tol})")
    if re.search(r"[ЁёЫыЭэЪъ]", uk):
        c.hard.append("Russian letters (ы э ъ ё)")
    words = [w.lower().strip("'’ʼ-") for w in _WORD.findall(uk)]
    rus = sorted({w for w in words if w in RUSSISMS})
    if rus:
        c.hard.append("Russian words: " + ", ".join(rus))
    if re.search(r"\d", uk):
        c.hard.append("digits: write numbers as words")
    if re.search(r"[A-Za-z]", uk):
        c.soft.append("Latin letters: write names and words in Ukrainian letters")
    if gender in ("female", "male"):
        for i, w in enumerate(words):
            if w != "я":
                continue
            # the first word after "я" that is not a particle is where a past-tense verb would be
            nxt = next((x for x in words[i + 1:i + 4] if x not in _PARTICLES), "")
            if nxt in _NOT_VERBS:
                continue
            if gender == "female" and _MASC_PAST.match(nxt):
                c.hard.append(f"«я {nxt}»: masculine verb, the speaker is a woman")
            if gender == "male" and _FEM_PAST.match(nxt):
                c.hard.append(f"«я {nxt}»: feminine verb, the speaker is a man")
    if emotion is not None and emotions and emotion not in emotions:
        c.soft.append(f"emotion {emotion!r} is not one of {sorted(emotions)}")
    return c
