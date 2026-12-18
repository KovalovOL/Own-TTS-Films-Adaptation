"""Localization logic, independent of the queue (the CLI and the worker both call it).

localize_scene(): whole scene in one request -> validator -> revise only the failing lines (max 2 rounds).
refit(): after voicing, lines that had to be sped up too much are rewritten shorter for their measured length.
"""
from __future__ import annotations

import json
import logging
import math
import re
import os
from dataclasses import dataclass, field
from pathlib import Path

from .ai import factory
from .ai.base import LLM, LLMResponse
from .validate import check_line, syllables, uk_words

log = logging.getLogger("dub.localize")
PROMPTS = Path(os.environ.get("LOC_PROMPTS") or Path(__file__).with_name("prompts"))
DEFAULT_EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]


def render(name: str, **values) -> str:
    """Read prompts/<name>.md fresh (edits apply without a restart) and fill {{placeholders}}."""
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def en_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


@dataclass
class Scene:
    """The whole dialogue of the clip as one structure. Every request to the model carries all of it: each slot
    (phrase of the original, exact start/end) with its speaker, length, English words and budgets, plus a readable
    script, so the model translates the conversation, not isolated fragments."""
    lines: list[dict]                 # from analysis: id, start, end, dur, en, speaker, ...
    cast: dict[str, dict]             # speaker id -> {name, gender, voice}
    note: str = ""
    glossary: dict[str, str] = field(default_factory=dict)
    emotions: list[str] = field(default_factory=lambda: list(DEFAULT_EMOTIONS))
    syl_per_s: float = 4.5

    @property
    def verbal(self) -> list[dict]:
        return [l for l in self.lines if not l.get("nonverbal")]

    def budget(self, line: dict) -> int:
        return max(1, round(line["dur"] * self.syl_per_s))

    def who(self, line: dict) -> dict:
        return self.cast.get(line["speaker"], {})

    def slots(self) -> list[dict]:
        """One entry per dubbing slot, in order, with what the model needs to fit it."""
        out, prev = [], None
        for l in self.verbal:
            who = self.who(l)
            pause = round(l["start"] - prev["end"], 2) if prev else None
            cont = bool(prev and prev["speaker"] == l["speaker"] and pause is not None and pause < 0.7
                        and not re.search(r"[.!?…]\s*$", prev["en"]))
            n = en_words(l["en"])
            out.append({"id": l["id"], "speaker": who.get("name", l["speaker"]), "gender": who.get("gender", "unknown"),
                        "start": l["start"], "end": l["end"], "dur": l["dur"], "pause_before": pause,
                        "continues_previous": cont, "en": l["en"], "en_words": n, "target_words": n,
                        "max_syllables": self.budget(l),
                        "detected_emotion": l.get("emotion_auto") or l.get("emotion")})
            prev = l
        return out

    def script(self, current: dict | None = None) -> str:
        """The dialogue as a screenplay: time, length, speaker, English (and the current Ukrainian when revising)."""
        rows = []
        for sl in self.slots():
            mark = "  ↳ " if sl["continues_previous"] else ""
            row = f"[{sl['id']}] {sl['start']:6.2f}–{sl['end']:6.2f} ({sl['dur']:.1f} s) {mark}{sl['speaker']}: {sl['en']}"
            if current and sl["id"] in current:
                row += f"\n          uk: {current[sl['id']]['uk']}"
            rows.append(row)
        for l in self.lines:
            if l.get("nonverbal"):
                rows.append(f"[{l['id']}] {l['start']:6.2f}–{l['end']:6.2f} (non-verbal sound, not dubbed)")
        return "\n".join(sorted(rows, key=lambda r: float(r.split("]")[1].split("–")[0])))

    def common(self) -> dict:
        chars = "\n".join(f"- {c.get('name', sid)} ({c.get('gender', 'unknown')})" for sid, c in self.cast.items()) or "- unknown"
        gl = "\n".join(f"- {en} → {uk}" for en, uk in self.glossary.items()) or "- (none)"
        return {"scene_note": self.note or "(no description)", "characters": chars, "glossary": gl,
                "emotions": ", ".join(self.emotions), "syllables_per_second": self.syl_per_s}

    def check(self, sl: dict, uk: str, emotion: str | None):
        return check_line(uk, sl["max_syllables"], sl["gender"], sl["dur"], set(self.emotions), emotion, sl["en_words"])


class Localizer:
    def __init__(self, llms: list[LLM] | None = None, invalid_retries: int = 2):
        self.llms = llms or factory.chain()
        self.invalid_retries = invalid_retries
        self.calls: list[dict] = []   # every request, for loc/report.json

    def cost(self) -> float:
        return sum(c.get("cost_usd") or 0 for c in self.calls)

    def ask(self, system: str, user: str, want_ids: set[str], extra_ok: bool = False) -> dict[str, dict]:
        """Send to the first model that answers with valid JSON; returns id -> {uk, emotion}."""
        errors = []
        for llm in self.llms:
            for attempt in range(self.invalid_retries + 1):
                try:
                    r: LLMResponse = llm.chat(system, user)
                except Exception as e:
                    errors.append(f"{llm.name}: {e}")
                    self.calls.append({"profile": llm.profile.name, "error": str(e)})
                    break  # API error: next model
                rows = (r.data or {}).get("lines")
                got = {str(x.get("id")): x for x in rows if isinstance(x, dict)} if isinstance(rows, list) else {}
                pr = llm.profile
                cost = ((r.usage.get("prompt_tokens") or 0) * pr.price_in +
                        (r.usage.get("completion_tokens") or 0) * pr.price_out) / 1e6
                self.calls.append({"profile": r.profile, "model": r.model, "latency_s": r.latency_s, "usage": r.usage,
                                   "cost_usd": round(cost, 5),
                                   "valid_json": r.data is not None, "ids_returned": len(got),
                                   "ids_missing": sorted(want_ids - set(got))})
                if got and want_ids <= set(got):
                    return got if extra_ok else {i: got[i] for i in want_ids}
                if got and len(set(got) & want_ids) >= 0.8 * len(want_ids) and attempt == self.invalid_retries:
                    return {i: got[i] for i in want_ids if i in got}  # partial: the missing ones go to revise
                errors.append(f"{llm.name}: invalid answer (attempt {attempt + 1})")
        raise RuntimeError("no model gave a usable answer: " + "; ".join(errors))

    def localize_scene(self, scene: Scene, revise_rounds: int = 2, progress=lambda f, m: None) -> list[dict]:
        for llm in self.llms:
            llm.notify = lambda msg: progress(None, msg)
        slots = scene.slots()
        by_id = {sl["id"]: sl for sl in slots}
        c = scene.common()
        progress(0.1, f"asking {self.llms[0].name}: whole dialogue, {len(slots)} slots")
        out = self.ask(render("localize.system", **c),
                       render("localize.user", **c, script=scene.script(),
                              lines_json=json.dumps(slots, ensure_ascii=False, indent=1)),
                       set(by_id))
        result = {i: {"uk": (out.get(i) or {}).get("uk", ""), "emotion": (out.get(i) or {}).get("emotion")} for i in by_id}

        for rnd in range(revise_rounds + 1):
            checks = {i: scene.check(by_id[i], result[i]["uk"], result[i]["emotion"]) for i in by_id}
            todo = [i for i, ch in checks.items() if not ch.ok or (rnd == 0 and ch.soft)]
            if not todo or rnd == revise_rounds:
                break
            progress(0.4 + 0.25 * rnd, f"revising the dialogue (round {rnd + 1}), flagged: " + ", ".join(todo))
            new = self.revise(scene, result, {i: checks[i].all() for i in todo})
            for i, n in new.items():
                if i not in result or not n.get("uk") or n["uk"] == result[i]["uk"]:
                    continue
                nc = scene.check(by_id[i], n["uk"], n.get("emotion"))
                # a line may change if it gets no worse: fewer or equal hard problems, and soft ones too when it was ok
                if len(nc.hard) < len(checks[i].hard) or (len(nc.hard) == len(checks[i].hard) and len(nc.soft) <= len(checks[i].soft)):
                    result[i] = {"uk": n["uk"], "emotion": n.get("emotion") or result[i]["emotion"]}

        rows = []
        for l in scene.verbal:
            i = l["id"]; sl = by_id[i]; who = scene.who(l)
            ch = scene.check(sl, result[i]["uk"], result[i]["emotion"])
            emo = result[i]["emotion"] if result[i]["emotion"] in scene.emotions else "neutral"
            rows.append({"id": i, "start": l["start"], "end": l["end"], "dur": l["dur"], "en": l["en"],
                         "speaker": l["speaker"], "character": who.get("name", l["speaker"]), "gender": sl["gender"],
                         "voice": who.get("voice"), "uk": result[i]["uk"], "emotion": emo,
                         "syllables": syllables(result[i]["uk"]), "max_syllables": sl["max_syllables"],
                         "words": uk_words(result[i]["uk"]), "en_words": sl["en_words"],
                         "issues": ch.all(), "status": "ok" if not ch.all() else "warn" if ch.ok else "needs_review"})
        return rows

    def rewrite(self, scene: Scene, current: dict, picks: dict[str, dict]) -> dict[str, list[dict]]:
        """Lines the reviewer picked: an adaptation to the slot's length, several variants each.
        picks: id -> {tempo, direction, target_syllables, request?, rejected?}. Returns id -> [{uk, emotion}]."""
        c = scene.common()
        slots = {sl["id"]: sl for sl in scene.slots()}
        rows = []
        for i, p in picks.items():
            sl, cur = slots[i], current.get(i, {}).get("uk", "")
            rows.append({"id": i, "speaker": sl["speaker"], "gender": sl["gender"], "dur": sl["dur"], "en": sl["en"],
                         "current_uk": cur, "current_syllables": syllables(cur), "tempo": f"{p['tempo']:.2f}x",
                         "direction": p["direction"], "target_syllables": p["target_syllables"],
                         "max_syllables": p.get("max_syllables") or sl["max_syllables"],
                         **({"request": p["request"]} if p.get("request") else {}),
                         **({"rejected": p["rejected"]} if p.get("rejected") else {})})
        # ~250 output tokens per line (3 variants): split so one answer fits the first model's output cap
        # (Groq's free tier: 1000 tokens), otherwise the JSON is cut off and the answer is invalid
        per = max(3, self.llms[0].profile.max_tokens // 250)
        got = {}
        for k in range(0, len(rows), per):
            part = rows[k:k + per]
            got.update(self.ask(render("rewrite.system", **c),
                                render("rewrite.user", **c, script=scene.script(current),
                                       picked_json=json.dumps(part, ensure_ascii=False, indent=1)),
                                {r["id"] for r in part}))
        out = {}
        for i, x in got.items():
            vs = x.get("variants") if isinstance(x.get("variants"), list) else [x]  # tolerate a single {uk}
            out[i] = [v for v in vs if isinstance(v, dict) and v.get("uk")]
        return out

    def revise(self, scene: Scene, current: dict, problems: dict[str, list[str]],
               targets: dict[str, int] | None = None, extra: dict[str, dict] | None = None) -> dict[str, dict]:
        """Send the whole dialogue again with the current Ukrainian and the problems; get every line back."""
        c = scene.common()
        slots = []
        for sl in scene.slots():
            i = sl["id"]
            cur = current.get(i, {}).get("uk", "")
            row = dict(sl, current_uk=cur, current_words=uk_words(cur), current_syllables=syllables(cur),
                       status="fix" if i in problems else "ok")
            if i in problems:
                row["problem"] = "; ".join(problems[i])
            if targets and i in targets:
                row["target_syllables"] = targets[i]
            if extra and i in extra:  # e.g. voiced_tempo, user_request
                row.update(extra[i])
            slots.append(row)
        # input: the whole dialogue; output: the "fix" slots (+ any neighbour the model changed), to keep the
        # answer short (providers cap output tokens per minute)
        return self.ask(render("revise.system", **c),
                        render("revise.user", **c, script=scene.script(current),
                               lines_json=json.dumps(slots, ensure_ascii=False, indent=1)),
                        set(problems), extra_ok=True)


def rewrite_plan(line: dict, report: dict | None, note: str = "") -> dict:
    """A line the reviewer picked: tempo (natural length / slot length: >1 was sped up, <1 slowed down), the
    direction and the syllable target that would be voiced at ~1.0x."""
    syl = syllables(line["uk"])
    slot = line["end"] - line["start"]
    r = report or {}
    tempo = r["natural_s"] / slot if r.get("natural_s") else (r.get("speed") or 1) * (r.get("stretch") or 1)
    # the budget from the first translation (syllables per second) is an estimate; the measured tempo says what the
    # voice really fits into this slot, so a line that was slowed down may get longer than that budget
    fits = round(syl / tempo) if tempo > 0 else syl
    cap = max(line.get("max_syllables") or 1, math.ceil(fits * 1.1))
    if fits == syl:  # off by less than a syllable (tiny lines): a better wording, not a forced cut or padding
        direction, target = "reword", syl
    elif tempo > 1.08:
        direction, target = "shorter", max(1, min(syl - 1, fits))
    elif tempo < 0.92:
        direction, target = "longer", min(cap, max(syl + 2, fits))
    else:
        direction, target = "reword", syl
    return {"tempo": round(tempo, 2), "direction": direction, "target_syllables": target, "max_syllables": cap,
            **({"request": note} if note else {})}


def refit_targets(loc_lines: list[dict], tts_report: list[dict], max_speed: float = 1.3) -> dict[str, tuple[int, str]]:
    """Lines whose voicing needed more speed-up than max_speed: id -> (target syllables, problem text)."""
    by_id = {l["id"]: l for l in loc_lines}
    out = {}
    for r in tts_report:
        l = by_id.get(r["id"])
        if not l or not r.get("natural_s"):
            continue
        need = r["natural_s"] / r["slot_s"]  # speed-up needed at natural pace
        if need > max_speed:
            target = max(1, math.floor(l["syllables"] * max_speed * 0.95 / need))
            out[r["id"]] = (target, f"too long when voiced: {r['natural_s']:.1f} s at natural pace for a {r['slot_s']:.1f} s slot")
    return out
