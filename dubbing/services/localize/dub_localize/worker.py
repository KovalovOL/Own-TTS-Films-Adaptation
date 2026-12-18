"""Localize service worker. Steps: localize (analysis -> loc/uk.json), refit (tts/report.json -> shorter lines).

No torch and no GPU here: the model runs at the provider (Groq). Device checks are skipped (uses_torch = False).
"""
from __future__ import annotations

import re

from dubcore.worker import StepContext, Worker

from . import engine
from .ai import factory


def resolve_cast(speakers: dict, settings: dict, voices: dict) -> dict:
    """speaker id -> {name, gender, voice}. Job settings.cast wins; else gender from the audio and
    settings.voices[gender] (or the first registered voice of that gender)."""
    by_gender = settings.get("voices") or {}
    cast = {}
    # speakers with a known gender first, so an unknown one (pitch not measurable, e.g. quiet or whispered) can get
    # a voice that is not used yet in the scene
    for sid, sp in sorted(speakers.items(), key=lambda kv: kv[1].get("gender", "unknown") == "unknown"):
        if sp.get("gender", "unknown") == "unknown" and not (settings.get("cast") or {}).get(sid, {}).get("voice"):
            used = {c.get("voice") for c in cast.values()}
            free = [v for v in list(by_gender.values()) + list(voices) if v not in used]
            if free:
                cast[sid] = {"gender": "unknown", "name": f"{sid} (unknown)", "voice": free[0]}
                continue
        c = dict((settings.get("cast") or {}).get(sid) or {})
        c.setdefault("gender", sp.get("gender", "unknown"))
        c.setdefault("name", f"{sid} ({'woman' if c['gender'] == 'female' else 'man' if c['gender'] == 'male' else 'unknown'})")
        if not c.get("voice"):
            c["voice"] = by_gender.get(c["gender"]) or next((v for v, m in voices.items() if m.get("gender") == c["gender"]), None) \
                or next(iter(voices), None)
        if c["voice"] and c["voice"] not in voices:
            raise ValueError(f"cast {sid}: voice {c['voice']!r} is not in the model registry ({', '.join(voices) or 'empty'})")
        cast[sid] = c
    return cast


def make_scene(ctx: StepContext) -> tuple[engine.Scene, dict]:
    analysis = ctx.load_json("analysis/lines.json")
    voices = ctx.models.voices()
    cast = resolve_cast(analysis["speakers"], ctx.settings, voices)
    used = {c["voice"] for c in cast.values() if c.get("voice")}
    emotions = sorted({e for v in used for e in voices[v].get("emotions", {})}) or engine.DEFAULT_EMOTIONS
    scene = engine.Scene(lines=analysis["lines"], cast=cast, note=ctx.settings.get("scene_note", ""),
                         glossary=ctx.settings.get("glossary") or {}, emotions=emotions,
                         syl_per_s=float(ctx.settings.get("syl_per_s", 4.5)))
    return scene, voices


def localizer(ctx: StepContext) -> engine.Localizer:
    return engine.Localizer(factory.chain(ctx.settings.get("loc_profile")))


def step_localize(ctx: StepContext) -> str:
    scene, _ = make_scene(ctx)
    loc = localizer(ctx)
    ctx.progress(0.05, f"model chain: {' → '.join(l.name for l in loc.llms)}")
    rows = loc.localize_scene(scene, progress=ctx.progress)
    doc = {"cast": scene.cast, "emotions": scene.emotions, "lines": rows}
    ctx.save_json("loc/uk.json", doc)
    ctx.save_json("loc/uk.v1.json", doc)
    bad = sum(r["status"] == "needs_review" for r in rows)
    ctx.save_json("loc/report.json", {"calls": loc.calls, "needs_review": bad})
    return f"{len(rows)} lines, {bad} need review, {len(loc.calls)} model calls" + _cost(loc)


def rewrite_selected(ctx: StepContext, req: dict) -> str:
    """Lines the user picked on the web page: rewrite them with the whole dialogue as context, each told whether its
    voicing was sped up (shorten) or slowed down (lengthen). Only the picked lines change."""
    from .validate import syllables
    doc = ctx.load_json("loc/uk.json")
    report = {r["id"]: r for r in ctx.load_json("tts/report.json")}
    by_id = {l["id"]: l for l in doc["lines"]}
    ids = [i for i in req["ids"] if i in by_id]
    note = (req.get("note") or "").strip()
    plan = {i: engine.rewrite_plan(by_id[i], report.get(i), note) for i in ids}
    scene, _ = make_scene(ctx)
    loc = localizer(ctx)
    for llm in loc.llms:
        llm.notify = lambda msg: ctx.progress(None, msg)
    current = {l["id"]: {"uk": l["uk"], "emotion": l["emotion"]} for l in doc["lines"]}
    ctx.progress(0.2, f"rewriting {len(ids)} picked lines with {loc.llms[0].name}: " +
                 ", ".join(f"{i} {p['direction']} (tempo {p['tempo']:.2f}x, {syllables(by_id[i]['uk'])} -> "
                           f"{p['target_syllables']} syllables)" for i, p in plan.items()))
    slots = {sl["id"]: sl for sl in scene.slots()}
    for i in ids:  # the validator uses the limit measured from the voicing (see engine.rewrite_plan)
        slots[i] = dict(slots[i], max_syllables=plan[i]["max_syllables"])
    changed, kept = [], []
    todo, rejected = list(ids), {i: [] for i in ids}
    for rnd in range(2):  # a second round lists the rejected variants and why
        picks = {i: {**plan[i], **({"rejected": rejected[i]} if rejected[i] else {})} for i in todo}
        variants = loc.rewrite(scene, current, picks)
        retry = []
        for i in todo:
            good, bad = [], []
            for v in variants.get(i, []):
                reason, uk = judge(scene, slots[i], by_id[i], v, plan[i]["direction"])
                (bad if reason else good).append((reason, v))
            if good:  # the variant closest to the syllable target
                v = min(good, key=lambda g: abs(syllables(g[1]["uk"]) - plan[i]["target_syllables"]))[1]
                accept(scene, slots[i], by_id[i], v, current)
                changed.append(i)
                ctx.progress(None, f"{i}: «{v['uk']}» ({syllables(v['uk'])} syllables, target {plan[i]['target_syllables']})")
                continue
            rejected[i] += [f"«{v.get('uk', '')}»: {r}" for r, v in bad] or ["(no answer)"]
            if rnd == 0:
                retry.append(i)
            else:
                last = bad[0][1].get("uk", "") if bad else ""
                kept.append({"id": i, "proposed": last, "reason": bad[0][0] if bad else "no answer"})
                ctx.progress(None, f"{i}: kept the old line; rejected: " + "; ".join(rejected[i]))
        if not retry:
            break
        ctx.progress(0.6, f"asking again for {', '.join(retry)}")
        todo = retry
    ctx.save_json("loc/uk.json", doc)
    ctx.save_json("loc/refit.json", {"changed": changed, "picked": ids, "kept": kept, "calls": loc.calls})
    ctx.save_json("loc/rewrite_request.json", {"ids": [], "done": ids, "note": note})  # consumed
    return f"rewrote {len(changed)} of {len(ids)} picked lines" + \
        (f"; kept {', '.join(k['id'] for k in kept)} (no valid rewrite)" if kept else "") + _cost(loc)


def _cost(loc) -> str:
    c = loc.cost()
    return f" · {loc.llms[0].name} ≈ ${c:.4f}" if c else ""


def judge(scene, slot: dict, l: dict, n: dict, way: str) -> tuple[str, str]:
    """Why a rewrite of a picked line cannot be taken ("" = take it), and the proposed text."""
    from .validate import syllables
    uk = (n.get("uk") or "").strip()
    if not uk:
        return "no answer", uk
    norm = lambda t: re.sub(r"[^\w']+", " ", t.lower()).strip()
    if norm(uk) == norm(l["uk"]):
        return "the words did not change", uk
    old_w, new_w = set(norm(l["uk"]).split()), set(norm(uk).split())
    if len(new_w ^ old_w) < 2:
        return "almost the same words: a real rewrite was needed", uk
    ch = scene.check(slot, uk, n.get("emotion"))
    if not ch.ok:
        return "; ".join(ch.hard), uk
    a, b = syllables(l["uk"]), syllables(uk)
    if way == "shorter" and b >= a:
        return f"not shorter ({a} -> {b} syllables), it had to get shorter", uk
    if way == "longer" and b <= a:
        return f"not longer ({a} -> {b} syllables), it had to get longer", uk
    return "", uk


def accept(scene, slot: dict, l: dict, n: dict, current: dict) -> None:
    from .validate import syllables, uk_words
    uk = n["uk"].strip()
    ch = scene.check(slot, uk, n.get("emotion"))
    l.update(uk_before_refit=l["uk"], uk=uk, syllables=syllables(uk), words=uk_words(uk), issues=ch.all(),
             status="ok" if not ch.all() else "warn", rewritten=True,
             emotion=n.get("emotion") if n.get("emotion") in scene.emotions else l["emotion"])
    current[l["id"]] = {"uk": uk, "emotion": l["emotion"]}


def step_refit(ctx: StepContext) -> str:
    if ctx.exists("loc/rewrite_request.json"):
        req = ctx.load_json("loc/rewrite_request.json")
        if req.get("ids"):
            return rewrite_selected(ctx, req)
    doc = ctx.load_json("loc/uk.json")
    report = ctx.load_json("tts/report.json")
    max_speed = float(ctx.settings.get("refit_max_speed", 1.3))
    targets = engine.refit_targets(doc["lines"], report, max_speed)
    if not targets:
        ctx.save_json("loc/refit.json", {"changed": [], "asked": {}})
        return "all lines fit, nothing to rewrite"
    scene, _ = make_scene(ctx)
    loc = localizer(ctx)
    current = {l["id"]: {"uk": l["uk"], "emotion": l["emotion"]} for l in doc["lines"]}
    for llm in loc.llms:
        llm.notify = lambda msg: ctx.progress(None, msg)
    ctx.progress(0.2, f"whole dialogue back to the model; shorten: {', '.join(targets)}")
    new = loc.revise(scene, current, {i: [p] for i, (_, p) in targets.items()}, {i: t for i, (t, _) in targets.items()})
    slots = {sl["id"]: sl for sl in scene.slots()}
    changed = []
    from .validate import syllables, uk_words
    for l in doc["lines"]:
        n = new.get(l["id"])
        if not n or not n.get("uk") or n["uk"] == l["uk"]:
            continue
        ch = scene.check(slots[l["id"]], n["uk"], n.get("emotion"))
        if not ch.ok:
            continue
        # a line to shorten must get shorter; a neighbour the model reworded for the flow must still be valid
        if l["id"] in targets and syllables(n["uk"]) >= l["syllables"]:
            continue
        l.update(uk_before_refit=l["uk"], uk=n["uk"], syllables=syllables(n["uk"]), words=uk_words(n["uk"]),
                 issues=ch.all(), status="ok" if not ch.all() else "warn", emotion=n.get("emotion") if n.get("emotion") in scene.emotions else l["emotion"])
        changed.append(l["id"])
    ctx.save_json("loc/uk.json", doc)
    ctx.save_json("loc/refit.json", {"changed": changed, "asked": {i: t for i, (t, _) in targets.items()}, "calls": loc.calls})
    return f"{len(targets)} lines too long; rewrote {len(changed)} lines ({len(set(changed) & set(targets))} of them)" + _cost(loc)


class LocalizeWorker(Worker):
    service = "localize"
    steps = {"localize": step_localize, "refit": step_refit}

    heavy = False  # no ML here: does not take the machine's heavy-step slot

    def uses_torch(self) -> bool:
        return False

    def capabilities(self) -> dict:
        cfg = factory.load_config()
        ps = factory.profiles()
        names = [cfg["chain"]["main"], *cfg["chain"].get("fallbacks", [])]
        return {"loc_profiles": [{"name": n, "model": ps[n].model} for n in names if n in ps], "loc_default": names[0]}

    def expected_kinds(self):
        return ("cpu",)


def main() -> None:
    LocalizeWorker().run()
