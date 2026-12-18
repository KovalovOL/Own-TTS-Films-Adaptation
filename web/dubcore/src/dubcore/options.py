"""Per-job settings a user can change, grouped by the worker that reads them.

Only settings some worker really reads (ctx.settings.get(key)) are here. Each names the first step it affects:
changing it on a finished job re-runs from that step (and everything after it). The web page renders the form from
this list and the API validates against it. Labels and help texts are the page's (Ukrainian) UI text.
"""
from __future__ import annotations

import os

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Option:
    key: str
    label: str
    help: str
    type: str                     # number | select | bool | text | textarea | voice | glossary
    default: Any
    step: str                     # first pipeline step that reads it
    min: float | None = None
    max: float | None = None
    inc: float | None = None
    unit: str = ""
    choices: list[tuple[str, str]] = field(default_factory=list)   # (value, label)
    dynamic: str | None = None    # choices filled at runtime: "voices:female", "voices:male", "loc_profiles"
    advanced: bool = False

    def __post_init__(self):
        # a deployment can change a default without touching code: DUB_DEFAULT_BED_MODE=room, DUB_DEFAULT_ASR=groq
        env = os.environ.get(f"DUB_DEFAULT_{self.key.upper()}")
        if env is not None:
            d = self.default
            self.default = (env.lower() in ("1", "true", "yes") if isinstance(d, bool) else
                            type(d)(env) if isinstance(d, (int, float)) else env)


@dataclass
class Group:
    service: str
    title: str
    icon: str
    about: str
    options: list[Option]


GROUPS: list[Group] = [
    Group("media", "Відео", "🎬", "Вирізає фрагмент і зводить готовий дубляж.", [
        Option("start_s", "Початок фрагмента", "З якої секунди вихідного відео брати фрагмент.", "number", 0, "ingest",
               min=0, inc=0.1, unit="с"),
        Option("dur_s", "Тривалість", "Скільки секунд взяти (не більше 60 для тестів).", "number", 60, "ingest",
               min=1, max=60, inc=1, unit="с"),
        Option("dialogue_gain_db", "Гучність голосу", "Голос дубляжу відносно гучності оригінальних реплік. "
               "Плюс — голос гучніший за фон, мінус — тихіший.", "number", 0, "mix", min=-12, max=12, inc=0.5, unit="дБ"),
    ]),
    Group("separate", "Розділення звуку", "🎚️", "Відділяє голоси акторів від музики й шумів і будує фонову доріжку.", [
        Option("bed_mode", "Фонова доріжка", "Звідки брати фон під репліками. Bandit — найповільніша модель: без "
               "відеокарти ~13 хв на хвилину відео; «Demucs + кімнатний звук» обходиться без нього.", "select", "hybrid",
               "bed", choices=[
            ("hybrid", "Гібрид — найкраще під кожною реплікою"),
            ("bandit", "Лише Bandit — музика й ефекти, без кімнатного звуку"),
            ("room", "Лише Demucs + кімнатний звук")]),
    ]),
    Group("analyze", "Аналіз", "🔎", "Знаходить репліки, розпізнає текст, акторів і емоції.", [
        Option("asr", "Розпізнавання мови", "Whisper large-v3-turbo: на Mac — на відеокарті (~10 с на хвилину відео), на сервері без "
               "відеокарти — ~1 хв процесора. Groq робить те саме за секунди, але аудіо діалогу йде на його сервер.", "select", "local", "analyze",
               choices=[("local", "На цьому комп'ютері"), ("groq", "Groq (швидко, без навантаження)")]),
        Option("num_speakers", "Кількість акторів", "0 — визначити автоматично. Вкажіть число, якщо автоматика "
               "помилилась (злила двох акторів в одного чи навпаки).", "number", 0, "analyze", min=0, max=8, inc=1),
        Option("merge_lines", "Об'єднувати фрази", "Сусідні фрази одного актора з тією самою емоцією стають однією "
               "реплікою — переклад виходить цілісним.", "bool", True, "analyze"),
        Option("merge_max_gap_s", "Пауза для об'єднання", "Фрази з довшою паузою між ними лишаються окремими.",
               "number", 1.2, "analyze", min=0.2, max=3, inc=0.1, unit="с", advanced=True),
    ]),
    Group("localize", "Переклад", "🌐", "Перекладає весь діалог з урахуванням часу кожної репліки.", [
        Option("scene_note", "Опис сцени", "Хто є хто, стосунки, тон, епоха — модель враховує це в перекладі.",
               "textarea", "", "localize"),
        Option("glossary", "Глосарій", "Як перекладати імена й терміни, по одному в рядку: Johnny = Джонні.",
               "glossary", {}, "localize"),
        Option("loc_profile", "Модель", "Мовна модель для перекладу.", "select", "", "localize", dynamic="loc_profiles"),
        Option("syl_per_s", "Щільність тексту", "Скільки складів на секунду дозволено в репліці. Менше — коротші, "
               "спокійніші репліки; більше — повніший переклад, але швидша озвучка.", "number", 4.5, "localize",
               min=3.5, max=6, inc=0.1, unit="скл/с", advanced=True),
        Option("refit_max_speed", "Переписувати, якщо прискорення більше", "Репліки, які довелося прискорити сильніше, "
               "модель скорочує й озвучує ще раз.", "number", 1.3, "refit", min=1.05, max=1.6, inc=0.05, unit="×",
               advanced=True),
    ]),
    Group("tts", "Озвучка", "🎙️", "Озвучує репліки голосами з бібліотеки й підганяє їх під час оригіналу.", [
        Option("voice_female", "Жіночий голос", "Для акторів, яких визначено як жінок.", "voice", "", "localize",
               dynamic="voices:female"),
        Option("voice_male", "Чоловічий голос", "Для акторів, яких визначено як чоловіків.", "voice", "", "localize",
               dynamic="voices:male"),
    ]),
    Group("enhance", "Покращення голосу", "✨", "Відновлює якість синтезованого голосу.", [
        Option("enhancer", "Покращення", "Sidon робить голос чистішим і «студійнішим».", "select", "sidon", "enhance",
               choices=[("sidon", "Sidon"), ("none", "Вимкнено")]),
    ]),
]

BY_KEY = {o.key: o for g in GROUPS for o in g.options}


def schema() -> list[dict]:
    return [{**asdict(g), "options": [asdict(o) for o in g.options]} for g in GROUPS]


def current(settings: dict) -> dict:
    """The form values of a job: stored settings, with voices from settings.voices, defaults for the rest."""
    out = {}
    for k, o in BY_KEY.items():
        if k.startswith("voice_"):
            out[k] = (settings.get("voices") or {}).get(k.split("_", 1)[1], "")
        else:
            v = settings.get(k)
            out[k] = o.default if v is None else v
    return out


def coerce(key: str, value):
    o = BY_KEY.get(key)
    if not o:
        raise ValueError(f"unknown setting {key!r}")
    if o.type == "number":
        v = float(value)
        if o.min is not None and v < o.min or o.max is not None and v > o.max:
            raise ValueError(f"{o.label}: {v} поза межами {o.min}–{o.max}")
        return int(v) if (o.inc or 0) >= 1 and v == int(v) else v
    if o.type == "bool":
        return bool(value)
    if o.type == "select" and o.choices and value not in [c[0] for c in o.choices]:
        raise ValueError(f"{o.label}: невідоме значення {value!r}")
    if o.type == "glossary":
        if isinstance(value, str):
            pairs = [l.split("=", 1) for l in value.splitlines() if "=" in l]
            return {a.strip(): b.strip() for a, b in pairs if a.strip() and b.strip()}
        return dict(value or {})
    return "" if value is None else str(value)


def apply(settings: dict, changes: dict) -> tuple[dict, list[str]]:
    """New settings and the steps the changes affect."""
    s = dict(settings)
    steps = []
    for k, v in changes.items():
        v = coerce(k, v)
        if k.startswith("voice_"):
            voices = dict(s.get("voices") or {})
            g = k.split("_", 1)[1]
            if v:
                voices[g] = v
            else:
                voices.pop(g, None)
            s["voices"] = voices
        elif k == "loc_profile":
            s[k] = v or None
        else:
            s[k] = v
        steps.append(BY_KEY[k].step)
    return s, steps
