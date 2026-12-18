"""Try localization without the queue or storage.

  python -m dub_localize.cli analysis_lines.json --cast S1=Barbara:female --cast S2=Ben:male --note "..." [--profile NAME]

Accepts the analysis format ({"lines": [...], "speakers": {...}}) or the old tools/film_analyze.py list.
"""
from __future__ import annotations

import argparse
import json
import sys

from dubcore.config import load_dotenv

from . import engine
from .ai import factory


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("lines")
    ap.add_argument("--cast", action="append", default=[], help="SPEAKER=Name:gender")
    ap.add_argument("--note", default="")
    ap.add_argument("--profile")
    ap.add_argument("--out")
    a = ap.parse_args()
    data = json.load(open(a.lines))
    lines = data["lines"] if isinstance(data, dict) else data
    cast = {}
    for c in a.cast:
        sid, rest = c.split("=", 1)
        name, gender = rest.split(":")
        cast[sid] = {"name": name, "gender": gender}
    scene = engine.Scene(lines=lines, cast=cast, note=a.note)
    loc = engine.Localizer(factory.chain(a.profile))
    rows = loc.localize_scene(scene, progress=lambda f, m: print(f"[{f:.0%}] {m}", file=sys.stderr))
    for r in rows:
        print(f"{r['id']} {r['dur']:4.1f}s w{r['words']}/{r['en_words']} {r['syllables']:2d}/{r['max_syllables']:2d} {r['status']:12} [{r['emotion']:9}] "
              f"{r['en']!r} -> {r['uk']!r} {'; '.join(r['issues'])}")
    print(json.dumps(loc.calls, ensure_ascii=False), file=sys.stderr)
    if a.out:
        json.dump({"cast": cast, "lines": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
