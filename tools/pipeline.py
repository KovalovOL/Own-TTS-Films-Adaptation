"""own-tts pipelines. Run with any Python 3.10+ (it only calls the tools in their own envs):

  python3 tools/pipeline.py dataset <name> --url URL [--url URL ...] [--speakers 2] [--library]
  python3 tools/pipeline.py dub <name> --source URL|FILE [--start 00:28:50 --dur 68] [--enhancer sidon|resemble|none]

dataset: actor recordings -> labeled phrase dataset in data/<name>/
  download  original Ukrainian audio track (never YouTube's AI dub) + uk subtitles -> youtube/<id>.wav, sources.json
  vocals    Demucs htdemucs (MPS) -> vocals/<id>.wav
  build     build_dataset.py: VAD phrases, speaker split (--speakers N; put the actor's voice in data/<name>/target.wav
            to choose the cluster), Whisper-uk text, speaker similarity, duplicates, emotion labels -> metadata.jsonl
  library   (--library) emotion_library_test.py: one Holos reference per emotion -> voices/<name>/, registered in
            voices.json

dub: English film clip -> Ukrainian dub, in data/film/<name>/
  cut       clip.mp4 + clip.wav (YouTube URL, direct media URL or local file; --start/--dur)
  demucs    sep/htdemucs/clip/{vocals,no_vocals}.wav (timing and loudness reference)
  bandit    sep/bandit/{speech,music,sfx,background}.wav (Bandit v2, film-trained)
  analyze   film_analyze.py -> lines.json: exact phrases, English words, emotion/arousal
  template  dub-uk.template.json: one entry per phrase with the English text, length and syllable budget.
            Translate it into dub-uk.json (fill "uk", map speakers to voices.json names, set "directed" emotions).
            The pipeline stops here until dub-uk.json exists.
  tts       film_dub.py -> dub/dialogue-<mode>.wav, report-<mode>.json (warn = line needs rewriting)
  enhance   Sidon (default; preferred by ear over Resemble Enhance), Resemble Enhance, or none
  bed       split_room_tone.py: Bandit background + room-tone fill under leaky phrases -> sep/room/background.wav
  mix       film_mix.py -> dub/dubbed-<mode>.mp4

Every step is skipped when its output exists; --redo STEP[,STEP] reruns steps (and everything after them).
Heavy steps run through tools/heavy.sh (low priority, TTS_THREADS threads).
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]
ENV = {k: P / f".runtime/{k}/bin/python" for k in ("holos", "label", "enhance")}
FF, YTDLP = P / ".venv/bin/ffmpeg", P / ".venv/bin/yt-dlp"
UK_AUDIO = "ba[language^=uk][format_note*=original]/ba[language^=uk]/ba"


def run(*cmd, heavy=False):
    cmd = [str(c) for c in cmd]
    if heavy:
        cmd = [str(P / "tools/heavy.sh")] + cmd
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=P)


def steps(order, todo, redo):
    """Yield the steps to run: those whose output is missing, and everything after a --redo step."""
    forced = False
    for name in order:
        forced = forced or name in redo
        if forced or not todo[name]():
            yield name
        else:
            print(f"[{name}] done, skipping", flush=True)


# ---------------------------------------------------------------- dataset
def dataset(a):
    D = P / "data" / a.name
    yt, voc = D / "youtube", D / "vocals"
    ids = [u for u in a.url]

    def download():
        yt.mkdir(parents=True, exist_ok=True)
        src_file = yt / "sources.json"
        sources = json.loads(src_file.read_text()) if src_file.exists() else []
        for url in ids:
            run(YTDLP, "--js-runtimes", "node", "-f", UK_AUDIO, "-x", "--audio-format", "wav",
                "--ffmpeg-location", FF.parent, "--write-auto-subs", "--write-subs", "--sub-langs", "uk",
                "--sub-format", "vtt", "--write-info-json", "--download-archive", yt / "downloaded.txt", "-o", yt / "%(id)s.%(ext)s", url)
        for info in yt.glob("*.info.json"):
            j = json.loads(info.read_text())
            if j["id"] not in {s["id"] for s in sources}:
                sources.append(dict(id=j["id"], title=j.get("title"), channel=j.get("channel"),
                                    duration_s=j.get("duration"), url=j.get("webpage_url")))
            info.unlink()
        src_file.write_text(json.dumps(sources, ensure_ascii=False, indent=1))

    def vocals():
        voc.mkdir(exist_ok=True); tmp = D / ".demucs"
        for wav in sorted(yt.glob("*.wav")):
            if (voc / wav.name).exists():
                continue
            run(ENV["enhance"], "-m", "demucs", "-n", "htdemucs", "-d", "mps", "--two-stems", "vocals",
                "-o", tmp, wav, heavy=True)
            shutil.move(tmp / "htdemucs" / wav.stem / "vocals.wav", voc / wav.name)
        shutil.rmtree(tmp, ignore_errors=True)

    def build():
        extra = ["--speakers", str(a.speakers)] if a.speakers else []
        run(ENV["label"], "tools/build_dataset.py", D.relative_to(P), *extra, heavy=True)

    def library():
        out = P / "voices" / a.name
        run(ENV["holos"], "-I", "tools/emotion_library_test.py", D.relative_to(P), out.relative_to(P), heavy=True)
        reg = json.loads((P / "voices.json").read_text())
        reg[a.name] = dict(references=str((out / "references").relative_to(P)), **reg.get(a.name, {}))
        (P / "voices.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1))

    have_wavs = lambda: any(yt.glob("*.wav"))
    todo = dict(download=lambda: have_wavs() and not ids,
                vocals=lambda: have_wavs() and all((voc / w.name).exists() for w in yt.glob("*.wav")),
                build=lambda: (D / "metadata.jsonl").exists(),
                library=lambda: (P / "voices" / a.name / "references").exists())
    order = ["download", "vocals", "build"] + (["library"] if a.library else [])
    fns = dict(download=download, vocals=vocals, build=build, library=library)
    for s in steps(order, todo, a.redo):
        print(f"[{s}]", flush=True); fns[s]()
    rows = [json.loads(l) for l in open(D / "metadata.jsonl")]
    ok = [r for r in rows if r["usable"]]
    print(f"dataset {D.relative_to(P)}: {len(ok)} usable phrases, {sum(r['dur'] for r in ok) / 60:.1f} min")


# ---------------------------------------------------------------- dub
def dub(a):
    D = P / "data" / "film" / a.name; D.mkdir(parents=True, exist_ok=True)
    clip, wav = D / "clip.mp4", D / "clip.wav"
    mode = "directed"

    def cut():
        span = ["-ss", a.start] if a.start else []
        dur = ["-t", str(a.dur)] if a.dur else []
        src = a.source
        if src and ("youtube.com" in src or "youtu.be" in src):
            raw = D / "source.mp4"
            sect = ["--download-sections", f"*{a.start or '0'}-inf"] if a.start else []
            run(YTDLP, "--js-runtimes", "node", "-f", "bv*[height<=720]+ba[format_note*=original]/b", *sect,
                "--merge-output-format", "mp4", "--ffmpeg-location", FF.parent, "-o", raw, src)
            src, span = str(raw), []
        run(FF, "-hide_banner", "-loglevel", "error", "-y", *span, "-i", src, *dur,
            "-c:v", "libx264", "-crf", "20", "-c:a", "aac", "-b:a", "192k", clip)
        run(FF, "-hide_banner", "-loglevel", "error", "-y", "-i", clip, "-ac", "2", "-ar", "44100", wav)
        (D / "source.mp4").unlink(missing_ok=True)

    def demucs():
        run(ENV["enhance"], "-m", "demucs", "-n", "htdemucs", "-d", "mps", "--two-stems", "vocals",
            "-o", D / "sep", wav, heavy=True)

    def bandit():
        run(ENV["label"], "-I", "tools/separate_cinematic.py", wav, D / "sep/bandit", heavy=True)

    def analyze():
        shutil.rmtree(D / "segments", ignore_errors=True)
        (D / "words.json").unlink(missing_ok=True)
        run(ENV["label"], "tools/film_analyze.py", D, heavy=True)

    def template():
        lines = json.loads((D / "lines.json").read_text())
        voices = {k: v.get("gender") for k, v in json.loads((P / "voices.json").read_text()).items() if k[0] != "_"}
        t = dict(film=a.source, voices={"female": next((k for k, g in voices.items() if g == "female"), None),
                                        "male": next((k for k, g in voices.items() if g == "male"), None)},
                 note="Fill 'uk' for every phrase (about 'syllables' syllables, Ukrainian ~4-5/s). Rename speakers to "
                      "characters if you like and map them in 'voices' to names from voices.json. 'directed' = "
                      "emotion: neutral/happy/sad/angry/fearful/disgusted. Delete entries to keep the original sound "
                      "(sobs, breaths). Save as dub-uk.json.",
                 lines=[dict(id=l["id"], start=l["start"], end=l["end"], dur=l["dur"], en=l["en"],
                             syllables=max(1, round(l["dur"] * 4.5)), speaker=l["speaker"],
                             directed=l["emotion"] if l["emotion"] in
                             ("neutral", "happy", "sad", "angry", "fearful", "disgusted") else "neutral", uk="")
                        for l in lines if not l["nonverbal"]])
        (D / "dub-uk.template.json").write_text(json.dumps(t, ensure_ascii=False, indent=1))

    def tts():
        if not (D / "dub-uk.json").exists():
            sys.exit(f"\nNext: translate {(D / 'dub-uk.template.json').relative_to(P)} into dub-uk.json, then run "
                     f"the same command again.")
        run(ENV["holos"], "-I", "tools/film_dub.py", D.relative_to(P), mode, heavy=True)

    def enhance():
        src = D / "dub" / f"dialogue-{mode}.wav"
        shutil.rmtree(D / "dub/enhanced", ignore_errors=True)
        if a.enhancer == "resemble":
            run(ENV["enhance"], "tools/enhance_batch.py", src, heavy=True)
        elif a.enhancer == "sidon":
            run(ENV["label"], "-I", "tools/restore_sidon.py", src, heavy=True)
            (D / "dub/enhanced").mkdir(exist_ok=True); shutil.move(D / "dub/sidon" / src.name, D / "dub/enhanced" / src.name)
            shutil.rmtree(D / "dub/sidon", ignore_errors=True)

    def bed():
        run(ENV["enhance"], "tools/split_room_tone.py", D, heavy=True)

    def mix():
        run(ENV["label"], "tools/film_mix.py", D.relative_to(P), heavy=True)

    todo = dict(cut=clip.exists, demucs=(D / "sep/htdemucs/clip/vocals.wav").exists,
                bandit=(D / "sep/bandit/background.wav").exists, analyze=(D / "lines.json").exists,
                template=(D / "dub-uk.template.json").exists,
                tts=lambda: (D / f"dub/dialogue-{mode}.wav").exists() and (D / "dub-uk.json").exists()
                and (D / f"dub/dialogue-{mode}.wav").stat().st_mtime > (D / "dub-uk.json").stat().st_mtime,
                enhance=lambda: a.enhancer == "none" or (D / f"dub/enhanced/dialogue-{mode}.wav").exists(),
                bed=(D / "sep/room/background.wav").exists, mix=(D / f"dub/dubbed-{mode}.mp4").exists)
    if (D / "dub-uk.json").exists() and (D / f"dub/dialogue-{mode}.wav").exists() and not todo["tts"]():
        a.redo = a.redo | {"tts"}  # translation edited since the last run: re-voice, re-enhance, re-mix
    order = ["cut", "demucs", "bandit", "analyze", "template", "tts", "enhance", "bed", "mix"]
    fns = dict(cut=cut, demucs=demucs, bandit=bandit, analyze=analyze, template=template, tts=tts,
               enhance=enhance, bed=bed, mix=mix)
    for s in steps(order, todo, a.redo):
        print(f"[{s}]", flush=True); fns[s]()
    print(f"dub: {(D / f'dub/dubbed-{mode}.mp4').relative_to(P)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset"); d.add_argument("name"); d.add_argument("--url", action="append", default=[])
    d.add_argument("--speakers", type=int, default=0); d.add_argument("--library", action="store_true")
    f = sub.add_parser("dub"); f.add_argument("name"); f.add_argument("--source")
    f.add_argument("--start"); f.add_argument("--dur", type=float)
    f.add_argument("--enhancer", choices=["sidon", "resemble", "none"], default="sidon")
    for x in (d, f):
        x.add_argument("--redo", type=lambda s: set(s.split(",")), default=set())
    args = ap.parse_args()
    (dataset if args.cmd == "dataset" else dub)(args)
