# Prompts

Edit these files freely: the service reads them on every request (no rebuild needed when the folder is mounted,
see docker-compose.yml). `{{name}}` is replaced with a value; everything else is sent as written.

| File | Used by | Placeholders |
|---|---|---|
| `localize.system.md` | step `localize`: the whole scene in one request | `{{emotions}}`, `{{syllables_per_second}}` |
| `localize.user.md` | same | `{{scene_note}}`, `{{glossary}}`, `{{characters}}`, `{{script}}`, `{{lines_json}}` |
| `revise.system.md` | fixes after the validator (step `localize`) and after voicing (step `refit`) | `{{emotions}}` |
| `revise.user.md` | same | `{{scene_note}}`, `{{glossary}}`, `{{characters}}`, `{{script}}`, `{{lines_json}}` |
| `rewrite.system.md` | lines the reviewer picked on the web page (step `refit`): adapt to the slot's length | `{{emotions}}` |
| `rewrite.user.md` | same | `{{scene_note}}`, `{{glossary}}`, `{{characters}}`, `{{script}}`, `{{picked_json}}` |

The answer format (JSON keys `lines`, `id`, `uk`, `emotion`; for rewrite `lines`, `id`, `variants`) is read by code:
keep it when editing. Picked lines in `{{picked_json}}` carry `id, speaker, gender, dur, en, current_uk,
current_syllables, tempo` (e.g. "0.66x"), `direction` (shorter | longer | reword), `target_syllables, max_syllables`,
and optionally `request` and `rejected`.
Every request carries the whole dialogue: `{{script}}` is a readable screenplay (slot id, time, length, speaker,
English; in revise also the current Ukrainian), `{{lines_json}}` the slots with
`id, speaker, gender, start, end, dur, pause_before, continues_previous, en, en_words, target_words, max_syllables,
detected_emotion` (revise adds `current_uk, current_words, current_syllables, status, problem, target_syllables`).
