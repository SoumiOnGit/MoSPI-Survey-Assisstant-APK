# MoSPI Survey Assistant — Flutter client (M6)

Android client for the MoSPI Survey Assistant. The app is a thin UI over the
local Python backend: it holds no manual content, no index and no model, and it
never talks to the internet.

| | |
|---|---|
| Package / app id | `field_assistant` / `in.gov.mospi.field_assistant` |
| Flutter | 3.47.x (Dart 3.13) |
| Android | minSdk from the Flutter template, target/compile SDK 36 |
| Backend | `http://<laptop-ip>:8000` — the API base is a build-time define |

## Interface

The screen follows the UI redesign PRD (header, welcome state, conversation,
structured answer, expandable sources, persistent input):

- **Header** — product name, the `MoSPI` label, the product tagline, the survey
  picker, the selected manual's real title/version (from the backend), the
  answer-language menu (`Auto` / `English` / `हिंदी`) and the connection state.
  Changing the survey clears the thread so answers and citations from the
  previous manual cannot be mistaken for the new one.
- **Welcome state** — a survey-neutral heading, one line of explanation, a card
  naming the selected survey and its manual(s), and curated suggested questions
  for that survey (in Hindi when हिंदी is selected). A survey without curated
  questions shows none rather than another survey's questions.
- **Conversation** — the question as a right-aligned bubble, the answer as a
  full-width card.
- **Structured answer** — the answer comes first, in this order: *Answer* (the
  direct reply), *Explanation* (plain language, captioned as the assistant's
  reading rather than the manual's wording), *Manual instruction* (the manual's
  own rule, shown only when the quotation is verified against the retrieved
  passage), *Limitation* (only when it says something), and *Sources & Manual
  References*.
- **Sources** — one collapsed card per citation, opening to the document, its
  chapter/section, the page and the retrieved passage. The inline `[n]` markers
  in the answer open the matching card.
- **Input** — a rounded field with Enter to send, Shift+Enter for a new line, a
  validation message for an empty question, and a disabled send button while a
  request is in flight.

### Hindi

`Auto` follows the script of the question (Devanagari or romanised Hindi gets a
Hindi answer); `हिंदी` answers in Hindi even for an English question; `English`
forces English. When the backend answers in Hindi:

- the section labels switch to Hindi (*उत्तर*, *मैनुअल निर्देश*, *संदर्भ*,
  *सीमा*, *स्रोत और मैनुअल संदर्भ*);
- the manual's own sentence is still shown **in English**, with the labelled
  Hindi rendering (`हिंदी अनुवाद · मशीनी अनुवाद`) in a separate block below it —
  the app never presents a machine translation as the manual's wording;
- the source passages stay in English, with a line saying so.

Hindi answers are slower: the translation model (~2.4 GB) loads on the first
Hindi question (~25 s) and adds ~10–20 s per answer. See
[../docs/hindi.md](../docs/hindi.md).

Empty values (`NONE`, `null`, blank) are never shown. The design tokens live in
`lib/theme.dart`; the mapping from a backend response to view data lives in
`lib/presentation.dart` and never changes the response itself.

## Build

```powershell
flutter pub get
flutter build apk --release --dart-define=API_BASE=http://192.168.1.22:8000 --dart-define=API_TIMEOUT_S=320
adb install -r build\app\outputs\flutter-apk\app-release.apk
```

| Build define | Default | Meaning |
|---|---|---|
| `API_BASE` | `http://10.0.2.2:8000` | Backend root URL (emulator loopback by default) |
| `API_TIMEOUT_S` | `130` | Client timeout; the backend's own LLM deadline is 120 s. The shipped demo APK uses 320 s, because CPU generation can exceed two minutes. |

The laptop's IP is baked into the binary — rebuild when it changes. Requirements
and the demo network setup are in [../docs/setup.md](../docs/setup.md) §6.3.

## Browser build (convenience, same code)

```powershell
flutter build web --release --pwa-strategy=none --dart-define=API_BASE=http://127.0.0.1:8000
python mobile\serve_web.py 8080        # http://127.0.0.1:8080
```

`serve_web.py` serves `build/web` with caching disabled: the demo is a local
build that changes whenever the Dart code changes, and a cached `main.dart.js`
would show the previous version of the app. `--pwa-strategy=none` keeps the
service worker from caching the bundle as well. The backend allows CORS from
loopback origins only, so the browser build can reach a backend running on the
same machine. This is a demonstration convenience, not the delivered target.

## Tests

```powershell
flutter test        # widget tests with a mocked backend - no device needed
flutter analyze
```

`test/app_test.dart` covers the client contract from [../docs/api.md](../docs/api.md)
and the redesign: the survey picker is populated from `GET /api/v1/surveys`, the
header names the product and the manual, the welcome state submits a suggested
question through the ordinary path, an answer renders as labelled sections with
its citations, a source card is collapsed by default and opens to the retrieved
passage, empty values are never shown, a refusal names the manual that defines
the term, a failed request keeps the question and offers a retry, and an empty
question is reported rather than sent. The Hindi tests check that the chosen
language is sent with the question (`language: "hi"`), that the welcome state
switches to Hindi suggestions, and that a Hindi answer renders Hindi section
labels while keeping the manual's English quotation above the labelled Hindi
rendering.

## What the client does

- Loads the survey list from the backend, so the picker always matches the corpus
  that was actually indexed (FR-10).
- Posts the question and the selected survey to `POST /api/v1/ask` and renders the
  structured answer, the citation list (document, section, printed page, retrieved
  snippet) and any warnings.
- Makes every source actionable: the inline `[n]` markers in the answer text are
  links, and the **Sources** entries open a details sheet with the document, its
  version, the section, the printed page and the full retrieved passage. What the
  sheet shows is the passage that was retrieved, not a summary written by the model
  (FR-07).
- Shows the connection state, refuses to fake a result when the backend is
  unreachable, and shows a "consulting the manual" state while the CPU-only model
  generates (1–2 minutes per answer on the reference laptop).
