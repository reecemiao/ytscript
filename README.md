# ytscript

Check a YouTube channel for its newest video and turn it into a plain-text script.

The channels this is built for publish **no captions at all** — not even auto-generated
ones — so ytscript downloads the audio track and runs speech-to-text over it. The first
run transcribes the latest 30 videos; every run after that only looks at the newest few
and picks up whatever it has not seen before.

## Install

ytscript is not published to PyPI, so it installs from this repository. It needs [uv],
which pins the whole dependency graph through `uv.lock` — same versions here as in CI.
From a checkout, which is what the rest of this README assumes:

```bash
git clone https://github.com/reecemiao/ytscript
cd ytscript
uv sync --extra local              # local transcription with faster-whisper
uv sync --extra openai             # hosted transcription instead
uv sync --extra local --extra drive   # ... plus uploads to Google Drive
```

Commands then run as `uv run ytscript …`, or through `.venv/bin/ytscript` directly. To
put `ytscript` on `PATH` without a checkout, install it from git as a uv tool:

```bash
uv tool install "ytscript[local] @ git+https://github.com/reecemiao/ytscript"
```

The `local` extra pulls in [faster-whisper]; the model itself (about 3 GB for the
default `large-v3`) downloads on first use and is cached afterwards. Nothing leaves the
machine. The `openai` extra needs `OPENAI_API_KEY` in the environment and charges per
minute of audio, but needs no local model. They are declared as conflicting extras — two
transcription stacks, nothing needs both — so sync one at a time. The `drive` extra
is independent of both and adds the Google client libraries for [saving the scripts to
Google Drive](#google-drive), as is the `zh` extra, which adds [OpenCC] for rewriting
traditional characters as simplified.

**On an NVIDIA GPU, install the CUDA libraries too.** faster-whisper runs on
[CTranslate2], which needs cuBLAS and cuDNN 9 and does not bundle them. In a checkout:

```bash
uv add nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"
```

That writes them into `pyproject.toml` and `uv.lock`, which is what you want for a
machine that always runs on the GPU — leave those edits uncommitted in a contributor
checkout. For a one-off run instead, `uv run --with nvidia-cublas-cu12 --with
"nvidia-cudnn-cu12>=9,<10" ytscript run`. A tool install takes the same libraries
through `--with`:

```bash
uv tool install "ytscript[local] @ git+https://github.com/reecemiao/ytscript" \
  --with nvidia-cublas-cu12 --with "nvidia-cudnn-cu12>=9,<10"
```

Without them the model load fails on a missing `cudnn_ops64_9.dll` (Windows) or
`libcudnn_ops.so.9` (Linux). On Windows the `Lib/site-packages/nvidia/*/bin` folders of
the virtualenv have to be on `PATH` for the process. Check the setup before starting a
backfill:

```bash
uv run python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3', device='cuda', compute_type='float16'); print('ok')"
```

The default `whisper_device = "cuda"` makes a broken CUDA install fail loudly here
rather than quietly falling back to the CPU and running ten times slower.

## Use

```bash
ytscript init                    # write a starter ytscript.toml
$EDITOR ytscript.toml            # set the channel and the language

ytscript list                    # newest videos on the channel
ytscript drive-auth              # optional: sign in to Google Drive once
ytscript run --dry-run           # what would be transcribed
ytscript run                     # first run: the latest 30 videos
ytscript run                     # later runs: only what is new

ytscript polish scripts          # re-clean scripts already written

ytscript failures                # what an earlier run could not finish
ytscript run --only-failed       # take another run at exactly those
```

Scripts land in `output_dir` as `2024-05-01_Video-title_VIDEOID.txt`, and every finished
video is recorded in the state file, so re-running is cheap and safe. State is written
after each video, so an interrupted backfill resumes where it stopped. A video that
fails is not recorded as done — it goes on the state file's failure list instead, so
`ytscript failures` can show it and `--retry-failed` can pick it back up long after it
has scrolled out of the `check_limit` window. See [When a download
drops](#when-a-download-drops).

TXT and Markdown outputs include the video's `#hashtags` before the transcript,
when available. Tags are extracted from the title and description, with duplicates
removed in order. The video description is omitted from every output format.
JSON includes `video.hashtags` (an empty list when no hashtags are available).

Useful flags on `run`:

| Flag | Effect |
| --- | --- |
| `--channel @handle` | Override the configured channel |
| `--language zh` | Override the main language (`auto` detects it) |
| `--batch-size N` | Clips decoded at once; `1` turns batching off |
| `--vocabulary NAME` | Terms and rewrites for the channel: a built-in name or a file |
| `--limit N` | Check the newest N videos, whatever the state file says |
| `--backfill` | Check `initial_backfill` videos again (default 30) |
| `--catch-up` | List back past `check_limit` until reaching a video the last run handled |
| `--format txt,md,json` | Write more than one rendering |
| `--timestamps` | Prefix each paragraph with `[hh:mm:ss]` |
| `--dry-run` | List what is missing without downloading anything |
| `--retry-failed` | Also re-attempt videos an earlier run could not finish |
| `--only-failed` | Do just those, skipping the channel listing and the attempt limit |
| `--retries N` | Extra attempts a download gets when the connection drops (default 3) |
| `--keep-audio` | Keep the downloaded audio next to the scripts |
| `--drive` / `--no-drive` | Also copy each script into Google Drive, or not |
| `--drive-folder ID` | The Drive folder they go into |
| `--members-only` | Also transcribe members-only videos (needs cookies) |
| `--no-members-only` | Pass over members-only videos (the default) |
| `--cookies FILE` | Netscape `cookies.txt` from a signed-in session |
| `--cookies-from-browser firefox` | Read those cookies straight out of a browser |

The cookie and members-only flags work on `list` too.

`ytscript failures` prints the failure list — id, attempts, when, title and the error —
and `ytscript failures --clear [ID ...]` forgets entries, which also resets their
attempt count.

`ytscript polish` runs the same clean-up a run does over scripts that already exist —
useful after adding a term to the vocabulary, or on a backlog transcribed before it had
one. It takes files or directories (`.txt` and `.md`), rewrites them in place, and has
`--vocabulary NAME`, `--simplified` and `--dry-run`.

## Configuration

Settings are read from `ytscript.toml` (searched for in the working directory and its
parents), then `YTSCRIPT_*` environment variables, then CLI flags — later sources win.
Both a flat file and a `[ytscript]` section are accepted.

```toml
channel = "@channelhandle"   # handle, channel id (UC...) or any channel URL
language = "zh"              # main spoken language, ISO 639-1; "auto" to detect

initial_backfill = 30        # videos transcribed on the very first run
check_limit = 5              # videos inspected on later runs
catch_up = false             # list further back until a video the last run handled
catch_up_limit = 100         # the furthest back catch_up goes

download_retries = 3         # extra attempts when the connection drops; 0 means one try
retry_backoff = 5.0          # seconds before the second attempt, doubling after that
socket_timeout = 30.0        # seconds a stalled connection gets before it counts as failed
retry_failed = false         # every run also re-attempts what the failure list holds
retry_max_attempts = 3       # times a failed video is picked up again before it is left alone

backend = "faster-whisper"   # or "openai"
whisper_model = "large-v3"   # tiny | base | small | medium | large-v3 | distil-large-v3
whisper_device = "cuda"      # "cpu", "cuda", ...
whisper_compute_type = "float16"   # "int8" on CPU, "float16" on GPU
whisper_initial_prompt = "以下是普通话的句子。"   # seeds simplified characters
whisper_batch_size = 4       # clips decoded at once; 1 turns batching off
whisper_condition_on_previous_text = false   # false stops the model looping a phrase

prompt_from_metadata = true  # prime each video with its own hashtags
vocabulary = "zh-finance"    # terms and rewrites; a built-in name or a file path

output_dir = "scripts"
output_formats = ["txt"]     # any of txt, md, json
timestamps = false
paragraph_gap = 2.0          # silence in seconds that starts a new paragraph
polish = true                # tidy punctuation, looped phrases and known bad spellings
convert_to_simplified = false   # traditional -> simplified; needs --extra zh

state_file = ".ytscript-state.json"
keep_audio = false
audio_format = "bestaudio[ext=m4a]/bestaudio/best"

# Optional: copy every finished script into Google Drive as well.
drive_upload = false
drive_folder_name = "ytscript"     # folder made in My Drive; "" uploads to the root
# drive_folder_id = "1AbC..."      # an existing folder instead (id or its URL)
# drive_credentials_file = "drive-credentials.json"        # OAuth client secrets
drive_token_file = ".ytscript-drive-token.json"            # written by `drive-auth`
# drive_service_account_file = "drive-service-account.json"  # unattended runs
drive_scope = "drive.file"         # or "drive", for a folder ytscript did not create

# Signing in — needed for members-only and age-restricted videos.
# cookies_file = "cookies.txt"        # Netscape cookies.txt export
# cookies_from_browser = "firefox"    # BROWSER[+KEYRING][:PROFILE][::CONTAINER]
include_members_only = false          # true also transcribes members-only videos
```

A later run only checks the newest `check_limit` videos, so a channel that uploads more
than that between runs leaves the rest behind. With `catch_up = true` (or `--catch-up`
for one run) the listing starts at `check_limit` and doubles until it takes in a video
the state file already knows — transcribed or on the failure list — so everything
uploaded since the last run is picked up. It stops at `catch_up_limit` and says so if it
never finds one. An explicit `--limit` or `--backfill` overrules it, and the first run
still uses `initial_backfill`. It combines with `--retry-failed`.

Every key has a matching environment variable: `YTSCRIPT_CHANNEL`,
`YTSCRIPT_LANGUAGE`, `YTSCRIPT_BACKEND`, and so on.

### When a download drops

YouTube hangs up part-way through a download often enough that a backfill of thirty
videos rarely gets through untouched:

```
[download]  63.2% of 48.19MiB at 1.02MiB/s ETA 00:17
[download] Got error: ('Connection aborted.', ConnectionResetError(10054,
'远程主机强迫关闭了一个现有的连接。', None, 10054, None))
```

That is the network, not the video — the same URL usually works seconds later. ytscript
handles it in two places.

**During the run.** A request that fails on something that looks like network trouble is
made again, waiting `retry_backoff` seconds, then twice that, then twice that again, for
`download_retries` extra attempts. yt-dlp resumes from the `.part` file it already has,
so a drop at 63% costs the pause, not the 63%. Refusals are told apart from drops and
are not retried: a members-only video or a deleted one fails immediately, as it should.
`--retries 6` widens it for a bad line, `--retries 0` turns it off.

**Between runs.** A video that still fails — its retries used up, the backend out of
memory, Drive refusing the upload — is written to the state file under `failures`, with
the error, the attempt count and enough about the video to fetch it again:

```bash
ytscript failures
# 1 video(s) failed; 'ytscript run --retry-failed' tries them again:
#   dQw4w9WgXcQ  2 attempt(s)  2024-05-02T09:14:31+00:00  Market wrap, May 1
#       could not download audio for dQw4w9WgXcQ: ('Connection aborted.', ...)
```

This matters for a backfill. A plain run only looks at the newest `check_limit` videos,
so a video that failed while thirty were being transcribed is out of the window by the
next run and would never be seen again. `--retry-failed` puts the failure list back in
front of the queue whatever its age, and `--only-failed` does those and nothing else,
skipping the channel listing entirely:

```bash
ytscript run --retry-failed      # the newest few, plus everything that failed before
ytscript run --only-failed       # just the failures, no listing
```

Set `retry_failed = true` to make every run do it. A video that keeps failing is picked
up `retry_max_attempts` times and then left alone, so a genuinely broken one does not
cost a download on every run:

```
left 1 failed video(s) alone after retry_max_attempts; 'ytscript run --only-failed'
tries them anyway
```

`--only-failed` ignores that limit — it is an explicit request — and `ytscript failures
--clear [ID ...]` forgets entries entirely, resetting their counts. A video that
succeeds drops off the list by itself.

### Members-only videos

A channel's members-only videos show up in its uploads listing, but YouTube refuses the
audio to anyone who is not signed in as a member:

```
ERROR: [youtube] 58iGVbvDu9Q: Join this channel to get access to members-only content
like this video, and other exclusive perks.
```

So `ytscript` passes over them by default and says how many it left:

```
checked 5 video(s); 3 already had a script
skipped 1 members-only video(s); pass --members-only with cookies from a member account
to include them
```

They are recognised from the "Members only" badge in the listing, so nothing is
downloaded. Each one is noted in the state file under `members_only`, and the first run
with the setting on takes all of them, oldest first, however long ago they scrolled out
of the `check_limit` window:

```
checked 5 video(s); 5 already had a script
picked up 7 members-only video(s) an earlier run passed over
```

A state file from before ytscript kept that note has nothing on record, so the first
signed-in run lists the channel back as far as the oldest video the state file knows —
the furthest an earlier run reached — and takes the members-only ones in that stretch.
It does that once; after that the note covers it. Members-only videos further back than
any run ever looked are left alone, as they always were; `--limit N` reaches them.

A members-only video that fails on that run moves to the failure list like any other,
and `--retry-failed` takes it from there.

To transcribe them, point ytscript at cookies from an account that holds the membership
and turn the setting on:

```toml
cookies_from_browser = "firefox"   # or cookies_file = "cookies.txt"
include_members_only = true
```

or, for one run:

```bash
ytscript run --cookies-from-browser firefox --members-only
```

`cookies_from_browser` takes yt-dlp's `BROWSER[+KEYRING][:PROFILE][::CONTAINER]` syntax
(`chrome`, `firefox:dev-edition`, `chromium+gnomekeyring`). It reads the browser's cookie
store directly, which is the easier of the two: Chromium locks its database while it is
running, so close the browser first, or use `cookies_file` with a `cookies.txt` export
instead. Either way the cookies are a live login; `cookies.txt` is in `.gitignore`, and
anything you export under another name belongs there too.

Signed-in requests can only use YouTube's web clients, and those need a JavaScript
runtime to solve YouTube's challenges. `uv sync` installs one (Deno, through yt-dlp's
`deno` extra) with the solver scripts. If members-only downloads fail like this:

```
ERROR: [youtube] DK_lw0iPBtc: The page needs to be reloaded.
```

the environment is missing them or yt-dlp is out of date; `uv sync` again, and
`python -m yt_dlp -v --cookies-from-browser firefox --simulate URL` should report
`JS runtimes: deno-…`.

Turning `include_members_only` on without either cookie setting is refused up front,
since every one of those downloads would fail. A signed-in run also gets you
age-restricted videos, which fail the same way for the opposite reason.

`ytscript list` always shows members-only videos, marked, whatever the setting says:

```
58iGVbvDu9Q  2024-05-01  Members-only Q&A  [members only]
```

### Chinese

`language` is the one setting worth getting right. `"zh"` skips the detection pass and
keeps Whisper from drifting into Japanese on unclear Mandarin — the two share enough
characters that autodetection flips on noisy audio. Use `"auto"` only for a channel that
genuinely switches languages.

Whisper transcribes Mandarin into traditional characters about as readily as simplified,
and it will switch between them inside one video. `whisper_initial_prompt` settles it:
the seed sentence is fed to the model as if it were the transcript so far, so a
simplified sentence pulls the rest of the output that way.

```toml
# one or the other, not both
whisper_initial_prompt = "以下是普通话的句子。"   # simplified
whisper_initial_prompt = "以下是普通話的句子。"   # traditional
```

It is a nudge, not a guarantee — a few characters can still come out the other way. For
uniform output, `uv sync --extra zh` and set `convert_to_simplified = true`, which runs
[OpenCC] over the text before it is written; without the extra installed the setting
warns once and leaves the characters alone. The prompt also matters if you change
`language`: a Chinese seed on English audio makes the transcription worse, so change or
remove it along with the language. Leaving `whisper_initial_prompt` out of the config
entirely gets the stock sentence for `language`; `whisper_initial_prompt = ""` gets no
seed at all.

Output is written with no spaces between Chinese segments, the way the language is
written; a Latin word inside a sentence still keeps the spaces on either side of it.

### Getting the words right

Whisper decodes a word it is expecting far more readily than one it is not, and the
words a niche channel leans on — tickers, index nicknames, the host's own name — are
exactly the ones a general model has no reason to expect. Left alone it guesses at the
sounds: 费半 (a Mandarin nickname for the Philadelphia semiconductor index) comes out as
飞班 or 肺瓣, 对冲基金 as 对中基金, 资产负债表 as 自然负债表, SNDK as `S&DK`.

Three settings work on this, and they stack:

- **`prompt_from_metadata`** (on by default) primes the model with `#hashtags`
  extracted from the video's title and description, such as `#ASML #TSM #NVDA`.
  Ordinary title and description text is excluded. Without hashtags, only the
  configured language seed and vocabulary are used.
- **`vocabulary`** adds the terms the channel says every episode, and rewrites what the
  model gets wrong anyway. `"zh-finance"` ships with ytscript for a Mandarin US-market
  channel; the file is small, commented and meant to be copied:

  ```bash
  cp "$(uv run python -c 'import ytscript.vocabulary as v; print(v.DATA_DIR)')/zh-finance.txt" mine.txt
  ```

  ```
  # a term is seeded into the prompt
  杰克逊霍尔
  # a rewrite is seeded and applied to the output
  对中基金 => 对冲基金
  CTS => CDS
  ```

  Rewrites are literal, not regular expressions. An ASCII left-hand side only matches as
  a whole word, so `CTS` never fires inside `CTSX`; a Chinese one matches anywhere, since
  the language has no word boundaries to key on. Point `vocabulary` at your copy and add
  to it as you read the scripts — the mistakes a model makes are specific to the voice.

- **`polish`** (on by default) cleans the text after recognition: Chinese sentences get
  the fullwidth punctuation they are written with (`大家好,` → `大家好，`), while the
  commas in `1,250` and the colon in a URL are left alone; a phrase the model looped on
  is kept once instead of a dozen times; and the vocabulary's rewrites are applied.

The prompt is capped at 200 characters, because Whisper conditions on about 224 tokens
and silently drops the rest. The seed sentence and the video's own subject go in first,
then terms — the ones named in the title before the rest, since those are the words the
episode actually says.

`whisper_condition_on_previous_text` is the other accuracy setting, and ytscript
defaults it to `false` where Whisper's own default is `true`. Feeding each clip the text
of the one before it is what makes the model repeat a phrase for a minute once the audio
goes quiet. Batched decoding has no previous clip to condition on and behaves as if the
flag were off regardless, so `false` also keeps batched and sequential runs — including
the one-clip-at-a-time retry after an out-of-memory error — sounding the same.

None of this touches the audio, so a script can be re-cleaned without re-transcribing:
add the term, then `ytscript polish scripts`.

### Choosing a model

`large-v3` at `float16` is the default because it is the best Chinese accuracy an 8 GB
card can hold — Chinese is one of the languages where the jump from `small` to
`large-v3` is largest, and a card with 8 GB has the room. Approximate cost of a
30-minute video on a laptop RTX 4070 (8 GB):

| Model | Compute type | VRAM at `whisper_batch_size = 4` | 30 min of audio |
| --- | --- | --- | --- |
| `large-v3` | `float16` | ~6 GB | 1–2 min |
| `large-v3` | `int8_float16` | ~4 GB | 1–2 min, slightly less accurate |
| `medium` | `float16` | ~3.5 GB | under a minute |
| `small` | `float16` | ~2 GB | under a minute, clearly worse on Chinese |
| `small` | `int8` on CPU | — | 6–12 min, batching does not apply |

Times are a ballpark; they move with audio quality and how much the VAD filter trims.

If a long video runs out of memory — a game or a browser is sharing the card — lower
`whisper_batch_size` first, then move to `whisper_compute_type = "int8_float16"`. Drop to
a smaller model last: quantising costs far less accuracy than `large-v3` → `medium` does.
On a machine with no NVIDIA GPU, set `whisper_device = "cpu"` and
`whisper_compute_type = "int8"`.

`distil-large-v3` is worth knowing about but not for this: it is English-only. For
Chinese the choice is between the full `large-v3` and a smaller multilingual model.

At those rates the first run — `initial_backfill = 30` videos of about 30 minutes each,
some 15 hours of audio — takes roughly 30 to 60 minutes of GPU time plus downloads. It
writes state after every video, so it can be interrupted and resumed. Later runs only
look at `check_limit` videos and usually transcribe nothing.

### Batching

`whisper_batch_size` decides how many 30-second clips are decoded at once. Batching is
the cheapest speedup available — typically two to four times faster than one clip at a
time, for the same transcript — so it is on by default.

What it costs is VRAM, and the beam search multiplies it: `whisper_batch_size = 4` at the
default beam size means 20 concurrent decode streams. 4 is the default because it leaves
headroom on an 8 GB card that is also driving a display; a 12 GB or larger card can take
8 or 16. Set it to `1` to turn batching off entirely.

Getting it wrong is not fatal. A batch that does not fit is caught, logged, and that one
video is retried a clip at a time, so a run finishes rather than failing halfway. If that
warning shows up on every video, lower the setting — the retry is much slower than
getting the batch size right.

```bash
ytscript run --batch-size 8      # try a larger batch for one run
```

Batching needs faster-whisper 1.1 or newer, which is the floor the `local` extra sets and
what `uv.lock` pins. An older version logs a warning and transcribes sequentially.

## Google Drive

Optional: with `drive_upload` on, every script ytscript writes is also copied into
Google Drive. The local files under `output_dir` are written either way — Drive is a
copy, not a destination — so turning this off later changes nothing about the scripts
already on disk.

```bash
uv sync --extra drive            # or: uv sync --extra local --extra drive
```

`drive_credentials_file` is the OAuth client secrets JSON that identifies ytscript to
Google. It is not a password and grants nothing on its own — signing in does that — and
getting one is free, with no billing account. In the [Google Cloud console]:

1. Create a project.
2. **APIs & Services → Library**: enable the **Google Drive API**.
3. **Google Auth Platform** (**APIs & Services → OAuth consent screen** in the older
   interface): fill in the app name and your email, with user type **External**, or
   **Internal** on a Workspace account.
4. **Clients → Create client**, application type **Desktop app**, then **Download JSON**.
5. **Audience → Publish app**, which saves a weekly re-authorisation; see below.

The file starts with `{"installed": {"client_id": "....apps.googleusercontent.com"`. One
that starts with `"web"` came from the wrong application type, and one holding
`"type": "service_account"` belongs in `drive_service_account_file` instead.

Save it in the checkout (`drive-credentials.json` is in `.gitignore`), point the setting
at it, and sign in once:

```toml
drive_upload = true
drive_credentials_file = "drive-credentials.json"
drive_folder_name = "ytscript"
```

```bash
ytscript drive-auth              # opens a browser, then caches the token
ytscript run
```

`drive-auth` opens the Google sign-in in a browser on the machine it runs on and writes
the result to `drive_token_file`. Runs after that need no browser: the token refreshes
itself, which is what makes an unattended `ytscript run` work. Delete the file and run
`drive-auth` again to sign in as someone else.

A run reports what went up:

```
wrote 2 file(s):
  scripts/2024-05-01_Video-title_VIDEOID.txt
  scripts/2024-05-02_Another-one_VIDEOID2.txt
uploaded 2 file(s) to Google Drive:
  2024-05-01_Video-title_VIDEOID.txt  https://drive.google.com/file/d/.../view
  2024-05-02_Another-one_VIDEOID2.txt  https://drive.google.com/file/d/.../view
```

The Drive file id and link of every upload go into the state file next to the local
paths. Uploads are matched by file name inside the folder, so re-transcribing a video
replaces its copy in Drive instead of leaving a second one called `... (1)`.

Sign-in happens once, before the first download, so a token that has gone stale costs a
second rather than a whole backfill. If an upload itself fails, that video counts as
failed: it is not written to the state file, and the next run transcribes and uploads it
again.

### Publishing, and the seven-day token

While the app's publishing status is `Testing`, Google hands out refresh tokens that
stop working after 7 days, so an unattended run dies a week after you authorised it.
**Audience → Publish app** is what stops that, and it costs nothing: the default
`drive.file` scope is not a sensitive one, so Google does not put the app through its
verification review. Leaving it in `Testing` also means listing your own account under
**Audience → Test users**, since a testing app refuses everyone else; once the app is
published, that list stops mattering.

Publishing does not rescue a token you already have. The 7 days are stamped on the
refresh token when it is issued, so a sign-in from before the app was published still
stops working a week later. Delete `drive_token_file` and run `drive-auth` again.

The wider `drive` scope *is* restricted and does need the verification review before it
can be published, which is one more reason to leave `drive_scope` alone unless an
existing folder makes it necessary — or to use a service account, which none of this
applies to.

### When the sign-in is refused

**"Access blocked: … has not completed the Google verification process"** is Google
turning the sign-in away, before ytscript sees anything. One of three things:

- The app is still in `Testing` and the account signing in is not on the test-user list.
  Watch for a browser signed in as somebody other than the project's owner. Add the
  address under **Audience → Test users**, or publish the app.
- The app is published and the **Data Access** page lists a sensitive or restricted
  scope. Production needs the verification review for those. Take the scope off that
  page — ytscript only ever asks for the one in `drive_scope` — or go back to `Testing`.
- A Workspace administrator blocks unverified third-party apps outright. Nothing in the
  Cloud project changes that: on a Workspace you own, user type **Internal** sidesteps
  verification altogether, and otherwise a service account is the way through.

A **"Google hasn't verified this app"** page is the milder one and not a refusal:
**Advanced → Go to …** carries on. It is your own app on your own project.

### Behind a proxy

Uploads go to `www.googleapis.com`, which is not always reachable directly. ytscript
uses whatever proxy the rest of the machine uses — `HTTPS_PROXY` and friends first, then
the Windows registry or the macOS network settings, the same places yt-dlp looks — so a
setup where downloads already work needs nothing more. `ytscript -v run` says which
proxy it picked (`-v` goes before the subcommand).

Only when the machine has none configured is there anything to set:

```powershell
$env:HTTPS_PROXY = "http://127.0.0.1:7890"   # your client's HTTP port
```

A SOCKS-only client takes `socks5://127.0.0.1:1080` in the same variable. The port is
worth reading rather than guessing; on Windows this prints the one the system uses:

```
reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings" /v ProxyServer
```

Two failures look alike from the outside and are worth telling apart. A timeout
(`WinError 10060`) says the request went out and nothing came back; the error names the
proxy it went through, or says it went direct. A complaint about **PySocks** means the
proxy was ignored rather than used: httplib2, which the Google client is built on,
silently declines to proxy anything when PySocks is missing, so a proxy setting that
looks right does nothing at all. The `drive` extra installs it, and `uv sync --extra
drive` is the repair.

Before the first download, the saved sign-in is refreshed at `oauth2.googleapis.com`, through
the same proxy. A connection that drops there (an `SSLEOFError`, say) is tried twice
more, a few seconds apart. If it stays down, the error says it is the network. The
saved token is still good and `drive-auth` will not help, so run again once the
connection is back. Only an answer from Google itself, such as `invalid_grant` for a
revoked or week-old token, asks for a fresh sign-in.

### Who this lets into your Drive

Only you. Publishing is about the consent screen, not about your files: it means any
Google account may sign in to the app, and each one that does grants access to *its own*
Drive and gets its own token. There is no shared pool for someone else to reach yours
through.

What does reach your Drive is `drive_token_file` — that is the file to guard, which is
why it is written mode 600 and is in `.gitignore`. Anyone holding it can act as ytscript
on your account until you revoke it. `drive-credentials.json` is much less sensitive: a
desktop client secret is not a real secret, since anyone can unpack a distributed app to
find one, and on its own it opens nothing.

Even the token is fenced in by the default `drive.file` scope: ytscript sees the files
it created and nothing else, so the documents, photos and folders already in your Drive
are outside what it can read, let alone change. The scripts it uploads are private to
your account until you share them.

To end it, remove the app under [Google Account → Data & privacy → Third-party apps &
services][permissions]. The cached token stops working at once, and the local scripts
stay exactly where they are.

### Where the files land

`drive_folder_name` (default `ytscript`) is a folder ytscript creates in My Drive on the
first upload and reuses afterwards. Set it to `""` to upload straight to the root of My
Drive.

To use a folder that already exists, give its id — or just paste the URL you see when
the folder is open, `https://drive.google.com/drive/folders/1AbC...`, which ytscript
reads the id out of:

```toml
drive_folder_id = "1AbC..."
drive_scope = "drive"
```

`drive_scope` is why that second line is there. The default `drive.file` is per-file
access: ytscript can only see files it uploaded itself, which is the narrowest thing
that works and keeps the rest of your Drive out of reach. A folder made in the Drive web
interface is not one of those files, so reaching it needs the wider `drive` scope.
Changing the scope invalidates the cached sign-in — delete `drive_token_file` and run
`drive-auth` again.

### Unattended, without a browser

A service account signs in with a key file instead of a browser, which suits a server
that has neither. It also walks past everything above: no consent screen, no test users,
no verification, no `drive-auth`, and no token that expires after a week. In the same
Cloud project:

1. **IAM & Admin → Service Accounts → Create service account.**
2. On the new account, **Keys → Add key → Create new key → JSON**, and save it as
   `drive-service-account.json` in the checkout (it is in `.gitignore`).
3. In Drive, make the folder the scripts should go to and **Share** it with the
   account's `...@....iam.gserviceaccount.com` address as **Editor**.

```toml
drive_upload = true
drive_service_account_file = "drive-service-account.json"
drive_folder_id = "1AbC..."      # the folder shared with the service account
```

`ytscript run` then uploads with no further setup. `drive_folder_id` is required here: a
service account has no Drive of its own to write to, and ytscript refuses the
combination up front rather than failing on the first upload. Set
`drive_credentials_file` or `drive_service_account_file`, not both.

The tradeoff is ownership — the uploaded files belong to the service account, and you
see them through the shared folder. Signing in as yourself with `drive-auth` is the way
to own them outright.

## Running it on a schedule

`ytscript run` is idempotent, so a cron entry is enough:

```cron
0 * * * * cd /srv/ytscript && /srv/ytscript/.venv/bin/ytscript run >> run.log 2>&1
```

## As a library

```python
from ytscript import Config, Pipeline

report = Pipeline(Config(channel="@channelhandle", language="zh")).run()
print(report.written)
```

`Pipeline` takes an optional `client` and `transcriber`, so a different source or
speech-to-text engine only has to match the small protocol in
`ytscript/transcribers/base.py`. `run()` takes the retry switches too —
`run(retry_failed=True)` and `run(only_failed=True)` — and the report it returns carries
`failed`, `retried` and `given_up` alongside `written`.

## Development

The project is managed with [uv] and linted and formatted with [ruff]. Both tool
versions are pinned in `uv.lock` too, so everyone — hooks, CI, a plain `uv run` — gets
the same ones.

```bash
uv sync                                  # dev environment, no transcription backend
uv sync --extra local                    # add faster-whisper to it
uv run pre-commit install --install-hooks   # once per checkout
```

```bash
uv run pytest                            # tests
uv run ruff check --fix                  # lint
uv run ruff format                       # format
uv run ytscript --help                   # the CLI from the checkout
```

Dependencies change through uv, so `uv.lock` moves with `pyproject.toml`:

```bash
uv add yt-dlp                            # or edit pyproject.toml, then: uv lock
```

`uv lock --check` gates both the push hook and the CI lint job, so a `pyproject.toml`
edit that leaves the lockfile behind fails before it reaches review.

The test suite fakes YouTube, the transcriber and Google Drive, so it needs no network,
no model, no API key, no Google credentials and no extra installed — a bare `uv sync` is
enough to run it.

### Hooks

`uv run pre-commit install --install-hooks` wires up two stages:

| Stage | Runs |
| --- | --- |
| `pre-commit` | whitespace and YAML/TOML hygiene, `ruff check --fix`, `ruff format` |
| `pre-push` | `ruff check`, `ruff format --check`, `uv lock --check`, `pytest` |

The commit hooks fix files; the push hooks only report, so a push fails on the same
things CI would fail on. Both run ruff and pytest through `uv run --frozen`, which keeps
`uv.lock` the only place a tool version is set. `git push --no-verify` skips them.

### CI

`.github/workflows/ci.yml` runs on every push to `main`, every pull request, and on
demand from the Actions tab:

- **lint** — `uv lock --check`, `ruff check`, `ruff format --check`
- **test** — pytest on Python 3.11, 3.12 and 3.13 on Linux, plus 3.13 on macOS and
  Windows
- **extras** — installs `local` and `openai` separately and imports each backend against
  its real dependency, which the faked unit tests cannot cover
- **build** — `uv build`, then installs the wheel in a clean environment and runs
  `ytscript --help`

[Google Cloud console]: https://console.cloud.google.com/
[permissions]: https://myaccount.google.com/permissions
[uv]: https://docs.astral.sh/uv/
[ruff]: https://docs.astral.sh/ruff/
[faster-whisper]: https://github.com/SYSTRAN/faster-whisper
[CTranslate2]: https://github.com/OpenNMT/CTranslate2
[OpenCC]: https://github.com/BYVoid/OpenCC
