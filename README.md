# Voxtral at home

Talking out loud with an AI that runs entirely on a home computer: it listens, looks things up online, and answers with a natural voice.

> [!WARNING]
> **This is a research toy, not a product.** I made it to experiment with hosting AI at home and to see how far small models go on an ordinary graphics card. Not a ton of work went into it: it was built in a couple of days, assisted by AI, and tested on one machine. Expect rough edges and wrong answers, and no support. Don't rely on it for anything that matters.

It uses [Voxtral Mini 3B](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) to listen and answer, [Voxtral TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) to speak (both by Mistral), and optionally [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) (by Google) to think. French and English.

## How it works

```mermaid
flowchart LR
    you((You)) -- voice --> vad
    subgraph page [Web page]
        vad[Silero VAD<br>notices when you<br>start and stop talking]
        play[Loudspeaker]
    end
    subgraph home [Your computer]
        stt[Voxtral Mini 3B<br>writes down<br>what you said]
        think{{Look something up?<br>Then write the answer}}
        tts[Voxtral TTS<br>reads each<br>sentence aloud]
    end
    subgraph internet [Internet]
        web[(Weather, news,<br>web pages)]
    end
    vad -- recording --> stt -- text --> think -- text --> tts -- sound --> play --> you
    think <-- "only a city or<br>search words" --> web
```

The box in the middle is the interesting part. Two models can do it, and you choose on the page:

| | **Fast** | **Smart** |
|---|---|---|
| Who thinks | Voxtral Mini (3B), which is already loaded to listen | Gemma 4 (26B), running on the processor |
| Small talk: the first sentence is ready after | 0.5 to 1 s | 2 to 3 s |
| With a web search | 2 to 3.5 s | 5 to 8 s |
| Follows a conversation | so-so | well |
| Invents things | sometimes, despite the checks | less often |

### One turn, in fast mode

A 3B model forgets to search, searches badly, and invents facts. Most of `talk.py` is there to work around that:

```mermaid
flowchart TD
    A[What you said] --> B{Voxtral: weather, news,<br>search or nothing?}
    B -- nothing --> C[Voxtral answers<br>from your recording]
    C --> D{Does it say<br>it doesn't know?}
    D -- no --> Z[Spoken]
    B -- search --> E[Voxtral writes<br>the search words]
    D -- yes --> E
    E --> F[Read the results<br>and the best 2 pages]
    B -- weather, news --> G[Open-Meteo,<br>Google News]
    F --> H[Voxtral answers<br>from that text only]
    G --> H
    H --> I{"Each sentence: are its names<br>and numbers in the text?<br>(not for weather)"}
    I -- yes --> Z
    I -- no --> X[Not spoken]
```

### One turn, in smart mode

A bigger model needs almost none of this. Gemma is told it may answer with a line such as `SEARCH: films december 2026`. The program does the search and gives it the result:

```mermaid
sequenceDiagram
    participant Y as You
    participant V as Voxtral
    participant G as Gemma 4
    participant W as Web
    Y->>V: voice
    V->>G: text
    G->>W: SEARCH: ...
    W->>G: pages
    Note over G: at most 2 lookups
    G->>V: answer, one sentence at a time
    V->>Y: voice
```

### What runs where

Fitting everything in 10 GB of graphics memory was the main puzzle.

```mermaid
flowchart TB
    subgraph gpu [Graphics card, 10 GB]
        A[Voxtral Mini 3B, mostly 4-bit<br>3.7 GB + working memory]
        B[Voxtral TTS, 4-bit<br>about 3 GB]
        C[Helps Gemma read<br>0.7 GB]
    end
    subgraph ram [Processor and RAM]
        D[Gemma 4 26B, 4-bit<br>14 GB, smart mode only]
        E[Voxtral's word table<br>0.75 GB]
        F[SearXNG search engine]
    end
    D -.- C
    E -.- A
```

Three programs are started by `voxtral.sh` and talk over local ports: `server.py` (8090, with Voxtral Mini inside), [CrispASR](https://github.com/CrispStrobe/CrispASR) (8091, runs Voxtral TTS) and [llama.cpp](https://github.com/ggml-org/llama.cpp) (8093, runs Gemma). SearXNG runs in a container (8889).

## Try it

You need Linux, an NVIDIA card with 10 GB, `uv`, `ffmpeg`, `curl` and `openssl`; `podman` or `docker` for web search; about 20 GB of disk, or 35 GB with smart mode, which also takes 14 GB of RAM.

```bash
./setup.sh            # downloads 12 GB into this folder; add --smart for Gemma (14 GB more)
./voxtral.sh start    # then open http://127.0.0.1:8090 and press "Start talking"
./voxtral.sh stop     # also: restart, status, logs
```

For smart mode, set `VOXTRAL_SMART=1` in `voxtral.env`. To use it from a phone or another computer, set `VOXTRAL_HOST=0.0.0.0` and open `https://<this machine>:8443`: browsers only give the microphone to https pages, and the certificate is home-made, so accept the warning. **There is no password: never expose it to the internet.**

The page can also write down or answer questions about a recording. Same thing from a terminal, in OpenAI's format:

```bash
curl -F file=@meeting.m4a -F language=en http://127.0.0.1:8090/v1/audio/transcriptions
```

## Reading the code

| File | What it does |
|---|---|
| `ui.html` | the page: detects your voice, plays the answer, lets you interrupt |
| `server.py` | the web server, connects everything |
| `engine.py` | loads Voxtral Mini in 4-bit, transcribes, generates text |
| `talk.py` | one turn of conversation, fast mode |
| `brain.py` | the same with Gemma, smart mode |
| `web.py` | weather, news, web search |
| `grounding.py` | finds invented names and numbers |
| `speech.py` | text to speech |
| `setup.sh`, `voxtral.sh` | install and run |

## What I learned

- **Ask a speech model to transcribe a question, and it may answer it instead.** Fix: put a recorded sentence ("Here is what the person said.") in front of the recording and start the reply with its text. The model is then already transcribing when it reaches the question. Exact transcripts went from 24 to 31 out of 36 short clips.
- **Compress the thinking, not the listening.** In 4-bit, the audio part of Voxtral visibly suffers, so it stays in 16-bit. It is small anyway.
- **Compression was not what made it "stupid".** On 34 questions, the uncompressed model made the same decisions about what to look up. Size matters more: Gemma got 40 out of 40 on a similar list.
- **Good search words matter most.** "Films in France" finds nothing useful, "films december 2026" does.
- **After a search, hide the conversation from a small model.** Otherwise it repeats its earlier answers instead of reading the new page.
- **A big model on the processor is usable** if it is a mixture of experts: only a part of Gemma works on each word, so it writes about 15 words per second from RAM.
- **Silence is what makes it feel slow.** The answer is prepared during your pause, before it is certain that you have finished, and a "let me check" is said while it searches.

These are small home-made tests on one computer, not benchmarks.

## Limits

- It mixes up facts, such as the date of one film given to another. Fast mode only checks that names and numbers exist in the pages, and smart mode has no such check.
- In fast mode, changing the subject after a search sometimes gets an odd reply.
- If it hears itself and stops talking, use headphones.
- When the graphics memory is full, the voice program crashes. It is restarted, and the sentence comes a few seconds late.
- With web access on, cities and search words go to Open-Meteo, Google News and the search engines behind SearXNG, and the pages found are visited. Your voice is never sent.

## Licences

The code here is MIT. The models are downloaded from their authors and have their own licences: Voxtral Mini and Gemma 4 are Apache 2.0, but **Voxtral TTS is CC BY-NC 4.0: non-commercial use only**.
