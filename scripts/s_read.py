"""What does a reader that knows nothing of this project say each neuron of s_neurons does, and does its reading hold on words and clips it was not shown?

A card is plain data: the words the neuron answers to most, words from the middle and the bottom of its range, each with its activation as a share of its
strongest, and the same for ten-second clips of music, by the caption each was made from, and recordings, by their label. It says nothing of chickens, of the
model or of how the neuron was found. MODEL reads it in a bare session (no tools, settings, hooks or MCP, an empty system prompt, an empty directory),
SAMPLES times, then predicts PAIRS pairs of words and of clips held out of the card: which of the two is the higher. Beside the neurons are as many
drawn at random from the same blocks (their cards are made alike), and each reading also predicts the pairs of another neuron.

Runs here, not on a machine. Kept in ~/out/s_read/<run>/: cards/<unit>.md, a reply file per card and sample, reads.parquet.

COMMIT=<run> python -m scripts.s_read <run of s_neurons, brought here>
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from chicken import run

MODEL, SAMPLES, WORKERS, PAIRS = "claude-sonnet-5-6", 2, 6, 20
TASK = """
---
Say what this unit does. Reply with only a JSON object:
{"reading": "at most two sentences: what the unit responds to, across its whole range",
 "label": "at most six words",
 "class": "one" | "one_plus_related" | "unrelated" | "cannot_tell",
 "confidence": a number from 0 to 1}
"one" = it responds to one thing; "one_plus_related" = one main thing plus weaker, related ones; "unrelated" = two or more things with no meaningful connection; "cannot_tell" = this data is not enough to say."""
PREDICT = """Here are {n} pairs of items that were not in the data above. In each pair one drives the unit clearly higher than the other. Using your reading, say which.

{pairs}

Reply with only JSON: {{"higher": ["a" or "b", one for each pair, in order]}}"""


def converse(turns):
    """The replies of one bare session to `turns`, one at a time."""
    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--model", MODEL, "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--no-chrome", "--disable-slash-commands", "--no-session-persistence", "--system-prompt", ""]
    replies = []
    with tempfile.TemporaryDirectory() as empty, subprocess.Popen(cmd, cwd=empty, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        for text in turns:
            p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n")
            p.stdin.flush()
            for line in p.stdout:
                event = json.loads(line)
                if event.get("subtype") == "init" and event.get("tools"):
                    raise RuntimeError(f"the reader has tools: {event['tools']}")
                if event.get("type") == "result":
                    if event.get("is_error"):
                        raise RuntimeError(f"the reader's turn failed: {event.get('result', '')[:300]}")
                    replies.append(dict(text=event["result"], cost_usd=event["total_cost_usd"]))
                    break
            else:
                raise RuntimeError(f"claude exited: {p.stderr.read()[:500]}")
        p.stdin.close()
    return replies


def answer(reply):
    """The JSON object of a reply, which may stand in a code fence."""
    text = reply["text"]
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def split(items, rng):
    """Half the items for the card, and pairs from the other half, one of its top twentieth against one of its lower half."""
    items = items.sample(frac=1, random_state=int(rng.integers(2**31))).reset_index(drop=True)
    shown, held = items.iloc[::2], items.iloc[1::2].sort_values("x", ascending=False)
    high, low = held.iloc[: len(held) // 20].sample(PAIRS // 2, random_state=0), held.iloc[len(held) // 2 :].sample(PAIRS // 2, random_state=0)
    return shown.sort_values("x", ascending=False), list(zip(high.text, low.text))


def card(words, clips):
    def rows(t, peak):
        middle = t.iloc[len(t) // 10 : len(t) // 2].iloc[:: max(1, len(t) // 25)].head(10)
        part = lambda title, q: f"{title}\n" + "\n".join(f"{x / peak:+.2f}  {s}" for x, s in zip(q.x, q.text))
        return "\n\n".join([part("Highest", t.head(30)), part("From the middle of the range", middle), part("Lowest", t.tail(15))])
    return ("A unit of a neural network that works with sound and with words. Its activation is given as a share of its strongest in each list.\n\n## Words given to it\n\n"
            f"{rows(words, words.x.abs().max())}\n\n## Ten-second clips played to it, by what each is\n\n{rows(clips, clips.x.abs().max())}\n")


def main():
    src, d, rng = run.of("s_neurons", sys.argv[1]), run.out(), np.random.default_rng(0)
    units, words, clips = (pd.read_parquet(f"{src}/{n}.parquet") for n in ("neurons", "words", "clips"))
    words = words[words.stratum == "noun"].assign(x=lambda t: t.filter(regex=r"^t\d").mean(1), text=lambda t: t.word)
    clips = clips[clips.source.ne("s_generate") | clips.group.eq("caption")]
    clips = clips.assign(x=clips.activation, text=np.where(clips.group == "caption", "Music: " + clips.prompt.fillna("").str.slice(0, 220), "Recording of a " + clips.thing.fillna("")))
    os.makedirs(f"{d}/cards", exist_ok=True)
    cards, pairs = {}, {}
    for k in units.index:
        (w, wp), (c, cp) = split(words[words.unit == k], rng), split(clips[clips.unit == k], rng)
        cards[k] = card(w, c)
        flips = rng.integers(2, size=len(wp) + len(cp))
        pairs[k] = [dict(kind="words" if i < len(wp) else "clips", a=lo if f else hi, b=hi if f else lo, higher="b" if f else "a") for i, ((hi, lo), f) in enumerate(zip(wp + cp, flips))]
        open(f"{d}/cards/{k:02d}.md", "w").write(cards[k])
    ask = lambda ps: PREDICT.format(n=len(ps), pairs="\n\n".join(f"{i}.\na: {p['a']}\nb: {p['b']}" for i, p in enumerate(ps, 1)))
    other = {k: units.index[(i + 1) % len(units)] for i, k in enumerate(units.index)}

    def one(job):
        k, s = job
        path = f"{d}/{k:02d}_s{s}.json"
        if not os.path.exists(path):
            json.dump(converse([cards[k] + TASK, ask(pairs[k]), ask(pairs[other[k]])]), open(path, "w"), indent=1)
        read, own, wrong = map(answer, json.load(open(path)))
        right = lambda said, ps, kind: float(np.mean([h == p["higher"] for h, p in zip(said["higher"], ps, strict=True) if p["kind"] == kind]))
        return dict(unit=k, sample=s, **read, words=right(own, pairs[k], "words"), clips=right(own, pairs[k], "clips"),
                    other_words=right(wrong, pairs[other[k]], "words"), other_clips=right(wrong, pairs[other[k]], "clips"))

    with ThreadPoolExecutor(WORKERS) as pool:
        reads = pd.DataFrame(pool.map(one, [(k, s) for k in units.index for s in range(SAMPLES)]))
    reads = reads.merge(units[["by", "end", "layer", "neuron"]], left_on="unit", right_index=True)
    reads.to_parquet(f"{d}/reads.parquet")
    print(reads.groupby("by")[["words", "clips", "other_words", "other_clips"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
