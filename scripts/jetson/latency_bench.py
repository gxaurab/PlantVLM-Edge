#!/usr/bin/env python3
"""
latency_bench.py -- TTFT + ITL/TPOT latency for a vLLM model on Jetson.

  TTFT              = submit -> first NON-EMPTY token received
  e2e_latency       = submit -> last token received
  generation_time   = e2e - TTFT                         (decode-only span)
  ITL == TPOT       = (e2e - TTFT) / (output_tokens - 1) (decode, first token excluded)
  per-user tok/s    = 1 / ITL   (single-client; NOT system throughput)

Single-client, sequential, batch-1 -> NO-LOAD interactive latencies.

IMAGE SOURCE:
  * a DIRECTORY          -> cycles through images in sorted order, one per request.
    Using many distinct images makes TTFT reflect REAL cold prefill (the cache
    can't hit on a repeated prompt) and is the deployment-realistic setting.

For fair cross-model comparison, ALWAYS run with --ignore-eos so every model
decodes EXACTLY --max-tokens tokens, and point every model at the SAME folder
so all see the same images in the same order.

Usage:
  python3 latency_bench.py /path/to/plant --n 40 --max-tokens 64 --ignore-eos --label name
  python3 latency_bench.py /path/to/one.jpg --n 40 --max-tokens 64 --ignore-eos --label name

Requires: requests   (pip install requests)
"""

import argparse
import base64
import json
import os
import statistics as st
import time

import requests

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect_images(path):
    """Return a sorted list of image paths. Accepts a file or a directory."""
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path)
                 if f.lower().endswith(IMG_EXTS)]
        files.sort()                      # deterministic order across all models
        if not files:
            raise SystemExit(f"no images ({IMG_EXTS}) found in {path}")
        return files
    if os.path.isfile(path):
        return [path]
    raise SystemExit(f"not a file or directory: {path}")


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_payload(img_b64, prompt, max_tokens, ignore_eos):
    payload = {
        "model": "plant-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": max_tokens,
        "stream": True,                       # REQUIRED for TTFT
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
        payload["min_tokens"] = max_tokens
    return payload


def one_request(endpoint, payload):
    """Return (ttft, e2e, completion_tokens) for a single streamed request."""
    t0 = time.perf_counter()
    ttft = None
    ntok = 0
    usage_tokens = None

    with requests.post(endpoint, json=payload, stream=True, timeout=180) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8")
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data.strip() == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage_tokens = chunk["usage"].get("completion_tokens")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            piece = choices[0].get("delta", {}).get("content")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                ntok += 1

    e2e = time.perf_counter() - t0
    tokens = usage_tokens if usage_tokens is not None else ntok
    return ttft, e2e, tokens


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summ(name, xs):
    m = st.mean(xs)
    s = st.stdev(xs) if len(xs) > 1 else 0.0
    print(f"{name:16s}: {m*1000:8.1f} +/- {s*1000:6.1f} ms   "
          f"(p50 {pct(xs,0.5)*1000:7.1f}, p90 {pct(xs,0.9)*1000:7.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", help="an image file OR a directory of images")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--prompt", default="What disease affects this plant?")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--ignore-eos", action="store_true",
                    help="force exactly --max-tokens decode steps (fair cross-model)")
    ap.add_argument("--label", default=None, help="model tag for the report header")
    args = ap.parse_args()

    image_paths = collect_images(args.images)
    # Pre-encode every image once so base64 cost never lands in a timed request.
    encoded = [encode_image(p) for p in image_paths]

    def payload_for(i):
        # cycle deterministically: request i uses image (i mod #images)
        j = i % len(encoded)
        return build_payload(encoded[j], args.prompt, args.max_tokens, args.ignore_eos)

    print("==================== RUN CONFIG ====================")
    if args.label:
        print(f"model label    : {args.label}")
    print(f"image source   : {args.images}")
    print(f"#images        : {len(image_paths)}  ({'DIRECTORY - cold prefill' if len(image_paths) > 1 else 'single file - prefix cache may warm'})")
    print(f"requests (n)   : {args.n}   warmup: {args.warmup}")
    print(f"max_tokens     : {args.max_tokens}")
    print(f"decode mode    : {'FIXED (ignore_eos, min_tokens=%d)' % args.max_tokens if args.ignore_eos else 'NATURAL (may EOS early -> gen/e2e NOT comparable)'}")
    print("harness        : single-client, batch-1, sequential (no-load latency)")
    print("====================================================")

    print(f"warmup ({args.warmup}) ...")
    for i in range(args.warmup):
        one_request(args.endpoint, payload_for(i))

    ttfts, e2es, gens, toks = [], [], [], []
    print(f"measuring {args.n} sequential streamed requests ...")
    for i in range(args.n):
        ttft, e2e, ntok = one_request(args.endpoint, payload_for(i))
        if ttft is None:
            print(f"  req {i}: empty response, skipped")
            continue
        ttfts.append(ttft)
        e2es.append(e2e)
        gens.append(e2e - ttft)
        toks.append(ntok)

    print("\n==================== LATENCY REPORT ====================")
    if args.label:
        print(f"model                 : {args.label}")
    summ("TTFT", ttfts)
    summ("e2e latency", e2es)
    summ("generation", gens)
    print("-------------------------------------------------------")
    avg_tok = st.mean(toks) if toks else 0
    tok_lo, tok_hi = (min(toks), max(toks)) if toks else (0, 0)
    itls = [g / (t - 1) for g, t in zip(gens, toks) if t > 1]
    if itls:
        itl_mean = st.mean(itls)
        itl_std = st.stdev(itls) if len(itls) > 1 else 0.0
        print(f"avg completion tokens : {avg_tok:6.1f}   (min {tok_lo}, max {tok_hi})")
        print(f"ITL / TPOT            : {itl_mean*1000:6.1f} +/- {itl_std*1000:.1f} ms/token")
        print(f"per-user decode tput  : {1/itl_mean:6.1f} tok/s   (= 1/ITL; NOT system TPS)")
    print("=======================================================")
    print("ITL/TPOT per AIPerf: (e2e - TTFT)/(N-1). e2e = TTFT + generation.")
    if not args.ignore_eos and tok_hi != tok_lo:
        print("WARNING: variable decode length -> generation/e2e NOT comparable "
              "across models. Re-run with --ignore-eos.")


if __name__ == "__main__":
    main()
