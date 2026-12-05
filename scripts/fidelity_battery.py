#!/usr/bin/env python3
"""Fidelity battery for oxide-infer at temperature=0.

Sends a fixed battery of prompts to a running server and records outputs, or
compares two recorded runs by byte-level prefix agreement.

usage: fidelity_battery.py <port> <out.json>
       fidelity_battery.py compare <a.json> <b.json>
"""
import json, sys, urllib.request

URL = "http://127.0.0.1:{port}/v1/chat/completions"
PROMPTS = [
    ("france",      "What is the capital of France?"),
    ("japan",       "What is the capital of Japan?"),
    ("arithmetic",  "What is 17 * 23? Show your reasoning."),
    ("squares",     "List the squares of the numbers from 1 to 15, one per line."),
    ("fizzbuzz",    "Write a Python function that prints FizzBuzz for 1 to 20."),
    ("translation", "Translate 'The quick brown fox jumps over the lazy dog' into French."),
    ("json_out",    "Return a JSON object with keys 'city' and 'country' for Tokyo. Output only the JSON."),
    ("riddle",      "I speak without a mouth and hear without ears. What am I?"),
    ("history",     "Write two sentences about the fall of the Western Roman Empire."),
    ("science",     "Explain in one sentence why the sky is blue."),
    ("code2",       "Write a Rust function that checks if a string is a palindrome."),
    ("poem",        "Write a haiku about the ocean."),
    ("instr",       "List exactly three colors, separated by commas, and nothing else."),
    ("compare",     "Compare TCP and UDP in two sentences."),
]

def run(port, prompt, max_tokens=160):
    body = {"model": "lfm3", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(URL.format(port=port), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]

def compare(a_path, b_path):
    a = json.load(open(a_path))
    b = json.load(open(b_path))
    ident = 0
    for name in a:
        x, y = a[name], b[name]
        i = 0
        while i < min(len(x), len(y)) and x[i] == y[i]:
            i += 1
        same = x == y
        ident += same
        print(f"{name:12} prefix={i:4} identical={'YES' if same else 'no'}")
    print(f"\nbyte-identical: {ident}/{len(a)}")

if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        port, path = int(sys.argv[1]), sys.argv[2]
        out = {}
        for name, prompt in PROMPTS:
            out[name] = run(port, prompt)
            print(f"done {name}", flush=True)
        json.dump(out, open(path, "w"), indent=1)
