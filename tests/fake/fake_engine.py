#!/usr/bin/env python3
"""Stand-in for `dankattn <pack> serve <cap>` speaking the front end's stdin/stdout protocol, for testing
the front ends' error handling without a GPU. Behaviour by request:
  prompt + 8 > cap        -> refused like the engine: "prompt of N tokens exceeds the context capacity of CAP"
  start_group flag        -> refused: "group 1: 1 of 2 members arrived"
  max_tokens == 7         -> two tokens, then an error record (engine failure mid-stream)
  max_tokens == 9         -> one token, then the process exits (engine crash: the front end restarts it
                             and resumes the request with max_new 8 and the token appended to the prompt)
  max_tokens == 11 / 10   -> one token, then exit; the resumed request (max_new 10) exits again (a request
                             that crashes the engine every time: it must fail, not loop)
  prompt ends with TOKENS[0] (a resumed request) -> the rest of TOKENS, so a crash + resume streams the
                             same text as an uninterrupted request
  max_tokens == 3         -> three tokens, END with the length flag (reply cut at the capacity)
  otherwise               -> three tokens, then the END stats record
$FAKE_REPLIES (a JSON file: list of token-id lists): request k (from 0) replies with list k mod len
instead of the three tokens; END carries the length flag when the list is longer than max_tokens.
Sends the ready record first, as the engine does after its warm-up."""
import os, struct, sys

cap = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("HY4_CAP", "4096"))  # Qwen engine: argv; hy4: env
inp, out = sys.stdin.buffer, sys.stdout.buffer
TOKENS = [9707, 11, 1879]  # any ids; the front end only decodes them
REPLIES = None
if os.environ.get("FAKE_REPLIES"):
    import json
    with open(os.environ["FAKE_REPLIES"]) as f:
        REPLIES = json.load(f)
n_req = 0


def rd(fmt):
    n = struct.calcsize(fmt)
    b = inp.read(n)
    if len(b) < n:
        sys.exit(0)
    return struct.unpack(fmt, b)


def tok(rid, t):
    out.write(struct.pack("<II", rid, t))


def err(rid, msg):
    m = msg.encode()
    out.write(struct.pack("<III", rid, 0xFFFFFFFE, len(m)) + m)
    out.flush()


out.write(struct.pack("<II", 0, 0xFFFFFFFD))
out.flush()
while True:
    (magic,) = rd("<I")
    if magic == 0x5843504F:  # OPCX cancel
        rd("<I")
        continue
    if magic in (0x4B4D504F, 0x424D504F, 0x4646504F):  # OPMK or OPMB mask / OPFF fast-forward
        _, mn = rd("<II")
        if mn:
            rd(f"<{mn}I")
        continue
    if magic == 0x4D53504F:  # OPSM speculative masks
        _, nm = rd("<II")
        for _ in range(nm):
            (ml,) = rd("<I")
            if ml:
                rd(f"<{ml}I")
        continue
    rid, n = rd("<II")
    ids = rd(f"<{n}I") if n else ()
    max_new, flags, ns = rd("<III")
    stops = rd(f"<{ns}I") if ns else ()
    rd("<ffIQ")
    if flags & 2:
        g0, g1, g2 = rd("<III")
        if os.environ.get("FAKE_PARSE_FPR") and (g2 & 0xF) == 2:
            for _ in range(g0):
                (sl,) = rd("<I")
                if sl:
                    rd(f"<{sl}I")
    if flags & 4:
        _, _, nf = rd("<III")
        if nf:
            rd(f"<{nf}I")
    if flags & 16:
        rd("<f")
    if flags & 32:
        (n_imgs,) = rd("<I")
        for _ in range(n_imgs):
            t_im, h_im, w_im, _ = rd("<IIII")
            rd("<Q")
            npix = t_im * h_im * w_im * 768
            if npix:
                b = inp.read(npix * 2)
                if len(b) < npix * 2:
                    sys.exit(0)
    if flags & 128:
        rd("<I")
    if flags & 256:
        _, _, _, n_bias = rd("<fffI")
        for _ in range(n_bias):
            rd("<If")
    if flags & 512:
        (n_pred,) = rd("<I")
        if n_pred:
            rd(f"<{n_pred}I")
    if n + 8 > cap:
        err(rid, f"prompt of {n} tokens exceeds the context capacity of {cap}")
    elif flags & 2:
        err(rid, "group 1: 1 of 2 members arrived")
    elif max_new == 9 or max_new == 11:
        tok(rid, TOKENS[0]); out.flush()
        sys.exit(3)
    elif max_new == 10:
        sys.exit(3)
    elif max_new == 7:
        tok(rid, TOKENS[0]); tok(rid, TOKENS[1]); out.flush()
        err(rid, "engine exited")
    elif REPLIES:
        toks = REPLIES[n_req % len(REPLIES)]
        n_req += 1
        cut = len(toks) > max_new
        toks = toks[:max_new]
        for t in toks:
            tok(rid, t)
        # Qwen emits the final stop token but doesn't charge it as generation.
        generated = len(toks) - int(bool(toks) and toks[-1] in stops)
        out.write(struct.pack("<II6I2f", rid, 0xFFFFFFFF, 0, n, generated, 1, 0, 1 if cut else 0, 1.0, 2.0))
        out.flush()
    else:
        toks = TOKENS[1:] if n and ids[-1] == TOKENS[0] else TOKENS
        for t in toks:
            tok(rid, t)
        out.write(struct.pack("<II6I2f", rid, 0xFFFFFFFF, 0, n, len(toks), 1, 0, 1 if max_new == 3 else 0, 1.0, 2.0))
        out.flush()
