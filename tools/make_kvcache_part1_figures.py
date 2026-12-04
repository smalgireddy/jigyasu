"""
Makes the figures for blogging/kvcache/part-1-why-kv-cache.
Every number in the pictures is computed here, so pictures and text agree.
Font: Source Sans 3 (SIL Open Font License), in tools/fonts/.

Run from the repo root:   python tools/make_kvcache_part1_figures.py
Needs: numpy, matplotlib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "blogging" / "kvcache" / "part-1-why-kv-cache" / "images"
OUT.mkdir(parents=True, exist_ok=True)

for f in (HERE / "fonts").glob("*.ttf"):
    fm.fontManager.addfont(str(f))

FONT = "Source Sans 3"
INK = "#2b2b2b"
BLUE = "#1f5fae"     # query
RED = "#c0392b"      # key
GREEN = "#2e7d32"    # value / new work
ORANGE = "#d9822b"   # repeated work
GREY = "#9a9a9a"
PAPER = "#ffffff"

rng = np.random.default_rng(11)
WOBBLE = 0.0          # 0 = straight lines


# ----------------------------------------------------------------------------
# The numbers (one place, so figures and post cannot disagree)
# ----------------------------------------------------------------------------
TOKENS = ["I", "love", "cats"]
NEXT = "and"
X = np.array([[1, 2], [2, 1], [1, 1]])        # made-up token vectors
X4 = np.array([2, 2])
WQ = np.array([[1, 1], [1, 0]])
WK = np.array([[1, 0], [1, 1]])
WV = np.array([[1, 1], [0, 1]])
Q, K, V = X @ WQ, X @ WK, X @ WV
q4, k4, v4 = X4 @ WQ, X4 @ WK, X4 @ WV

D_K = 2                                         # numbers in one key
q3 = Q[2]
S_ALL = Q @ K.T                                 # scores for every word against every word
scores = S_ALL[2]                               # last row: "cats" against I, love, cats
scaled = scores / np.sqrt(D_K)                  # divide by sqrt(d_k)
w = np.exp(scaled) / np.exp(scaled).sum()       # softmax -> attention weights
mix = w @ V                                     # attention output

# A100 80GB (SXM) from NVIDIA's datasheet
BW = 2039e9           # bytes per second, HBM2e
FLOPS = 312e12        # FP16 tensor core, dense (no sparsity)
RATIO = FLOPS / BW    # math operations per byte read

# An 8 billion parameter model in 16-bit numbers (like Llama 3 8B)
PARAMS = 8e9
W_BYTES = 2 * PARAMS                      # 2 bytes per weight
T_READ = W_BYTES / BW                     # seconds to read all weights once
T_MATH_TOK = 2 * PARAMS / FLOPS           # seconds of math per token (2 ops per weight)
CROSS = T_READ / T_MATH_TOK               # tokens where math time = memory time
# Llama 3 8B (Llama 3 paper): 32 layers, 8 key-value heads, 4096 / 32 heads = 128 numbers per head
LAYERS, KV_HEADS, HEAD_DIM, BYTES = 32, 8, 128, 2
BOX_NUMBERS = KV_HEADS * HEAD_DIM                    # numbers in one k (or one v) of one layer
BOX_BYTES = BOX_NUMBERS * BYTES                      # 2048 bytes = 2 KiB
KV_PER_TOKEN = 2 * LAYERS * BOX_BYTES                # k and v, every layer: 131,072 bytes = 128 KiB

# One A100 80GB, vLLM with the memory limit set to 0.9 (example value)
GPU_GB, LIMIT = 80, 0.9
WEIGHTS_GB = W_BYTES / 1e9                           # 16 GB
CACHE_MAX_GB = GPU_GB * LIMIT - WEIGHTS_GB           # 56 GB, working memory comes out of this
UNUSED_GB = GPU_GB * (1 - LIMIT)                     # 8 GB
CHAT_WORDS = 4000
CHAT_GB = CHAT_WORDS * KV_PER_TOKEN / 1e9            # 0.52 GB
CHATS_MAX = CACHE_MAX_GB / CHAT_GB                   # about 107


def t_no_cache(n):
    return max(n * T_MATH_TOK, T_READ)


def t_cache(n):
    return (W_BYTES + n * KV_PER_TOKEN) / BW


# CPU side
DDR4_3200_CHANNEL = 25.6e9
SERVER_RAM = 8 * DDR4_3200_CHANNEL        # 204.8 GB/s, 8 channels (AMD EPYC)
DESKTOP_RAM = 2 * DDR4_3200_CHANNEL       # 51.2 GB/s, 2 channels
PCIE4_X16_ONE_WAY = 16e9 * 16 * (128 / 130) / 8   # about 31.5 GB/s

if __name__ == "__main__":
    print("q,k,v:\n", Q, "\n", K, "\n", V)
    print("x4:", X4, "q4,k4,v4:", q4, k4, v4)
    print("Q K^T\n", S_ALL, "\nscaled", scaled.round(2), "weights", w.round(3), "output", mix.round(3))
    print(f"ratio {RATIO:.1f} ops/byte; read {T_READ*1e3:.2f} ms; math/token {T_MATH_TOK*1e6:.1f} us; crossover {CROSS:.0f}")
    print("KV per token", KV_PER_TOKEN, "bytes =", KV_PER_TOKEN // 1024, "KiB; box", BOX_NUMBERS, "numbers", BOX_BYTES, "bytes")
    print(f"weights {WEIGHTS_GB:.0f} GB, cache at most {CACHE_MAX_GB:.0f} GB, unused {UNUSED_GB:.0f} GB, "
          f"one {CHAT_WORDS}-word chat {CHAT_GB:.3f} GB, chats at most {CHATS_MAX:.1f}, "
          f"words at most {CACHE_MAX_GB*1e9/KV_PER_TOKEN:,.0f}")
    for n in (100, 153, 1000, 4000, 8000):
        print(n, f"no cache {t_no_cache(n)*1e3:.1f} ms, cache {t_cache(n)*1e3:.2f} ms, "
                 f"x{t_no_cache(n)/t_cache(n):.1f}, cache size {n*KV_PER_TOKEN/1e9:.2f} GB, "
                 f"pcie read {n*KV_PER_TOKEN/PCIE4_X16_ONE_WAY*1e3:.1f} ms, hbm read {n*KV_PER_TOKEN/BW*1e3:.2f} ms")
    print("speeds GB/s", BW/1e9, SERVER_RAM/1e9, DESKTOP_RAM/1e9, PCIE4_X16_ONE_WAY/1e9)
    for n in (10, 100, 1000, 4000):
        print(n, n * (n + 1) // 2, n)


# ----------------------------------------------------------------------------
# Little drawing helpers
# ----------------------------------------------------------------------------
def canvas(w, h):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor(PAPER)
    return fig, ax


def _wobble(n, amp):
    noise = rng.normal(0, amp, n)
    noise = np.convolve(noise, [0.25, 0.5, 0.25], mode="same")
    return noise * np.sin(np.linspace(0, np.pi, n))      # no wobble at the ends


def line(ax, p0, p1, color=INK, lw=2.2, amp=1.1, z=3):
    (x0, y0), (x1, y1) = p0, p1
    length = float(np.hypot(x1 - x0, y1 - y0))
    n = max(6, int(length / 7))
    t = np.linspace(0, 1, n)
    xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
    if length > 0 and WOBBLE > 0:
        nx, ny = -(y1 - y0) / length, (x1 - x0) / length
        o = _wobble(n, amp * WOBBLE)
        xs, ys = xs + nx * o, ys + ny * o
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=z)


def rect(ax, x, y, w, h, color=INK, lw=2.2, fill=None, alpha=0.25):
    if fill:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec="none", alpha=alpha, zorder=1))
    line(ax, (x, y), (x + w, y), color, lw)
    line(ax, (x + w, y), (x + w, y + h), color, lw)
    line(ax, (x + w, y + h), (x, y + h), color, lw)
    line(ax, (x, y + h), (x, y), color, lw)


def arrow(ax, p0, p1, color=INK, lw=2.4, head=14):
    line(ax, p0, p1, color, lw)
    (x0, y0), (x1, y1) = p0, p1
    a = np.arctan2(y1 - y0, x1 - x0)
    for d in (+0.5, -0.5):
        line(ax, (x1, y1), (x1 - head * np.cos(a + d), y1 - head * np.sin(a + d)), color, lw, amp=0.3)


def text(ax, x, y, s, size=24, color=INK, ha="center", va="center", bold=False, **kw):
    ax.text(x, y, s, fontsize=size * 0.72, color=color, ha=ha, va=va, family=FONT,
            fontweight="bold" if bold else "normal", zorder=5, **kw)


def vec(ax, x, y, values, size=28, color=INK, cell=40):
    """A row vector [a b] drawn with brackets. x is the left edge, y the middle. Returns right edge."""
    n = len(values)
    width = n * cell + 14
    h = 38
    for sx, d in ((x, 1), (x + width, -1)):
        line(ax, (sx, y - h / 2), (sx, y + h / 2), color, 2.0, amp=0.4)
        line(ax, (sx, y + h / 2), (sx + d * 8, y + h / 2), color, 2.0, amp=0.2)
        line(ax, (sx, y - h / 2), (sx + d * 8, y - h / 2), color, 2.0, amp=0.2)
    for i, v in enumerate(values):
        text(ax, x + 7 + cell * (i + 0.5), y, v if isinstance(v, str) else f"{v:g}", size, color)
    return x + width


def mat(ax, x, y, M, size=28, color=INK, cell_w=40, cell_h=40):
    """A matrix with brackets. x left edge, y middle. Returns right edge."""
    r, c = M.shape
    width = c * cell_w + 14
    h = r * cell_h + 8
    for sx, d in ((x, 1), (x + width, -1)):
        line(ax, (sx, y - h / 2), (sx, y + h / 2), color, 2.0, amp=0.4)
        line(ax, (sx, y + h / 2), (sx + d * 8, y + h / 2), color, 2.0, amp=0.2)
        line(ax, (sx, y - h / 2), (sx + d * 8, y - h / 2), color, 2.0, amp=0.2)
    for i in range(r):
        for j in range(c):
            text(ax, x + 7 + cell_w * (j + 0.5), y + (r / 2 - i - 0.5) * cell_h, f"{M[i, j]:g}", size, color)
    return x + width


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor=PAPER)
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------------
# Figure: sentence -> tokens -> token ids -> embeddings
# ----------------------------------------------------------------------------
def fig_embeddings():
    fig, ax = canvas(1000, 440)
    ids = [40, 3021, 11875]                       # made up
    ys = [265, 190, 115]
    cols = {"sentence": 95, "tokens": 330, "ids": 575, "emb": 840}
    heads = [("sentence", "sentence"), ("tokens", "tokens"), ("ids", "token ids"), ("emb", "embeddings")]
    for k, label in heads:
        text(ax, cols[k], 405, label, 26, bold=True)
    # sentence box
    rect(ax, 25, 165, 140, 50, INK, 1.8)
    text(ax, 95, 190, "I love cats", 26)
    arrow(ax, (170, 190), (255, 190))
    text(ax, 212, 218, "split", 19, GREY)
    for y, name, tid, row in zip(ys, TOKENS, ids, X):
        rect(ax, 265, y - 24, 130, 48, BLUE, 1.8, fill=BLUE, alpha=0.15)
        text(ax, 330, y, name, 26, BLUE)
        arrow(ax, (402, y), (520, y))
        rect(ax, 525, y - 24, 100, 48, GREEN, 1.8, fill=GREEN, alpha=0.15)
        text(ax, 575, y, str(tid), 26, GREEN)
        arrow(ax, (632, y), (770, y))
        vec(ax, 780, y, [f"{v:g}" for v in row], 28, INK, 44)
    text(ax, 460, 335, "look up in the\nvocabulary", 19, GREY)
    text(ax, 700, 335, "look up in the\nembedding table", 19, GREY)
    line(ax, (30, 62), (970, 62), GREY, 1.4)
    text(ax, 30, 30, "ids and embedding numbers are made up here. A real embedding has thousands of numbers.", 21, GREY, ha="left")
    save(fig, "fig-embeddings.png")


# ----------------------------------------------------------------------------
# Figure: what a layer is
# ----------------------------------------------------------------------------
def fig_layers():
    fig, ax = canvas(1000, 500)
    yb = 400
    rect(ax, 15, yb - 30, 130, 60, INK, 1.8)
    text(ax, 80, yb + 10, "embeddings", 19)
    text(ax, 80, yb - 14, "I · love · cats", 16, GREY)
    xs = [190, 330, 470]
    names = ["layer 1", "layer 2", "layer 3"]
    arrow(ax, (147, yb), (186, yb), INK, 1.8)
    for x, n in zip(xs, names):
        rect(ax, x, yb - 30, 100, 60, BLUE, 1.8, fill=BLUE, alpha=0.15)
        text(ax, x + 50, yb, n, 20, BLUE, bold=True)
        arrow(ax, (x + 102, yb), (x + 136, yb), INK, 1.8)
    text(ax, 625, yb, "...", 28, GREY)
    arrow(ax, (650, yb), (684, yb), INK, 1.8)
    rect(ax, 688, yb - 30, 110, 60, BLUE, 1.8, fill=BLUE, alpha=0.15)
    text(ax, 743, yb, f"layer {LAYERS}", 20, BLUE, bold=True)
    arrow(ax, (800, yb), (838, yb), INK, 1.8)
    rect(ax, 842, yb - 30, 140, 60, GREEN, 1.8, fill=GREEN, alpha=0.15)
    text(ax, 912, yb + 10, "guess the", 18, GREEN, bold=True)
    text(ax, 912, yb - 14, "next word", 18, GREEN, bold=True)
    text(ax, 30, 470, f"Llama 3 8B: {LAYERS} layers, one after the other. Same shape, each with its own weights.", 21, ha="left", bold=True)
    # zoom into layer 2
    line(ax, (330, yb - 32), (90, 262), GREY, 1.2)
    line(ax, (430, yb - 32), (910, 262), GREY, 1.2)
    rect(ax, 60, 70, 880, 190, BLUE, 1.8, fill=BLUE, alpha=0.05)
    text(ax, 80, 236, "inside one layer", 20, BLUE, ha="left", bold=True)
    rect(ax, 90, 95, 380, 115, ORANGE, 1.8, fill=ORANGE, alpha=0.12)
    text(ax, 280, 183, "1. attention", 21, "#a85d12", bold=True)
    text(ax, 280, 152, "the words look at each other", 18)
    text(ax, 280, 124, "uses q, k, v  (W_Q, W_K, W_V)", 18, GREY)
    arrow(ax, (474, 152), (526, 152), INK, 1.8)
    rect(ax, 530, 95, 380, 115, GREEN, 1.8, fill=GREEN, alpha=0.10)
    text(ax, 720, 183, "2. feed-forward", 21, GREEN, bold=True)
    text(ax, 720, 152, "each word thinks on its own", 18)
    text(ax, 720, 124, "(not about q, k, v)", 18, GREY)
    text(ax, 30, 30, "every word goes in as a list of numbers and comes out as a new list of the same size", 18, GREY, ha="left")
    save(fig, "fig-layers.png")


# ----------------------------------------------------------------------------
# Figure 1: the loop. One token at a time.
# ----------------------------------------------------------------------------
def fig_loop():
    fig, ax = canvas(1000, 400)
    rows = [(300, "I love cats", "and"), (110, "I love cats and", "dogs")]
    for y, left, right in rows:
        text(ax, 40, y, left, 34, ha="left")
        x0 = 40 + 21 * len(left) + 40
        rect(ax, x0, y - 38, 150, 76, BLUE, fill=BLUE)
        text(ax, x0 + 75, y, "LLM", 34, BLUE, bold=True)
        arrow(ax, (x0 - 30, y), (x0 - 2, y))
        arrow(ax, (x0 + 152, y), (x0 + 205, y))
        text(ax, x0 + 225, y, right, 38, GREEN, ha="left", bold=True)
    text(ax, 40, 372, "step 1", 24, GREY, ha="left")
    text(ax, 40, 182, "step 2: the new word is added to the text, and we go again", 24, GREY, ha="left")
    save(fig, "fig1-loop.png")


# ----------------------------------------------------------------------------
# Figure 2: from a token vector to q, k, v
# ----------------------------------------------------------------------------
def fig_qkv():
    fig, ax = canvas(780, 640)
    text(ax, 30, 605, 'token 1 is "I". Its numbers (made up) are [1 2]', 30, ha="left", bold=True)
    specs = [("q", "W_Q", WQ, Q[0], BLUE, 490), ("k", "W_K", WK, K[0], RED, 320), ("v", "W_V", WV, V[0], GREEN, 150)]
    for name, wname, W, res, col, y in specs:
        text(ax, 30, y, name + " =", 34, col, ha="left", bold=True)
        r = vec(ax, 105, y, X[0])
        text(ax, r + 28, y, "×", 32)
        text(ax, r + 55 + 47, y + 64, wname, 22, col)
        r = mat(ax, r + 55, y, W)
        text(ax, r + 28, y, "=", 32)
        vec(ax, r + 55, y, res, color=col)
        parts = []
        for j in range(2):
            parts.append(" + ".join(f"{X[0][i]}×{W[i, j]}" for i in range(2)) + f" = {res[j]}")
        text(ax, 105, y - 64, "      and      ".join(parts), 24, GREY, ha="left")
    save(fig, "fig2-qkv.png")


# ----------------------------------------------------------------------------
# Figure 3a: scores = Q x K^T (all words at once, with the mask)
# ----------------------------------------------------------------------------
def kt_label(ax, x, y, size=30, color=INK):
    text(ax, x + 10, y, "Kᵀ", size, color, bold=True)


def fig_scores():
    fig, ax = canvas(1000, 830)
    cw, chh, scw = 50, 52, 66
    y = 590
    qx = 150

    def bracket(sx, yy):
        width, h = 3 * scw + 14, 3 * chh + 8
        for sx_, d in ((sx, 1), (sx + width, -1)):
            line(ax, (sx_, yy - h / 2), (sx_, yy + h / 2), INK, 2.0, amp=0.4)
            line(ax, (sx_, yy + h / 2), (sx_ + d * 8, yy + h / 2), INK, 2.0, amp=0.2)
            line(ax, (sx_, yy - h / 2), (sx_ + d * 8, yy - h / 2), INK, 2.0, amp=0.2)
        return width

    def row_names(yy):
        for i, name in enumerate(TOKENS):
            text(ax, 40, yy + (1 - i) * chh, name, 24, GREY, ha="left")

    # ---- step 1: Q x K^T, every score
    row_names(y)
    text(ax, 30, 765, "step 1:  Q × Kᵀ  gives a score for every pair of words", 25, ha="left", bold=True)
    text(ax, qx + 57, y + 100, "Q", 30, BLUE, bold=True)
    r = mat(ax, qx, y, Q, 28, BLUE, cw, chh)
    text(ax, r + 26, y, "×", 32)
    kx = r + 52
    kt_label(ax, kx + 82, y + 100, 30, RED)
    for j, name in enumerate(TOKENS):
        text(ax, kx + 7 + cw * (j + 0.5), y + 78, name, 20, GREY)
    r = mat(ax, kx, y, K.T, 28, RED, cw, chh)
    text(ax, r + 26, y, "=", 32)
    sx = r + 52
    text(ax, sx + 100, y + 100, "all scores", 30, INK, bold=True)
    bracket(sx, y)
    for i in range(3):
        for j in range(3):
            text(ax, sx + 7 + scw * (j + 0.5), y + (1 - i) * chh, str(S_ALL[i, j]), 28, INK)
    text(ax, sx + 3 * scw + 40, y, "includes scores like\n\"love\" looking at \"cats\",\na word that comes later", 19, GREY, ha="left")

    # ---- step 2: the mask
    y2 = 300
    text(ax, 30, 458, "step 2:  the mask. A word cannot look at later words, so those scores become −∞", 25, ha="left", bold=True)
    row_names(y2)
    text(ax, sx + 100, y2 + 100, "masked scores", 30, INK, bold=True)
    bracket(sx, y2)
    ax.add_patch(plt.Rectangle((sx - 6, y2 - chh - 27), 3 * scw + 26, 54, fc=GREEN, ec="none", alpha=0.18, zorder=1))
    for i in range(3):
        for j in range(3):
            cx, cy = sx + 7 + scw * (j + 0.5), y2 + (1 - i) * chh
            if j > i:
                text(ax, cx, cy, "−∞", 26, RED)
            else:
                text(ax, cx, cy, str(S_ALL[i, j]), 28, GREEN if i == 2 else INK, bold=(i == 2))
    text(ax, 150, y2 + 20, "same matrix,\nthe cells above\nthe diagonal\nare blocked", 21, GREY, ha="left")
    text(ax, sx + 3 * scw + 40, y2 - chh, "the last row is the one\nwe need to guess the\nnext word", 21, GREEN, ha="left")
    text(ax, 30, 192, "softmax (next step) turns −∞ into a weight of 0, so a blocked word gets no attention at all", 22, GREY, ha="left")

    line(ax, (30, 152), (970, 152), GREY, 1.6)
    text(ax, 30, 110, f'one score, for example:  the query of "cats" [{Q[2][0]} {Q[2][1]}]  with the key of "I" [{K[0][0]} {K[0][1]}]', 25, ha="left")
    text(ax, 30, 65, f"{Q[2][0]}×{K[0][0]} + {Q[2][1]}×{K[0][1]} = {S_ALL[2][0]}      (this is the first number in the last row)", 25, ha="left")
    save(fig, "fig3-scores.png")


# ----------------------------------------------------------------------------
# Figure 3b: scale, softmax, then mix the values
# ----------------------------------------------------------------------------
def fig_attention():
    fig, ax = canvas(1000, 690)
    text(ax, 30, 655, 'the last row, for the word "cats"', 30, ha="left", bold=True)
    # step 1
    y = 575
    text(ax, 30, y + 48, "a: scale", 24, GREY, ha="left")
    r = vec(ax, 30, y, scores, 30, INK, 44)
    text(ax, r + 30, y, "÷ √2  =", 30, ha="left")
    vec(ax, r + 250, y, [f"{v:.2f}" for v in scaled], 30, INK, 90)
    text(ax, 30, y - 50, "√2, because a key has 2 numbers (d_k = 2)", 21, GREY, ha="left")
    # step 2
    y = 410
    text(ax, 30, y + 62, "b: softmax", 24, GREY, ha="left")
    text(ax, 30, y, "softmax", 30, ha="left")
    r = vec(ax, 150, y, [f"{v:.2f}" for v in scaled], 30, INK, 90)
    text(ax, r + 34, y, "=", 30)
    vec(ax, r + 66, y, [f"{v:.3f}" for v in w], 30, GREEN, 100)
    text(ax, r + 66 + 157, y - 52, "attention weights", 23, GREEN, bold=True)
    text(ax, r + 66 + 157, y - 82, "(they add up to 1)", 20, GREY)
    e = np.exp(scaled)
    text(ax, 30, y - 52, f"e^{scaled[0]:.3f} = {e[0]:.0f},  e^{scaled[1]:.3f} = {e[1]:.0f},  e^{scaled[2]:.3f} = {e[2]:.0f}.", 21, GREY, ha="left")
    text(ax, 30, y - 80, f"Divide each by their sum, {e.sum():.1f}.", 21, GREY, ha="left")
    # step 3
    y = 220
    text(ax, 30, y + 62, "c: mix the values", 24, GREY, ha="left")
    text(ax, 30, y, f"{w[0]:.3f}×[{V[0][0]} {V[0][1]}] + {w[1]:.3f}×[{V[1][0]} {V[1][1]}] + {w[2]:.3f}×[{V[2][0]} {V[2][1]}]  =", 27, ha="left")
    vec(ax, 700, y, [f"{v:.3f}" for v in mix], 30, GREEN, 112)
    text(ax, 700 + 118, y - 52, "attention output", 23, GREEN, bold=True)
    text(ax, 700 + 118, y - 82, 'for "cats"', 20, GREY)
    text(ax, 30, 70, "weights × V: each value is multiplied by its weight, then they are added", 22, GREY, ha="left")
    save(fig, "fig3-attention.png")


# ----------------------------------------------------------------------------
# Figure 4: the same numbers again
# ----------------------------------------------------------------------------
def fig_same_again():
    fig, ax = canvas(1000, 560)

    def panel(x, title, new_label, rows, tag):
        rect(ax, x, 40, 450, 440, INK, 2.0)
        text(ax, x + 225, 505, title, 28, bold=True)
        for i, (name, kk, vv, kind) in enumerate(rows):
            y = 410 - i * 92
            col = ORANGE if kind == "again" else GREEN
            rect(ax, x + 14, y - 40, 422, 80, col, 1.8, fill=col, alpha=0.14)
            text(ax, x + 70, y, f'"{name}"', 26, ha="center")
            text(ax, x + 135, y, "k =", 24, RED, ha="left")
            vec(ax, x + 175, y, kk, 26, RED, 32)
            text(ax, x + 275, y, "v =", 24, GREEN, ha="left")
            vec(ax, x + 315, y, vv, 26, GREEN, 32)
            if kind == "again":
                text(ax, x + 428, y + 31, tag, 19, "#a85d12", ha="right")
            elif kind == "new":
                text(ax, x + 428, y + 31, new_label, 19, GREEN, ha="right")

    rows3 = [(TOKENS[i], K[i], V[i], "new") for i in range(3)]
    panel(25, '1st guess: text is "I love cats"', "computed", rows3, "")
    text(ax, 250, 78, "3 pairs of k and v computed", 24, ha="center")
    rows4 = [(TOKENS[i], K[i], V[i], "again") for i in range(3)] + [(NEXT, k4, v4, "new")]
    panel(525, '2nd guess: text is "I love cats and"', "new", rows4, "same numbers again!")
    text(ax, 750, 78, "4 pairs computed, 3 are repeats", 24, "#a85d12", ha="center")
    arrow(ax, (480, 280), (520, 280), INK)
    save(fig, "fig4-same-again.png")


# ----------------------------------------------------------------------------
# Figure 5: the grid of work, no cache vs cache
# ----------------------------------------------------------------------------
def fig_grid():
    n = 6
    fig, ax = canvas(1000, 640)
    cell = 56
    top = 490

    def grid(x0, title, cached):
        gx = x0 + 60
        text(ax, gx + n * cell / 2, 600, title, 30, bold=True)
        text(ax, gx + n * cell / 2, 560, "token", 22, GREY)
        text(ax, x0 + 6, 520, "guess", 22, GREY, ha="left")
        for j in range(n):
            text(ax, gx + j * cell + cell / 2, 520, str(j + 1), 24, GREY)
        count = 0
        for i in range(n):
            y = top - (i + 1) * cell
            text(ax, x0 + 32, y + cell / 2, str(i + 1), 24, GREY)
            for j in range(n):
                if j > i:
                    continue
                x = gx + j * cell
                if j == i:
                    col, count = GREEN, count + 1
                elif cached:
                    col = GREY
                else:
                    col, count = ORANGE, count + 1
                rect(ax, x + 3, y + 3, cell - 6, cell - 6, col, 1.8, fill=col, alpha=0.35)
        text(ax, gx + n * cell / 2, 118, f"k and v computed {count} times", 28, bold=True)

    grid(250, "every guess starts from scratch", False)
    for x, (col, lab) in zip((250, 560), [(GREEN, "computed the first time"), (ORANGE, "computed again (wasted)")]):
        rect(ax, x, 40, 26, 26, col, 1.6, fill=col, alpha=0.4)
        text(ax, x + 38, 53, lab, 22, ha="left")
    save(fig, "fig5-grid.png")


# ----------------------------------------------------------------------------
# Figure: the road from the user to the math units, with the speeds on it
# ----------------------------------------------------------------------------
L2_MB, SMS, SM_KB = 40, 108, 192          # A100: L2 cache, number of SMs, fast memory per SM


def badge(ax, x, y, n, color=INK):
    ax.add_patch(plt.Circle((x, y), 15, fc=PAPER, ec=color, lw=2, zorder=6))
    ax.text(x, y, str(n), fontsize=15, color=color, ha="center", va="center", family=FONT, fontweight="bold", zorder=7)


def fig_data_path():
    fig, ax = canvas(1000, 560)
    text(ax, 30, 530, "One guess: from you to the math, and back", 28, ha="left", bold=True)
    yb = 330                                              # middle line of the boxes
    # you
    rect(ax, 10, yb - 40, 72, 80, INK, 1.8)
    text(ax, 46, yb, "you", 24)
    arrow(ax, (84, yb), (166, yb), INK, 2.0)
    text(ax, 125, yb + 24, "internet", 18, GREY, bold=True)
    # CPU side
    rect(ax, 168, yb - 95, 154, 190, ORANGE, 2.0, fill=ORANGE, alpha=0.10)
    text(ax, 245, yb + 70, "server CPU", 23, "#a85d12", bold=True)
    rect(ax, 180, yb + 5, 130, 42, ORANGE, 1.6)
    text(ax, 245, yb + 26, "CPU", 21)
    rect(ax, 180, yb - 62, 130, 52, ORANGE, 1.6)
    text(ax, 245, yb - 26, "CPU memory", 19)
    text(ax, 245, yb - 46, "(RAM)", 17, GREY)
    text(ax, 245, yb - 125, "text → token ids", 19, GREY)
    # PCIe
    arrow(ax, (324, yb), (436, yb), RED, 2.0)
    text(ax, 380, yb + 52, "PCIe road", 20, RED, bold=True)
    text(ax, 380, yb + 26, f"{PCIE4_X16_ONE_WAY/1e9:.0f} GB/s", 20, RED)
    # GPU
    rect(ax, 438, yb - 150, 547, 290, BLUE, 2.2, fill=BLUE, alpha=0.06)
    text(ax, 711, yb + 118, "A100 GPU", 25, BLUE, bold=True)
    rect(ax, 452, yb - 70, 134, 140, BLUE, 1.8, fill=BLUE, alpha=0.15)
    text(ax, 519, yb + 40, "GPU memory", 20, BLUE, bold=True)
    text(ax, 519, yb + 14, "(HBM) 80 GB", 18, BLUE)
    rect(ax, 461, yb - 60, 116, 54, GREEN, 1.6, fill=GREEN, alpha=0.25)
    text(ax, 519, yb - 22, "weights", 18, GREEN, bold=True)
    text(ax, 519, yb - 44, "16 GB", 18, GREEN, bold=True)
    arrow(ax, (588, yb), (702, yb), BLUE, 7.0, head=18)
    text(ax, 645, yb + 52, "memory", 20, BLUE, bold=True)
    text(ax, 645, yb + 27, "road", 20, BLUE, bold=True)
    text(ax, 645, yb - 26, f"{BW/1e9:,.0f} GB/s", 19, BLUE)
    rect(ax, 704, yb - 40, 82, 80, BLUE, 1.8)
    text(ax, 745, yb + 12, "L2 cache", 18)
    text(ax, 745, yb - 14, f"{L2_MB} MB", 18)
    arrow(ax, (788, yb), (816, yb), BLUE, 4.0, head=14)
    # SMs
    for r in range(4):
        for c in range(4):
            rect(ax, 820 + c * 36, yb + 38 - r * 30, 30, 24, GREEN, 1.3, fill=GREEN, alpha=0.30)
    text(ax, 892, yb + 88, f"{SMS} SMs", 21, INK, bold=True)
    text(ax, 892, yb - 84, "where the math", 18, GREY)
    text(ax, 892, yb - 106, f"happens: {FLOPS/1e12:.0f} TFLOPS", 18, GREY)
    text(ax, 892, yb - 128, f"{SM_KB} KB memory per SM", 17, GREY)
    # badges
    badge(ax, 125, yb - 30, 1)
    badge(ax, 380, yb - 30, 2)
    badge(ax, 645, yb - 64, 3)
    badge(ax, 826, yb + 88, 4)
    # notes
    line(ax, (30, 140), (970, 140), GREY, 1.2)
    notes = ["1  you → server, over the internet: the CPU turns your text into token ids (a few bytes)",
             "2  CPU → GPU, over the PCIe road: the token ids. The weights came this way once, at start",
             "3  GPU memory → SMs, over the memory road: all 16 GB of weights, for every guess",
             "4  the SMs do the math, and the new token goes back to you the same way"]
    for i, t in enumerate(notes):
        text(ax, 30, 110 - i * 28, t, 19, INK, ha="left")
    save(fig, "fig-data-path.png")


# ----------------------------------------------------------------------------
# Figure 6: memory speeds
# ----------------------------------------------------------------------------
def fig_memory():
    fig, ax = canvas(1000, 560)
    items = [
        ("GPU memory (HBM)\nover the memory road", BW, BLUE, "2,039 GB/s"),
        ("Server CPU memory\n8 channels DDR4-3200", SERVER_RAM, ORANGE, "205 GB/s"),
        ("Desktop CPU memory\n2 channels DDR4-3200", DESKTOP_RAM, ORANGE, "51 GB/s"),
        ("CPU memory → GPU\nover the PCIe road", PCIE4_X16_ONE_WAY, RED, "32 GB/s"),
    ]
    x0, maxw = 330, 330
    text(ax, 30, 520, "weights read from", 22, GREY, ha="left", bold=True)
    text(ax, x0, 520, "speed", 22, GREY, ha="left", bold=True)
    text(ax, 870, 520, "time to read 16 GB\n(Llama 3 8B weights)", 21, GREY, bold=True)
    for i, (lab, val, col, vlab) in enumerate(items):
        y = 420 - i * 100
        text(ax, 30, y, lab, 22, ha="left")
        bw = max(6, maxw * val / items[0][1])
        rect(ax, x0, y - 24, bw, 48, col, 2.0, fill=col, alpha=0.35)
        dark = col if col != ORANGE else "#a85d12"
        text(ax, x0 + bw + 14, y, vlab, 23, dark, ha="left", bold=True)
        t = W_BYTES / val
        text(ax, 870, y, f"{t*1e3:.2f} ms" if t < 0.01 else (f"{t*1e3:.0f} ms" if t < 1 else f"{t:.1f} s"), 26, dark, bold=True)
    text(ax, 30, 30, "speeds from the spec sheets. Real tests give a bit less.", 20, GREY, ha="left")
    save(fig, "fig6-memory-speeds.png")


# ----------------------------------------------------------------------------
# Figure: memory time against math time for one guess
# ----------------------------------------------------------------------------
def fig_mem_vs_math():
    fig, ax = canvas(1000, 600)
    text(ax, 30, 570, "One guess of Llama 3 8B on an A100", 28, ha="left", bold=True)
    # --- part 1: timeline
    x0, wfull = 250, 680
    text(ax, 30, 515, "time", 22, GREY, ha="left", bold=True)
    rows = [(455, "weights arrive\n(memory road)", T_READ, BLUE), (365, "SMs do the math", T_MATH_TOK, GREEN)]
    for y, lab, t, col in rows:
        text(ax, 30, y, lab, 21, ha="left")
        w = max(4, wfull * t / T_READ)
        rect(ax, x0, y - 24, w, 48, col, 2.0, fill=col, alpha=0.35)
    text(ax, x0 + wfull / 2, 455, f"{T_READ*1e3:.2f} ms", 24, BLUE, bold=True)
    # idle part on the math row
    ax.add_patch(plt.Rectangle((x0 + 8, 365 - 24), wfull - 8, 48, fc="none", ec=GREY, hatch="///", lw=0, alpha=0.5, zorder=1))
    rect(ax, x0 + 8, 341, wfull - 8, 48, GREY, 1.2)
    ax.text(x0 + wfull / 2, 365, f"idle, waiting for weights:  {(T_READ - T_MATH_TOK)*1e3:.2f} ms", fontsize=21 * 0.72,
            color=INK, ha="center", va="center", family=FONT, zorder=6,
            bbox=dict(fc=PAPER, ec="none", pad=4))
    text(ax, x0 + 14, 318, f"math: {T_MATH_TOK*1e3:.3f} ms", 20, GREEN, ha="left", bold=True)
    for t in (0, 2, 4, 6, 8):
        xx = x0 + wfull * (t / 1e3) / T_READ
        if xx <= x0 + wfull + 1:
            line(ax, (xx, 296), (xx, 288), GREY, 1.2)
            text(ax, xx, 274, f"{t} ms", 17, GREY)
    line(ax, (x0, 296), (x0 + wfull, 296), GREY, 1.2)
    # --- part 2: operations per byte
    line(ax, (30, 240), (970, 240), GREY, 1.2)
    text(ax, 30, 210, "math operations for every byte that arrives", 22, GREY, ha="left", bold=True)
    wmax = 600
    for y, lab, val, col in ((150, "one guess needs", 1, GREEN), (85, "the A100 could do", RATIO, BLUE)):
        text(ax, 30, y, lab, 21, ha="left")
        w = max(4, wmax * val / RATIO)
        rect(ax, x0, y - 22, w, 44, col, 2.0, fill=col, alpha=0.35)
        text(ax, x0 + w + 14, y, f"{val:.0f}", 24, col, ha="left", bold=True)
    text(ax, 30, 30, "1 = a multiply and an add (2 operations) for each 2-byte weight.   153 = 312 TFLOPS / 2,039 GB/s", 18, GREY, ha="left")
    save(fig, "fig-mem-vs-math.png")


# ----------------------------------------------------------------------------
# Figure 7: time for one step, with and without cache
# ----------------------------------------------------------------------------
def fig_step_time():
    W, H = 1000, 600
    fig, ax = canvas(W, H)
    px0, px1, py0, py1 = 120, 940, 90, 520
    xmax, ymax = 4000, 220

    def X_(n):
        return px0 + (px1 - px0) * n / xmax

    def Y_(ms):
        return py0 + (py1 - py0) * ms / ymax

    line(ax, (px0, py0), (px1, py0), INK, 2.4)
    line(ax, (px0, py0), (px0, py1 + 10), INK, 2.4)
    for n in range(0, 4001, 1000):
        line(ax, (X_(n), py0 - 6), (X_(n), py0 + 6), INK, 1.8, amp=0)
        text(ax, X_(n), py0 - 28, f"{n:,}", 22)
    for ms in range(0, 201, 50):
        line(ax, (px0 - 6, Y_(ms)), (px0 + 6, Y_(ms)), INK, 1.8, amp=0)
        text(ax, px0 - 14, Y_(ms), str(ms), 22, ha="right")
    text(ax, (px0 + px1) / 2, 28, "tokens in the text so far", 24)
    text(ax, 30, 560, "time for one step (ms)", 24, ha="left")

    ns = np.linspace(0, xmax, 90)
    for series, col in ((t_no_cache, ORANGE), (t_cache, GREEN)):
        ys = np.array([series(n) * 1e3 for n in ns]) + rng.normal(0, 0.0, len(ns))
        ax.plot(X_(ns), Y_(ys), color=col, lw=3.4, solid_capstyle="round", zorder=4)

    text(ax, X_(3150), Y_(t_no_cache(3150) * 1e3) - 36, "no cache", 28, "#a85d12", bold=True)
    text(ax, X_(2800), Y_(t_cache(2800) * 1e3) + 30, "with cache", 28, GREEN, bold=True)
    # crossover note
    cx = X_(CROSS)
    text(ax, 170, 468, f"up to about {CROSS:.0f} tokens, the math hides behind the\nmemory reads. After that, the math is the slow part.", 22, GREY, ha="left", va="center")
    arrow(ax, (215, 425), (cx + 4, Y_(T_READ * 1e3) + 16), GREY, 2.0, 12)
    # end labels
    text(ax, X_(4000) - 8, Y_(t_no_cache(4000) * 1e3) + 24, f"{t_no_cache(4000)*1e3:.0f} ms", 24, "#a85d12", ha="right")
    text(ax, X_(4000) - 8, Y_(t_cache(4000) * 1e3) + 24, f"{t_cache(4000)*1e3:.1f} ms", 24, GREEN, ha="right")
    save(fig, "fig7-step-time.png")


# ----------------------------------------------------------------------------
# Figure: what the cache keeps for ONE word in Llama 3 8B
# ----------------------------------------------------------------------------
def fig_word_cache():
    fig, ax = canvas(1000, 560)
    text(ax, 30, 525, 'What the cache keeps for one word ("cats") in Llama 3 8B', 28, ha="left", bold=True)
    rows = [("layer 1", 440), ("layer 2", 380), ("layer 3", 320), (None, 268), ("layer 32", 210)]
    for name, y in rows:
        if name is None:
            text(ax, 400, y, "...", 30, GREY)
            continue
        text(ax, 40, y, name, 24, GREY, ha="left")
        for x, label, col in ((175, "k", RED), (465, "v", GREEN)):
            rect(ax, x, y - 22, 270, 44, col, 1.8, fill=col, alpha=0.14)
            text(ax, x + 135, y, f"{label}: {BOX_NUMBERS:,} numbers", 24, col)
    text(ax, 770, 400, "each box:", 24, bold=True, ha="left")
    text(ax, 770, 362, f"{KV_HEADS} heads × {HEAD_DIM} numbers", 22, ha="left")
    text(ax, 770, 330, f"= {BOX_NUMBERS:,} numbers", 22, ha="left")
    text(ax, 770, 298, f"× {BYTES} bytes", 22, ha="left")
    text(ax, 770, 266, f"= {BOX_BYTES // 1024} KiB", 22, ha="left", bold=True)
    line(ax, (30, 150), (970, 150), GREY, 1.4)
    text(ax, 30, 108, f"{LAYERS} layers × 2 boxes (k and v) × {BOX_BYTES // 1024} KiB  =  {KV_PER_TOKEN // 1024} KiB for one word", 28, ha="left", bold=True)
    text(ax, 30, 62, f"({KV_PER_TOKEN:,} bytes)", 22, GREY, ha="left")
    save(fig, "fig-word-cache.png")


# ----------------------------------------------------------------------------
# Figure: the A100 80GB memory when vLLM serves Llama 3 8B
# ----------------------------------------------------------------------------
def fig_gpu_layout():
    fig, ax = canvas(1000, 560)
    text(ax, 30, 525, f"A100 80GB memory, Llama 3 8B in vLLM (example: limit set to {LIMIT:g})", 28, ha="left", bold=True)
    x0, width, y0, h = 50, 900, 335, 64
    segs = [(WEIGHTS_GB, BLUE, "weights", f"{WEIGHTS_GB:.0f} GB"),
            (CACHE_MAX_GB, GREEN, "KV cache + working memory", f"at most {CACHE_MAX_GB:.0f} GB"),
            (UNUSED_GB, GREY, "left alone", f"{UNUSED_GB:.0f} GB")]
    x = x0
    for gb, col, name, amount in segs:
        wd = width * gb / GPU_GB
        rect(ax, x, y0, wd, h, col, 2.0, fill=col, alpha=0.22)
        text(ax, x + wd / 2, y0 + h / 2 + 12, name if gb != UNUSED_GB else "unused", 22 if gb != UNUSED_GB else 19, col if col != GREY else INK, bold=True)
        text(ax, x + wd / 2, y0 + h / 2 - 14, amount, 20 if gb != UNUSED_GB else 17, INK)
        x += wd
    # total
    line(ax, (x0, y0 + h + 22), (x0 + width, y0 + h + 22), INK, 1.6)
    line(ax, (x0, y0 + h + 14), (x0, y0 + h + 30), INK, 1.6)
    line(ax, (x0 + width, y0 + h + 14), (x0 + width, y0 + h + 30), INK, 1.6)
    text(ax, x0 + width / 2, y0 + h + 44, f"{GPU_GB} GB", 22)
    # zoom into the cache
    cx0 = x0 + width * WEIGHTS_GB / GPU_GB
    cw = width * CACHE_MAX_GB / GPU_GB
    line(ax, (cx0, y0), (cx0, 262), GREEN, 1.2)
    line(ax, (cx0 + cw, y0), (cx0 + cw, 262), GREEN, 1.2)
    cols, rows_, cell = 25, 4, 25
    gx = cx0 + (cw - cols * cell) / 2
    for r in range(rows_):
        for c in range(cols):
            rect(ax, gx + c * cell + 2, 170 + r * cell + 2, cell - 4, cell - 4, GREEN, 1.2, fill=GREEN, alpha=0.35)
    text(ax, gx + cols * cell / 2, 142, f"each square = the cache of one chat with {CHAT_WORDS:,} words ({CHAT_GB:.2f} GB)", 22, ha="center")
    text(ax, gx + cols * cell / 2, 108, f"about {round(CHATS_MAX, -2):.0f} chats at the same time, at most", 24, GREEN, bold=True, ha="center")
    text(ax, 50, 62, "vLLM measures its working memory first. That comes out of the green part, so the real number is lower.", 21, GREY, ha="left")
    save(fig, "fig-gpu-layout.png")


if __name__ == "__main__":
    fig_loop()
    fig_embeddings()
    fig_layers()
    fig_qkv()
    fig_scores()
    fig_attention()
    fig_same_again()
    fig_grid()
    fig_data_path()
    fig_memory()
    fig_mem_vs_math()
    fig_step_time()
    fig_word_cache()
    fig_gpu_layout()
