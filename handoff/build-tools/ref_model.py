#!/usr/bin/env python3
"""Modello di riferimento per il capitolo 0.
Ogni numero della guida viene da qui. d_model=4, h=2 teste, T=5 token.
"""
import math

# ---------------------------------------------------------------- vocabolario
V = ['<bos>', 'il', ' gatt', 'o', ' bev', 'e', ' latt', ' pan', ' cagn', 'a', 'ino', '<eos>']
ID = {t: i for i, t in enumerate(V)}

# embedding: dim0=animale, dim1=azione, dim2=cibo/liquido, dim3=morfologia(suffisso)
E = {
    '<bos>': [0.0,  0.0,  0.0,  0.0],
    'il':    [0.2,  0.1,  0.0,  0.6],
    ' gatt': [0.9, -0.1,  0.0,  0.1],
    'o':     [0.0,  0.0,  0.0,  0.9],
    ' bev':  [-0.2, 0.9,  0.3, -0.1],
    'e':     [0.0,  0.0,  0.0,  0.8],
    ' latt': [0.1,  0.0,  0.9,  0.2],
    ' pan':  [0.0,  0.0,  0.8,  0.3],
    ' cagn': [0.8, -0.2,  0.0,  0.1],
    'a':     [0.0,  0.0,  0.0,  0.7],
    'ino':   [0.1,  0.0,  0.0,  0.5],
    '<eos>': [0.0,  0.0,  0.0,  0.0],
}


def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(dot(a, a))
def cos(a, b): return dot(a, b) / (norm(a) * norm(b) + 1e-12)
def r(x, n=3): return round(x + 0.0, n)
def rv(v, n=3): return [round(x + 0.0, n) for x in v]


print("=" * 68)
print("CAP 0 — modello di riferimento")
print("=" * 68)

# ---------------------------------------------------------------- 1. tokenize
seq = ['<bos>', 'il', ' gatt', 'o', ' bev']
ids = [ID[t] for t in seq]
print(f"\n[1] tokenizzazione")
print(f"    '<bos>il gatto bev' -> {seq}")
print(f"    ids = {ids}   T = {len(seq)}")

# similarita' fra token: mostra che l'embedding ha struttura
print(f"\n[1b] similarita' coseno (mostra la geometria appresa)")
for a, b in [(' gatt', ' cagn'), (' gatt', ' latt'), ('o', 'e'), ('o', ' bev'), (' latt', ' pan')]:
    print(f"    cos({a!r:8s}, {b!r:8s}) = {cos(E[a], E[b]):+.3f}")

X = [E[t] for t in seq]
print(f"\n[2] embedding -> X di forma [{len(X)}, 4]")
for t, v in zip(seq, X):
    print(f"    {t!r:8s} {rv(v)}")

# ---------------------------------------------------------------- 3. RoPE
def rope(v, pos, base=100.0):
    """RoPE su d=4 -> 2 coppie. Coppia i ruota di pos * base^(-2i/d)."""
    d = len(v)
    out = list(v)
    for i in range(d // 2):
        theta = pos * (base ** (-2.0 * i / d))
        c, s = math.cos(theta), math.sin(theta)
        a, b = v[2 * i], v[2 * i + 1]
        out[2 * i] = a * c - b * s
        out[2 * i + 1] = a * s + b * c
    return out


print(f"\n[3] RoPE (base=100, d=4 -> 2 coppie)")
print(f"    coppia 0: freq = 100^0     = 1.0     -> angolo = pos * 1.0")
print(f"    coppia 1: freq = 100^-0.5  = 0.1     -> angolo = pos * 0.1")
Xr = [rope(v, p) for p, v in enumerate(X)]
for p, (t, v, w) in enumerate(zip(seq, X, Xr)):
    print(f"    pos {p} {t!r:8s} {rv(v)} -> {rv(w)}")

# prova della proprieta' relativa
print(f"\n[3b] verifica: il prodotto scalare dipende solo dalla DISTANZA")
u = [0.9, -0.1, 0.0, 0.1]
w = [-0.2, 0.9, 0.3, -0.1]
for (m, n) in [(1, 3), (2, 4), (5, 7)]:
    print(f"    <RoPE(u,{m}), RoPE(w,{n})> = {dot(rope(u, m), rope(w, n)):+.6f}   (m-n = {m-n})")

# ---------------------------------------------------------------- 4. attention
H, DH = 2, 2  # 2 teste da 2 dimensioni


def head_slice(v, h): return v[h * DH:(h + 1) * DH]


print(f"\n[4] multi-head attention: h={H} teste, d_head={DH}")
print(f"    testa 0 = dim [0,1] (animale, azione)")
print(f"    testa 1 = dim [2,3] (cibo, morfologia)")

attn_out = [[0.0] * 4 for _ in seq]
weights_by_head = {}

for h in range(H):
    Q = [head_slice(v, h) for v in Xr]
    K = [head_slice(v, h) for v in Xr]
    Vv = [head_slice(v, h) for v in X]      # V senza RoPE (come nei modelli reali)
    print(f"\n    --- testa {h} ---")
    W = []
    for i in range(len(seq)):
        raw = [dot(Q[i], K[j]) / math.sqrt(DH) for j in range(len(seq))]
        masked = [raw[j] if j <= i else float('-inf') for j in range(len(seq))]
        mx = max(v for v in masked if v != float('-inf'))
        ex = [math.exp(v - mx) if v != float('-inf') else 0.0 for v in masked]
        tot = sum(ex)
        w = [e / tot for e in ex]
        W.append(w)
        if i == len(seq) - 1:
            print(f"      riga '{seq[i]}' (ultima, quella che predice):")
            print(f"        punteggi/sqrt(2): {[r(v,3) if v!=float('-inf') else '-inf' for v in masked]}")
            print(f"        pesi softmax:     {rv(w)}   somma={sum(w):.4f}")
        o = [sum(w[j] * Vv[j][k] for j in range(len(seq))) for k in range(DH)]
        for k in range(DH):
            attn_out[i][h * DH + k] = o[k]
    weights_by_head[h] = W

print(f"\n    concat delle due teste -> [T, 4]")
for t, v in zip(seq, attn_out):
    print(f"      {t!r:8s} {rv(v)}")

# ---------------------------------------------------------------- 5. residuo
res1 = [[Xr[i][k] + attn_out[i][k] for k in range(4)] for i in range(len(seq))]
print(f"\n[5] primo residuo   x + attn(x)")
i = len(seq) - 1
print(f"    ultima posizione '{seq[i]}':")
print(f"      x (post-RoPE) = {rv(Xr[i])}   norma {norm(Xr[i]):.3f}")
print(f"      attn out      = {rv(attn_out[i])}")
print(f"      somma         = {rv(res1[i])}   norma {norm(res1[i]):.3f}")

# ---------------------------------------------------------------- 6. MoE FFN
print(f"\n[6] Feed-Forward come Mixture of Experts")
print(f"    4 esperti, router sceglie i top-2")

# router: [4 esperti, 4 dim]
WR = [
    [0.6, -0.4, -0.5, 0.0],   # esperto 0: soggetti animali
    [-0.3, 0.5, -0.4, 0.2],   # esperto 1: verbi/azioni
    [0.9,  0.3,  1.2, 0.0],   # esperto 2: cibo  (si accende su animale+azione+cibo)
    [-0.2, 0.0, -0.3, 1.1],   # esperto 3: morfologia/suffissi
]
EXP_NAME = ['animali', 'azioni', 'cibo', 'morfologia']

# ogni esperto: W_up [4->6], W_down [6->4]. Semplifico: ogni esperto
# e' una mappa lineare + ReLU che scrive in una direzione specifica.
EXP_OUT = [
    [0.30, -0.05, 0.00, 0.00],   # e0 rinforza "animale"
    [0.00,  0.25, 0.10, 0.00],   # e1 rinforza "azione"
    [0.00,  0.00, 0.70, 0.05],   # e2 rinforza "cibo"  <-- il piu' importante
    [0.00,  0.00, 0.00, 0.35],   # e3 rinforza "morfologia"
]

x = res1[-1]
logits_r = [dot(WR[e], x) for e in range(4)]
mx = max(logits_r)
exr = [math.exp(v - mx) for v in logits_r]
tot = sum(exr)
gate = [v / tot for v in exr]
print(f"    input (ultima pos) = {rv(x)}")
print(f"    punteggi router:")
for e in range(4):
    print(f"      esperto {e} ({EXP_NAME[e]:11s}): {logits_r[e]:+.3f}  -> softmax {gate[e]:.3f}")

order = sorted(range(4), key=lambda e: -gate[e])
top2 = order[:2]
print(f"    top-2 selezionati: {top2} ({EXP_NAME[top2[0]]}, {EXP_NAME[top2[1]]})")
gsum = gate[top2[0]] + gate[top2[1]]
gnorm = {e: gate[e] / gsum for e in top2}
print(f"    pesi rinormalizzati: " + ", ".join(f"e{e}={gnorm[e]:.3f}" for e in top2))

ffn = [sum(gnorm[e] * EXP_OUT[e][k] for e in top2) for k in range(4)]
print(f"    output combinato = {rv(ffn)}")
print(f"    (parametri attivi: 2 esperti su 4 = 50% del FFN)")

# ---------------------------------------------------------------- 7. residuo 2
xf = [res1[-1][k] + ffn[k] for k in range(4)]
print(f"\n[7] secondo residuo")
print(f"    {rv(res1[-1])} + {rv(ffn)}")
print(f"    = {rv(xf)}   norma {norm(xf):.3f}")

# ---------------------------------------------------------------- 8. RMSNorm
def rmsnorm(v, eps=1e-5):
    rms = math.sqrt(sum(x * x for x in v) / len(v) + eps)
    return [x / rms for x in v]


xn = rmsnorm(xf)
print(f"\n[8] RMSNorm finale")
print(f"    rms = sqrt(mean(x^2)) = {math.sqrt(sum(v*v for v in xf)/4):.3f}")
print(f"    x / rms = {rv(xn)}")

# ---------------------------------------------------------------- 9. logits
print(f"\n[9] unembedding (weight tying: W_U = E^T)")
lg = {t: dot(xn, E[t]) for t in V}
for t in V:
    print(f"    {t!r:8s} {lg[t]:+.4f}")

mx = max(lg.values())
ex = {t: math.exp(v - mx) for t, v in lg.items()}
tot = sum(ex.values())
P = {t: v / tot for t, v in ex.items()}
print(f"\n[10] softmax -> probabilita'")
cum = 0
rows = []
for t, pv in sorted(P.items(), key=lambda kv: -kv[1]):
    cum += pv
    rows.append((t, lg[t], ex[t], pv, cum))
    print(f"    {t!r:8s} logit {lg[t]:+.3f}  exp {ex[t]:.3f}  P {pv:.4f}  cum {cum:.3f}")

# ---------------------------------------------------------------- 11. sampling
print(f"\n[11] strategie di campionamento")
best = max(P, key=P.get)
print(f"    greedy -> {best!r}")
for T in [0.5, 1.5]:
    lgt = {t: v / T for t, v in lg.items()}
    m2 = max(lgt.values())
    e2 = {t: math.exp(v - m2) for t, v in lgt.items()}
    s2 = sum(e2.values())
    p2 = sorted(((t, v / s2) for t, v in e2.items()), key=lambda kv: -kv[1])[:3]
    print(f"    T={T}: " + ", ".join(f"{t!r}={p:.3f}" for t, p in p2))

for p_thr in [0.9]:
    c = 0; keep = []
    for t, _, _, pv, _ in rows:
        keep.append(t); c += pv
        if c >= p_thr: break
    print(f"    top-p={p_thr}: {len(keep)} token -> {keep}")

# ---------------------------------------------------------------- 12. loss
target = ' latt'
loss = -math.log(P[target])
print(f"\n[12] loss   target = {target!r}")
print(f"    P({target!r}) = {P[target]:.4f}")
print(f"    loss = -log({P[target]:.4f}) = {loss:.3f}")
print(f"    perplexity = e^loss = {math.exp(loss):.2f}")
print(f"\n    gradiente sui logit (p - y):")
for t, _, _, pv, _ in rows[:6]:
    y = 1 if t == target else 0
    print(f"      {t!r:8s} {pv:.4f} - {y} = {pv - y:+.4f}")
print(f"    somma gradienti = {sum(P[t] - (1 if t==target else 0) for t in V):+.6f}")

print("\n" + "=" * 68)
