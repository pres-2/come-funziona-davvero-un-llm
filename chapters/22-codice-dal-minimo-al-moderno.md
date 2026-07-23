[← Indice](../README.md)

---

## 22. Codice: dal minimo al moderno

### 22.1 Un modello minimo (GPT-2 in 120 righe)

Implementazione compatta ma funzionante, per fissare i concetti. Con PyTorch.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 50257
    n_layer = 6
    n_head = 6
    d_model = 384
    block_size = 256   # lunghezza massima del contesto


class CausalSelfAttention(nn.Module):
    """Multi-head attention con maschera causale."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        # una sola proiezione per Q, K, V (più efficiente)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape                      # batch, tempo, canali
        q, k, v = self.qkv(x).split(C, dim=2)

        # [B, T, C] -> [B, n_head, T, d_head]
        reshape = lambda t: t.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        # attention causale (PyTorch usa FlashAttention se disponibile)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    """Espandi 4x, non-linearità, comprimi."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Blocco Transformer pre-norm con connessioni residue."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # i token comunicano
        x = x + self.ffn(self.ln2(x))    # ogni token elabora
        return x


class MiniLLM(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight   # weight tying

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos)   # [B, T, d_model]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)                        # [B, T, vocab_size]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # taglia il contesto se supera block_size
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # solo l'ultima posizione

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


# ---- uso ----
cfg = Config()
model = MiniLLM(cfg)
print(f"Parametri: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# training step
x = torch.randint(0, cfg.vocab_size, (4, 128))
y = torch.randint(0, cfg.vocab_size, (4, 128))
logits, loss = model(x, y)
loss.backward()

# generazione
prompt = torch.zeros((1, 1), dtype=torch.long)
out = model.generate(prompt, max_new_tokens=20, temperature=0.8, top_k=50)
```

Questo è, nella sostanza, GPT-2. La differenza con un modello frontiera sta nella **scala** (parametri, dati, calcolo) e in una serie di raffinamenti (RoPE, SwiGLU, RMSNorm, GQA) — non in un'architettura concettualmente diversa.

---

### 22.2 Il modello moderno: RoPE, RMSNorm, SwiGLU, GQA, KV cache

Il codice sopra è GPT-2. Ecco le differenze che separano un modello del 2019 da uno attuale.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ModernConfig:
    vocab_size: int = 32000
    n_layer: int = 32
    n_head: int = 32
    n_kv_head: int = 8        # GQA: 4 query heads per gruppo KV
    d_model: int = 4096
    d_ff: int = 11008         # ~2.7x per SwiGLU (3 matrici invece di 2)
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5


class RMSNorm(nn.Module):
    """Normalizza sulla radice quadratica media. Niente centraggio, niente bias."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        # calcolo in fp32 per stabilita', poi ritorno al dtype originale
        dtype = x.dtype
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(dtype) * self.weight


def build_rope_cache(seq_len, d_head, theta=10000.0, device="cpu"):
    """Precalcola cos/sin per RoPE. Si calcola una volta sola."""
    # frequenze: una per ogni coppia di dimensioni
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, freqs)             # [seq_len, d_head/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Ruota le coppie di dimensioni. x: [B, n_head, T, d_head]"""
    x1, x2 = x.chunk(2, dim=-1)                  # split in due meta'
    cos = cos[None, None, :, :]                  # broadcast su B e head
    sin = sin[None, None, :, :]
    # rotazione 2D applicata a ogni coppia (x1_i, x2_i)
    return torch.cat([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], dim=-1)


def repeat_kv(x, n_rep):
    """Espande i gruppi KV per matchare il numero di query heads."""
    B, n_kv, T, d = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None].expand(B, n_kv, n_rep, T, d).reshape(B, n_kv * n_rep, T, d)


class GQAttention(nn.Module):
    """Grouped-Query Attention con RoPE e KV cache."""

    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.d_head = cfg.d_model // cfg.n_head

        self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.d_head, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # KV cache: concatena i K/V nuovi a quelli gia' calcolati
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            if k_prev is not None:
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            new_cache = (k, v)
        else:
            new_cache = None

        # espandi i gruppi KV per matchare le query heads
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # is_causal solo in prefill; in decode T=1 e vede tutto il passato
        causal = kv_cache is None or T > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out), new_cache


class SwiGLU(nn.Module):
    """FFN con gate moltiplicativo: (SiLU(W_gate x) * W_up x) W_down"""

    def __init__(self, cfg):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        attn_out, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class ModernLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([ModernBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head,
                                    cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scaling delle proiezioni residue: 1/sqrt(2L)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, kv_caches=None, start_pos=0):
        B, T = idx.shape
        x = self.tok_emb(idx)

        cos = self.cos[start_pos:start_pos + T]
        sin = self.sin[start_pos:start_pos + T]

        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, nc = layer(x, cos, sin, cache)
            new_caches.append(nc)

        x = self.norm(x)
        return self.head(x), new_caches


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens, temperature=0.8, top_p=0.9):
    """Generazione con KV cache: prefill + decode incrementale."""
    model.eval()

    # --- PREFILL: tutto il prompt in un colpo ---
    caches = [(None, None) for _ in range(model.cfg.n_layer)]
    logits, caches = model(idx, kv_caches=caches, start_pos=0)
    pos = idx.shape[1]

    for _ in range(max_new_tokens):
        # --- DECODE: solo l'ultima posizione ---
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        # nucleus (top-p) sampling
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumsum = sorted_probs.cumsum(dim=-1)
        # tieni i token fino a superare p (almeno uno)
        mask = cumsum - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)

        choice = torch.multinomial(sorted_probs, num_samples=1)
        next_token = sorted_idx.gather(-1, choice)

        idx = torch.cat([idx, next_token], dim=1)
        logits, caches = model(next_token, kv_caches=caches, start_pos=pos)
        pos += 1

    return idx
```

**Le differenze rispetto a GPT-2, riassunte:**

| Componente | GPT-2 (2019) | Moderno |
|---|---|---|
| Posizione | embedding appresi, sommati | RoPE, rotazione di Q/K |
| Normalizzazione | LayerNorm (con bias) | RMSNorm (senza bias) |
| Attivazione FFN | GELU | SwiGLU (3 matrici) |
| Attention | MHA piena | GQA |
| Bias nei Linear | sì | no (non servono, meno parametri) |
| Inferenza | ricalcola tutto | KV cache |

---

### 22.3 Calcolatore di budget: parametri, memoria, tempo

Script pratico per dimensionare un modello prima di addestrarlo.

```python
def analyze(d_model, n_layer, n_head, n_kv_head, d_ff, vocab, tied=False):
    d_head = d_model // n_head

    per_layer = (
        d_model * d_model                    # W_q
        + 2 * d_model * n_kv_head * d_head   # W_k, W_v (GQA)
        + d_model * d_model                  # W_o
        + 3 * d_model * d_ff                 # SwiGLU
        + 2 * d_model                        # 2x RMSNorm
    )
    emb = vocab * d_model
    total = emb * (1 if tied else 2) + n_layer * per_layer + d_model

    return {
        "params_B": total / 1e9,
        "per_layer_M": per_layer / 1e6,
        "ffn_share": 3 * d_model * d_ff / per_layer,
    }


def training_cost(params, tokens, n_gpu, tflops_peak=989, mfu=0.45):
    flops = 6 * params * tokens
    eff = n_gpu * tflops_peak * 1e12 * mfu
    seconds = flops / eff
    return {
        "total_flops": flops,
        "gpu_days": n_gpu * seconds / 86400,
        "wall_days": seconds / 86400,
    }


def inference_memory(params, n_layer, n_kv_head, d_head,
                     seq_len, batch=1, w_bytes=2, kv_bytes=2):
    weights = params * w_bytes
    kv = 2 * n_layer * batch * seq_len * n_kv_head * d_head * kv_bytes
    return {
        "weights_GB": weights / 1e9,
        "kv_cache_GB": kv / 1e9,
        "total_GB": (weights + kv) * 1.1 / 1e9,   # +10% overhead
    }


def decode_speed(params, bandwidth_GBs=3350, w_bytes=2, batch=1):
    """Il decode e' memory-bound: tempo = byte letti / banda."""
    bytes_read = params * w_bytes
    t = bytes_read / (bandwidth_GBs * 1e9)
    return {"ms_per_token": t * 1000, "tokens_per_s": batch / t}


if __name__ == "__main__":
    cfg = dict(d_model=4096, n_layer=32, n_head=32,
               n_kv_head=8, d_ff=11008, vocab=32000)

    a = analyze(**cfg)
    print(f"Parametri:        {a['params_B']:.2f} B")
    print(f"Per strato:       {a['per_layer_M']:.1f} M")
    print(f"Quota FFN:        {a['ffn_share']:.0%}")

    t = training_cost(a["params_B"] * 1e9, tokens=2e12, n_gpu=512)
    print(f"\nTraining 2T tok:  {t['wall_days']:.1f} giorni su 512 GPU")
    print(f"                  {t['gpu_days']:.0f} GPU-giorni")

    m = inference_memory(a["params_B"] * 1e9, 32, 8, 128, seq_len=32768)
    print(f"\nPesi:             {m['weights_GB']:.1f} GB")
    print(f"KV cache (32k):   {m['kv_cache_GB']:.1f} GB")
    print(f"Totale:           {m['total_GB']:.1f} GB")

    s = decode_speed(a["params_B"] * 1e9)
    print(f"\nDecode (bf16):    {s['ms_per_token']:.1f} ms/token")
    print(f"                  {s['tokens_per_s']:.0f} token/s (max teorico)")

    s4 = decode_speed(a["params_B"] * 1e9, w_bytes=0.5)
    print(f"Decode (int4):    {s4['tokens_per_s']:.0f} token/s")
```

Output (configurazione tipo Llama-7B):


| | |
| --- | ---: |
| Parametri | 5.93 B |
| Per strato | 177.2 M |
| Quota FFN | 76% |
| Training 2T token | 3.6 giorni su 512 GPU |
|  | 1852 GPU-giorni |
| Pesi | 11.9 GB |
| KV cache (32k) | 4.3 GB |
| Totale | 17.8 GB |
| Decode bf16 | 3.5 ms/token · 282 token/s |
| Decode int4 | **1129 token/s** |

> 💡 Il salto da 282 a 1129 token/s con int4 è **esattamente** il fattore 4 di riduzione dei byte: conferma numerica che il decode è puramente memory-bound.



Il salto da 282 a 1129 token/s con int4 è **esattamente** il fattore 4 di riduzione dei byte — conferma numerica che il decode è puramente memory-bound.

---

### 22.4 Osservare l'attention dall'interno

Per capire cosa fa davvero il modello, conviene guardarci dentro.

```python
import torch
import torch.nn.functional as F


def attention_maps(model, tokens, layer_idx):
    """Estrae i pesi di attention di uno strato. Serve calcolarli
    esplicitamente: scaled_dot_product_attention non li espone."""
    maps = {}

    def hook(module, args, output):
        x = args[0]
        B, T, _ = x.shape
        h, dh = module.n_head, module.d_head

        q = module.wq(x).view(B, T, h, dh).transpose(1, 2)
        k = module.wk(x).view(B, T, module.n_kv_head, dh).transpose(1, 2)
        k = repeat_kv(k, module.n_rep)

        scores = q @ k.transpose(-2, -1) / (dh ** 0.5)
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        maps["w"] = F.softmax(scores + mask.to(scores.device), dim=-1)

    handle = model.layers[layer_idx].attn.register_forward_hook(hook)
    with torch.no_grad():
        model(tokens)
    handle.remove()
    return maps["w"]      # [B, n_head, T, T]


def diagnose(attn, token_strings):
    """Metriche utili per capire cosa fa ogni testa."""
    B, H, T, _ = attn.shape
    for head in range(H):
        A = attn[0, head]

        # entropia media: alta = attenzione diffusa, bassa = focalizzata
        ent = -(A * (A + 1e-10).log()).sum(-1).mean()

        # quanto peso finisce sul primo token (attention sink)
        sink = A[:, 0].mean()

        # distanza media all'indietro
        pos = torch.arange(T).float()
        dist = ((pos[:, None] - pos[None, :]) * A).sum(-1).mean()

        print(f"head {head:2d} | entropia {ent:5.2f} | "
              f"sink {sink:.2f} | distanza {dist:5.1f}")


def residual_norms(model, tokens):
    """La norma del flusso residuo strato per strato.
    Cresce sempre — e' la firma dell'architettura additiva."""
    norms = []
    h = model.tok_emb(tokens)
    norms.append(h.norm(dim=-1).mean().item())

    cos = model.cos[:tokens.shape[1]]
    sin = model.sin[:tokens.shape[1]]
    with torch.no_grad():
        for layer in model.layers:
            h, _ = layer(h, cos, sin)
            norms.append(h.norm(dim=-1).mean().item())
    return norms


def logit_lens(model, tokens, tokenizer=None):
    """Applica la testa di unembedding alle attivazioni intermedie:
    'cosa predirebbe il modello se si fermasse a questo strato?'
    Mostra come la predizione si forma gradualmente."""
    h = model.tok_emb(tokens)
    cos, sin = model.cos[:tokens.shape[1]], model.sin[:tokens.shape[1]]
    out = []
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            h, _ = layer(h, cos, sin)
            logits = model.head(model.norm(h))[:, -1, :]
            top = logits.softmax(-1).topk(5)
            out.append((i, top.indices[0].tolist(), top.values[0].tolist()))
    return out
```

**Cosa aspettarsi osservando:**

- **Entropia per testa.** Alcune teste sono molto focalizzate (entropia < 1: guardano 1–2 token), altre diffuse (entropia alta: mediano su tutto). Le prime fanno lavoro sintattico preciso, le seconde aggregano contesto.
- **Attention sink.** Molte teste avranno `sink > 0,5` — mettono metà del peso sul primo token. È il fenomeno descritto nella §21.
- **Norma residua crescente.** Aumenta monotonicamente con la profondità, spesso di un ordine di grandezza. Conseguenza diretta di `x = x + F(x)`.
- **Logit lens.** Negli strati iniziali la predizione è quasi casuale; verso il 60–70% della profondità la risposta corretta emerge e poi si consolida. Visualizza il "pensiero" che prende forma.


---
