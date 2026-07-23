[← Indice](../README.md)

---

## 14. Il conto esatto: dimensioni, parametri, FLOP

Questa sezione risponde alle domande quantitative: quanti parametri ha un modello, quanta memoria serve, quanto calcolo costa. Sono conti che si fanno a mano e che permettono di ragionare su qualunque modello.

---

### 14.1 Le dimensioni di ogni tensore

Notazione usata ovunque nel seguito:

| Simbolo | Significato | Valore tipico (7B) |
|---|---|---|
| `B` | batch size | 1–64 |
| `T` | lunghezza sequenza | 1–128.000 |
| `d` | d_model (hidden size) | 4096 |
| `h` | numero di teste | 32 |
| `d_k` | dimensione per testa = d/h | 128 |
| `L` | numero di strati | 32 |
| `V` | dimensione vocabolario | 128.000 |
| `d_ff` | dimensione interna FFN | 11008 (SwiGLU) |
| `g` | gruppi KV (GQA) | 8 |

Tracciamo la forma dei tensori lungo un forward pass:


| tensore | shape | note |
| --- | :---: | --- |
| input ids | `[B, T]` | interi |
| embedding lookup | `[B, T, d]` | float |
| RMSNorm | `[B, T, d]` | |
| q = x W_q | `[B, h, T, d_k]` | h teste |
| k = x W_k | `[B, g, T, d_k]` | g gruppi (GQA) |
| v = x W_v | `[B, g, T, d_k]` | g gruppi (GQA) |
| scores = q @ kᵀ | `[B, h, T, T]` | ⚠ esplode con T |
| attn out | `[B, T, d]` | dopo softmax e @ v |
| W_o, + residuo | `[B, T, d]` | |
| hidden FFN | `[B, T, d_ff]` | espansione |
| W_down, + residuo | `[B, T, d]` | |
| logits | `[B, T, V]` | ⚠ anche questo enorme |

**scores** con B=1, h=32, T=8192 in bf16: 32 × 8192² × 2 byte = **4,3 GB per singolo strato**.
**logits** con T=8192, V=128k in fp32: **4,2 GB**.

> 💡 È esattamente il tensore [B,h,T,T] che FlashAttention non materializza mai.



**Due tensori dominano la memoria delle attivazioni:**

- `scores` di forma `[B, h, T, T]` — con B=1, h=32, T=8192 in bf16: `32 × 8192² × 2 byte = 4,3 GB` **per singolo strato**. È esattamente questo che FlashAttention elimina.
- `logits` di forma `[B, T, V]` — con T=8192, V=128k in fp32: `8192 × 128000 × 4 = 4,2 GB`. Motivo per cui in inferenza si calcolano i logit solo per l'ultima posizione.

---

### 14.2 Conteggio esatto dei parametri

**Per strato:**

| Componente | Formula | Valore (7B, GQA g=8) |
|---|---|---|
| W_q | `d × h·d_k` = `d × d` | 16.777.216 |
| W_k | `d × g·d_k` | 4.194.304 |
| W_v | `d × g·d_k` | 4.194.304 |
| W_o | `d × d` | 16.777.216 |
| W_gate | `d × d_ff` | 45.088.768 |
| W_up | `d × d_ff` | 45.088.768 |
| W_down | `d_ff × d` | 45.088.768 |
| 2× RMSNorm | `2 × d` | 8.192 |
| **Totale strato** | | **≈ 177,2 M** |

**Modello completo:**


| | |
| --- | ---: |
| embedding     V × d = 128.000 × 4096 | `524,3 M` |
| 32 strati      32 × 177,2 M | `5.670,4 M` |
| norm finale   d | `0,004 M` |
| unembedding  d × V | `524,3 M` |
| **totale** | **≈ 6.719 M → "7B"** |



Osservazioni:

- **Il FFN è ~76% dei parametri** di uno strato (135M su 177M). L'attention è la parte concettualmente interessante ma minoritaria in peso.
- **Con GQA si risparmiano ~25M per strato** rispetto alla MHA piena (dove W_k e W_v sarebbero `d × d`): 800M su tutto il modello.
- **Gli embedding pesano ~1 GB** del totale. Con weight tying si dimezza.

Formula compatta per una stima rapida (Transformer denso, MHA piena, FFN 4×):

$$N \approx 12 \cdot L \cdot d^2 + 2 \cdot V \cdot d$$

---

### 14.3 Costo computazionale: la regola dei 2N e 6N

**Inferenza.** Ogni parametro partecipa a una moltiplicazione e a un'addizione per token:

$$\text{FLOP per token} \approx 2N$$

**Addestramento.** Forward (2N) + backward (~4N: gradienti rispetto agli input e rispetto ai pesi):

$$\text{FLOP per token} \approx 6N$$

**Esempio concreto — addestrare un 7B su 2T token:**

$$6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8,4 \times 10^{22} \text{ FLOP}$$

Con 1024 GPU H100 (~400 TFLOP/s effettivi in bf16, ipotizzando ~40% MFU):

$$\frac{8,4 \times 10^{22}}{1024 \times 4 \times 10^{14}} \approx 2,05 \times 10^{5} \text{ s} \approx 2,4 \text{ giorni}$$

**Il termine dell'attention.** La formula 6N ignora il costo quadratico dell'attention, che vale:

$$\text{FLOP}_{\text{attn}} \approx 12 \cdot L \cdot T \cdot d \quad \text{per token}$$

Il rapporto fra costo attention e costo parametri è circa `T / (6d)`. Con d=4096: diventa dominante solo oltre T ≈ 24.000 token. **Sotto i 10k token di contesto, la regola 6N è accurata**; a contesto molto lungo va corretta.

### 14.4 MFU: quanto sfrutti davvero l'hardware

**Model FLOPs Utilization** = FLOP utili / FLOP di picco teorici.

$$\text{MFU} = \frac{6N \cdot (\text{token/s})}{\text{FLOP/s di picco} \times \text{n. GPU}}$$

Valori di riferimento:

| Situazione | MFU tipica |
|---|---|
| Training ben ottimizzato, modello grande | 40–55% |
| Training con comunicazione mal bilanciata | 15–30% |
| Inferenza in prefill | 30–60% |
| Inferenza in decode, batch=1 | **1–5%** |
| Inferenza in decode, batch=64 | 20–40% |

Il decode a batch 1 con MFU del 2% non è un bug: è la conseguenza diretta dell'essere memory-bound (sezione sull'aritmetica dell'intensità qui sotto).

---

### 14.5 Intensità aritmetica: la formula che spiega tutto

Definizione:

$$I = \frac{\text{FLOP eseguiti}}{\text{byte letti dalla memoria}}$$

Ogni GPU ha una **soglia critica** `I_crit = FLOP/s di picco ÷ banda di memoria`. Per una H100: `≈ 990 TFLOP/s ÷ 3,35 TB/s ≈ 295 FLOP/byte`.

- `I < I_crit` → **memory-bound**: la GPU aspetta i dati
- `I > I_crit` → **compute-bound**: la GPU calcola a pieno regime

**Applichiamolo al decode.** Per generare un token con un modello da N parametri in bf16:

- byte letti: `2N` (tutti i pesi, una volta)
- FLOP: `2N`
- intensità: `I = 2N / 2N = 1 FLOP/byte`

**Uno.** Contro una soglia di 295. Il decode a batch 1 usa lo 0,3% della capacità di calcolo della GPU. Il tempo per token è puramente:

$$t_{\text{token}} \approx \frac{2N}{\text{banda memoria}}$$

Per un 7B in bf16 su H100: `14 GB / 3,35 TB/s ≈ 4,2 ms` → **massimo teorico ~240 token/s**. Nessuna ottimizzazione del calcolo può superarlo; solo ridurre i byte (quantizzazione) o ammortizzarli (batching).

**Con batch B**, i pesi si leggono una volta per B token: `I = B`. Serve `B ≈ 300` per saturare una H100 — ed è precisamente il motivo per cui i provider di inferenza fanno batching aggressivo.

---

### 14.6 Memoria: il budget completo

**In addestramento**, per parametro con AdamW in mixed precision:

| Voce | Byte per parametro |
|---|---|
| Pesi (bf16) | 2 |
| Gradienti (bf16) | 2 |
| Copia master pesi (fp32) | 4 |
| Momento Adam `m` (fp32) | 4 |
| Varianza Adam `v` (fp32) | 4 |
| **Totale** | **16** |

Un 7B richiede quindi **112 GB solo di stato**, prima ancora delle attivazioni — più di una singola H100 da 80 GB. Da qui la necessità di ZeRO/FSDP (sezione infrastruttura).

Le **attivazioni** salvate per il backward, con checkpointing selettivo, sono circa:

$$\text{attivazioni} \approx L \cdot B \cdot T \cdot d \cdot (\text{10–34 byte})$$

**In inferenza**, molto più leggero:

$$\text{memoria} = \underbrace{N \cdot \text{byte/param}}_{\text{pesi}} + \underbrace{2 \cdot L \cdot T \cdot g \cdot d_k \cdot \text{byte}}_{\text{KV cache}} + \text{overhead}$$

Esempio 7B, GQA g=8, d_k=128, T=32.000, bf16:


| | |
| --- | ---: |
| pesi       7e9 × 2 byte | `14,0 GB` |
| KV cache   2 × 32 × 32000 × 8 × 128 × 2 | `4,2 GB` |
| **totale per sequenza** | **18,2 GB** |
| _senza GQA (g=32) la KV cache sarebbe 16,8 GB — quattro volte tanto_ | |



Senza GQA (g=32) la KV cache sarebbe 16,8 GB — quattro volte tanto. È il guadagno concreto di quella scelta architetturale.


---
