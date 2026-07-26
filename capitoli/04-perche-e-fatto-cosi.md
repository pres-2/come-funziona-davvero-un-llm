[← Indice](../README.md)

---

# Parte 3 — Perché è fatto così

Le scelte architetturali e le alternative, il conto esatto di parametri e FLOP, e la matematica dell'addestramento per esteso.

**In questo file:**

- [3.1 Le scelte architetturali e le alternative](#31-le-scelte-architetturali-e-le-alternative)
- [3.2 Il conto esatto: dimensioni, parametri, FLOP](#32-il-conto-esatto-dimensioni-parametri-flop)
- [3.3 La matematica dell'addestramento, per esteso](#33-la-matematica-delladdestramento-per-esteso)

---

## 3.1 Le scelte architetturali e le alternative

Finora abbiamo visto *cosa* fa ogni componente. Questa sezione spiega **perché è organizzato in quel modo** e quali alternative esistono.

---

### 3.1.1 Encoder, decoder, encoder-decoder

Il Transformer originale del 2017 era pensato per la traduzione automatica e aveva due metà. Da lì si sono separate tre famiglie, distinte essenzialmente da **quale maschera di attention usano**.

#### Encoder-only (attention bidirezionale)

**Esempi:** BERT, RoBERTa, i modelli di embedding.

Nessuna maschera causale: ogni token vede **tutti** gli altri, sia a sinistra che a destra.


| | il | gatto | ??? | sul | tavolo |
| --- | :---: | :---: | :---: | :---: | :---: |
| **il** | ✓ | ✓ | ✓ | ✓ | ✓ |
| **gatto** | ✓ | ✓ | ✓ | ✓ | ✓ |
| **???** | ✓ | ✓ | ✓ | ✓ | ✓ |
| **sul** | ✓ | ✓ | ✓ | ✓ | ✓ |
| **tavolo** | ✓ | ✓ | ✓ | ✓ | ✓ |

_ogni token vede tutti gli altri, anche quelli successivi_

> 💡 Attention **bidirezionale** (BERT). Per questo non si addestra sulla predizione del token successivo — sarebbe banale — ma con masked language modeling.



**Come si addestra:** non con la predizione del token successivo (sarebbe banale — la risposta è visibile), ma con il **masked language modeling**: si nasconde il 15% dei token e si chiede di ricostruirli.

**A cosa serve:** produrre una rappresentazione ricca di un testo *già completo*. Classificazione, sentiment analysis, ricerca semantica, named entity recognition.

**Perché non genera testo:** non ha modo di produrre in autoregressione. Vedendo tutto il contesto, non ha mai imparato il compito "cosa viene dopo".

#### Decoder-only (attention causale)

**Esempi:** GPT, Llama, Mistral, Claude — praticamente tutti gli LLM generativi.

Maschera triangolare: ogni token vede solo sé stesso e i precedenti. È l'architettura descritta nelle sezioni precedenti.

**Perché ha vinto?** Tre ragioni concrete:

1. **Efficienza di addestramento.** Con la maschera causale, una sequenza di T token fornisce **T esempi di predizione simultanei**, tutti calcolati in un unico forward pass. Il masked LM ne sfrutta solo il 15%. Stesso calcolo, ~6× più segnale di apprendimento.
2. **Un solo compito, tutti gli usi.** Classificazione, traduzione, riassunto, Q&A si riformulano tutti come "completa questo testo". Non serve una testa specializzata per compito.
3. **Semplicità di scala.** Una pila omogenea di blocchi identici è banale da parallelizzare e da ingrandire. Meno parti mobili = meno cose che si rompono a scala estrema.

#### Encoder-decoder

**Esempi:** T5, BART, i modelli di traduzione classici.

Due pile distinte. L'encoder legge l'input in modo bidirezionale; il decoder genera l'output in autoregressione, ma con un modulo aggiuntivo — la **cross-attention** — dove le Query vengono dal decoder e le Key/Value dall'encoder.

![L'encoder legge senza vincoli causali; il decoder genera in autoregressione attingendo alle sue rappresentazioni.](../assets/diagrams/encoder-decoder.svg)

*L'encoder legge senza vincoli causali; il decoder genera in autoregressione attingendo alle sue rappresentazioni.*

**Il vantaggio teorico:** l'input viene compreso senza il vincolo causale, il che ha senso — quando traduci una frase, la leggi tutta prima di iniziare.

**Perché si usa meno:** più complesso, e nella pratica un decoder-only abbastanza grande recupera il divario semplicemente mettendo l'input nel prompt. Sopravvive in nicchie con separazione netta input/output (traduzione specializzata, alcuni modelli speech-to-text).

| | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| **Attention** | Bidirezionale | Causale | Bidir. + causale + cross |
| **Obiettivo** | Masked LM | Next-token | Denoising / seq2seq |
| **Genera testo** | No | Sì | Sì |
| **Uso tipico** | Comprensione, embedding | Tutto | Traduzione |

---

### 3.1.2 Le scelte dimensionali e da dove vengono

Perché `d_model = 4096` e non 3000? Perché 32 strati e non 50? Alcune scelte sono empiriche, altre hanno ragioni precise.

#### Profondità vs larghezza

A parità di parametri si può fare un modello **profondo e stretto** o **basso e largo**. Il trade-off:

- **Più profondo** = più passaggi di raffinamento sequenziale, migliore capacità di composizione (elaborazioni che richiedono più passaggi in cascata). Ma: più difficile da addestrare e intrinsecamente sequenziale in inferenza.
- **Più largo** = più parallelizzabile, matrici più grandi che sfruttano meglio le GPU. Ma: rendimenti decrescenti sulla capacità di ragionamento multi-passo.

La regola pratica emersa: `d_model ≈ 64 × n_layer` come ordine di grandezza. Un 7B tipico ha 32 strati con d_model 4096; un 70B ha 80 strati con d_model 8192.

#### Perché `d_head = 64`

La dimensione per testa è quasi sempre 64 o 128, indipendentemente dalla dimensione del modello: si aumenta il **numero** di teste, non la loro dimensione.

Ragione: sotto le 64 dimensioni una testa non ha spazio sufficiente per rappresentare un pattern di rilevanza distinto; sopra le 128 i rendimenti calano, e conviene avere più prospettive indipendenti che una prospettiva più dettagliata.

---

### 3.1.3 Le alternative al Transformer

Il difetto strutturale dell'attention (§2.6) è il **costo quadratico**: `O(T²)` in calcolo e memoria. Raddoppiare il contesto quadruplica il lavoro. Ecco le direzioni di ricerca principali.

#### Attention sparsa

Invece di far guardare ogni token a tutti gli altri, si limita il pattern: finestra locale, pochi token globali, blocchi. Riduce a `O(T·√T)` o `O(T·w)`. Efficace, ma si perde per costruzione qualche dipendenza a lungo raggio.

#### State Space Models (Mamba, S4)

Ripensano il problema in termini di **sistema dinamico a stato**: si mantiene uno stato nascosto di dimensione fissa che viene aggiornato token per token, con una ricorrenza lineare:

$$h_t = A h_{t-1} + B x_t, \qquad y_t = C h_t$$

Il colpo di genio: la ricorrenza è **lineare**, quindi si può riscrivere come convoluzione e calcolare in parallelo in addestramento (a differenza delle RNN classiche), pur restando ricorrente e `O(1)` per token in inferenza.

| | Transformer | SSM (Mamba) |
|---|---|---|
| Costo addestramento | O(T²) | O(T log T) |
| Costo per token in inferenza | O(T) — cresce col contesto | O(1) — costante |
| Memoria in inferenza | KV cache cresce | stato fisso |
| Recupero preciso dal contesto | Eccellente | Più debole |

Il punto debole è proprio il recupero puntuale: l'attention può *guardare* qualunque token passato con precisione, un SSM deve averlo compresso nello stato fisso. È il classico compromesso fra memoria illimitata e memoria riassunta.

#### Architetture ibride

La direzione più promettente al momento: **alternare** strati di attention e strati SSM. Gli SSM gestiscono efficientemente il flusso generale, i pochi strati di attention forniscono il recupero preciso quando serve. Molti modelli recenti a contesto lungo adottano questo schema.

#### Attention lineare

Riscrive `softmax(QKᵀ)V` sfruttando l'associatività: calcolando prima `KᵀV` si ottiene `O(T)` invece di `O(T²)`. Richiede però di sostituire la softmax con un'approssimazione kernel, e finora la qualità non ha eguagliato l'attention standard.

#### RWKV e RetNet: ricorrenza lineare come alternativa diretta all'attention

Due architetture recenti condividono con Mamba l'idea di fondo (una ricorrenza **lineare**, calcolabile sia in parallelo durante il training sia strato-per-token in inferenza), ma la applicano direttamente al meccanismo di attention invece che a un sistema dinamico a stato.

**RetNet** (*Retention Network*, 2023) sostituisce l'attention con una **retention**: una somma pesata di Value passati, come l'attention, ma senza softmax — pesata invece da un fattore di decadimento esponenziale fisso `γ < 1` per passo di distanza. La stessa quantità si può calcolare in **tre forme equivalenti**, e questa è la sua idea centrale:

$$S_t = \gamma\, S_{t-1} + K_t^\top V_t \qquad \text{(forma ricorrente, } O(1)\text{ per token in inferenza)}$$

- **Forma parallela** (training): equivalente a un'attention standard in cui la maschera causale non è più binaria (0/`-∞`) ma un fattore di decadimento `γ^{i-j}` — stessa forma matriciale `T×T`, stesso costo `O(T²)` in training, nessuna softmax.
- **Forma ricorrente** (inferenza): esattamente la ricorrenza sopra, uno stato `S_t` di dimensione fissa aggiornato un token alla volta, `O(1)` per token — come Mamba.
- **Forma "a blocchi"** (*chunkwise*): un compromesso per sequenze molto lunghe, ricorrente fra blocchi ma parallela dentro ciascun blocco.

Poter scegliere la forma di calcolo più conveniente per ogni fase (parallela in training, dove il calcolo su GPU è economico; ricorrente in inferenza, dove conta la memoria) è il contributo pratico principale di RetNet.

**RWKV** (*Receptance Weighted Key Value*) persegue lo stesso obiettivo — prestazioni da Transformer, costo da RNN — con una ricorrenza analoga ma con decadimento **appreso per canale** (ogni dimensione del vettore ha il proprio tasso di decadimento, invece di un unico `γ` globale) e un meccanismo di *gating* aggiuntivo (la "receptance") che modula quanto il nuovo contributo entra nello stato. Come RetNet, è parallelizzabile in training e `O(1)` per token in inferenza; a differenza di RetNet, il decadimento non è un singolo scalare fisso ma un vettore appreso, dando al modello più libertà su *quali* canali dimenticare rapidamente e quali mantenere a lungo.

| | Transformer | Mamba (SSM) | RetNet / RWKV |
| --- | --- | --- | --- |
| Meccanismo base | attention softmax | stato dinamico lineare | attention linearizzata, senza softmax |
| Costo training | `O(T²)` | `O(T log T)` | `O(T²)` (forma parallela) o migliore (a blocchi) |
| Costo per token in inferenza | `O(T)` | `O(1)` | `O(1)` |
| Decadimento della memoria | nessuno esplicito (softmax pesa tutto) | appreso, per canale | fisso globale (RetNet) o appreso per canale (RWKV) |

> **Nota di prospettiva:** il Transformer resiste dal 2017 non perché sia ottimale in astratto, ma perché è **eccezionalmente adatto all'hardware**: quasi tutto si riduce a grandi moltiplicazioni matriciali, esattamente ciò che le GPU fanno meglio. Un'architettura migliore sulla carta ma peggiore da mappare su hardware parallelo perde nella pratica.

---

---

---

## 3.2 Il conto esatto: dimensioni, parametri, FLOP

Questa sezione risponde alle domande quantitative: quanti parametri ha un modello, quanta memoria serve, quanto calcolo costa. Sono conti che si fanno a mano e che permettono di ragionare su qualunque modello.

---

### 3.2.1 Le dimensioni di ogni tensore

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

### 3.2.2 Conteggio esatto dei parametri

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

### 3.2.3 Costo computazionale: la regola dei 2N e 6N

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

### 3.2.4 MFU: quanto sfrutti davvero l'hardware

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

### 3.2.5 Intensità aritmetica: la formula che spiega tutto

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

### 3.2.6 Memoria: il budget completo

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

### 3.2.7 La frontiera compute-optimal: derivazione con moltiplicatori di Lagrange

Il §2.2 ha introdotto la legge di scala Chinchilla come risultato empirico ("~20 token per parametro"), rimandando qui la derivazione. Il punto di partenza è la loss parametrica che Hoffmann et al. (2022) hanno fittato su centinaia di run di addestramento:

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

con `N` parametri del modello, `D` token di addestramento, ed `E`, `A`, `B`, `α`, `β` costanti fittate ai dati (valori pubblicati: `E=1,69`, `A=406,4`, `B=410,7`, `α=0,34`, `β=0,28`). In parole: la loss ha un pavimento irriducibile `E` (l'entropia intrinseca del testo naturale, §0.3), più due termini che calano rispettivamente all'aumentare dei parametri e dei dati — ma calano sempre più lentamente, mai a zero.

**Il problema.** Il calcolo di addestramento è (quasi) fisso: `C ≈ 6ND` (§3.2.3). Dato un budget `C`, come si dividono le risorse fra `N` e `D` per minimizzare la loss? Aumentare solo `N` a `D` fisso migliora il primo termine ma lascia D lo stesso (e viceversa) — serve il punto che bilancia i due margini di guadagno, sotto il vincolo che il loro prodotto (a meno del fattore 6) resti pari a `C`.

**Il Lagrangiano.** Minimizzare `L(N,D)` sotto il vincolo `6ND - C = 0` significa cercare i punti stazionari di:

$$\mathcal{L}(N, D, \lambda) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} + \lambda(6ND - C)$$

Le condizioni di stazionarietà (derivata nulla rispetto a ciascuna variabile):

$$\frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha-1} + 6\lambda D = 0 \quad\Rightarrow\quad \lambda = \frac{\alpha A N^{-\alpha-1}}{6D}$$

$$\frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta-1} + 6\lambda N = 0 \quad\Rightarrow\quad \lambda = \frac{\beta B D^{-\beta-1}}{6N}$$

Le due espressioni per `λ` (lo stesso moltiplicatore, perché è lo stesso vincolo) devono coincidere:

$$\frac{\alpha A N^{-\alpha-1}}{D} = \frac{\beta B D^{-\beta-1}}{N} \quad\Rightarrow\quad \alpha A\, N^{-\alpha} = \beta B\, D^{-\beta}$$

Questa è la condizione di ottimo: **al margine, un parametro in più e un token in più devono ridurre la loss della stessa quantità** (a meno del fattore di scala imposto dal vincolo) — se non fosse così, converrebbe spostare risorse dall'uno all'altro. Sostituendo il vincolo `D = C/(6N)` in questa condizione e risolvendo per `N`:

$$\alpha A\, N^{-\alpha} = \beta B \left(\frac{6N}{C}\right)^{\beta} \quad\Longrightarrow\quad N^{*}(C) = \left[\frac{\alpha A}{\beta B \cdot 6^{\beta}}\right]^{\frac{1}{\alpha+\beta}} \cdot C^{\,\frac{\beta}{\alpha+\beta}}, \qquad D^{*}(C) = \frac{C}{6N^{*}(C)}$$

**▸ Verifica numerica.** Con i valori pubblicati (`α=0,34`, `β=0,28`), gli esponenti diventano `β/(α+β) ≈ 0,452` su `N` e `α/(α+β) ≈ 0,548` su `D` — **entrambi vicini a 1/2**: la ricetta "cresci parametri e dati alla stessa velocità, circa come √C" è quello che la formula prescrive quando `α≈β`. Al budget di calcolo del modello Chinchilla reale (`C = 5,76 × 10^23` FLOP):

| | valore |
| --- | ---: |
| `N*(C)` | 32,19 miliardi di parametri |
| `D*(C)` | 2,982 · 10¹² token |
| `L(N*, D*)` | 1,9308 |

Perturbando `N` attorno a `N*` mantenendo `C` fisso (quindi `D = C/(6N)` cambia di conseguenza), la loss cresce in **entrambe** le direzioni — conferma diretta che `N*` è un minimo, non un punto qualunque:

| `N` (multiplo di N*) | `N` | `D` conseguente | `L(N,D)` |
| --- | ---: | ---: | ---: |
| 0,5× | 16,09 miliardi | 5,965 · 10¹² | 1,93635 |
| 0,9× | 28,97 miliardi | 3,314 · 10¹² | 1,93088 |
| **1,0× (N\*)** | **32,19 miliardi** | **2,982 · 10¹²** | **1,93075** |
| 1,1× | 35,41 miliardi | 2,711 · 10¹² | 1,93085 |
| 2,0× | 64,38 miliardi | 1,491 · 10¹² | 1,93620 |

> 💡 Nota di onestà scientifica: con questi coefficienti pubblicati, il rapporto predetto `D*/N* ≈ 93` non coincide con il rapporto ~20 riportato per il modello Chinchilla reale (70 miliardi di parametri, 1,4 · 10¹² token). Non è un errore di calcolo — è un problema noto della stima: il paper originale ricava gli stessi coefficienti con **tre metodi diversi**, e un tentativo di replica indipendente (Epoch AI, 2024) ha trovato che proprio questa "Approach 3" (il fit parametrico usato qui) è **inconsistente** con gli altri due metodi e con intervalli di confidenza implausibilmente stretti. La derivazione matematica — il metodo dei moltiplicatori di Lagrange applicato al vincolo di calcolo fisso — resta corretta ed è la stessa a prescindere dai coefficienti; sono i valori numerici di `A,B,α,β` di questo specifico fit a essere dibattuti in letteratura.

---

## 3.3 La matematica dell'addestramento, per esteso

### 3.3.1 Backpropagation: le derivate vere

La backpropagation è la regola della catena applicata sistematicamente. Vediamo le derivate dei componenti principali — sono le formule che ogni framework implementa.

#### Strato lineare

Dato `Y = XW` con `X: [T, d_in]`, `W: [d_in, d_out]`, e ricevuto `∂L/∂Y` dall'alto:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top, \qquad \frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$$

Nota che il backward costa **due** moltiplicazioni matriciali contro una del forward — da cui il fattore 6N invece di 2N.

#### Softmax

Per `p = softmax(z)`, la jacobiana è:

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$

In forma vettoriale, dato `g = ∂L/∂p`:

$$\frac{\partial L}{\partial z} = p \odot \left(g - (p \cdot g)\right)$$

dove `p·g` è uno scalare (prodotto scalare). Notare che non serve materializzare la jacobiana `[V, V]`.

#### Cross-entropy + softmax combinati

Qui avviene la semplificazione più elegante del deep learning. Se `L = −log p_y` (y = classe corretta) e `p = softmax(z)`:

$$\frac{\partial L}{\partial z_i} = p_i - \mathbb{1}[i = y]$$

Il gradiente è semplicemente **"probabilità predetta meno probabilità vera"**. Per questo i framework implementano `cross_entropy` fusa con la softmax: è numericamente più stabile e computazionalmente banale.

**Interpretazione:** se il modello assegna 0,9 al token corretto, il gradiente su quel logit è `0,9 − 1 = −0,1` (spingi in su, poco). Se assegna 0,1, il gradiente è `−0,9` (spingi in su, molto).

#### LayerNorm

Con `y = γ ⊙ x̂ + β`, `x̂ = (x − μ)/σ`, la derivata rispetto all'input è:

$$\frac{\partial L}{\partial x_i} = \frac{1}{\sigma}\left( g_i - \bar{g} - \hat{x}_i \cdot \overline{g \odot \hat{x}} \right)$$

dove `g = ∂L/∂y ⊙ γ` e la barra indica la media sulle d dimensioni. I due termini sottratti sono ciò che rende LayerNorm **auto-stabilizzante**: proietta via le componenti del gradiente che cambierebbero media e scala.

#### Attention

Per `O = softmax(S)V` con `S = QKᵀ/√d_k`:

$$\frac{\partial L}{\partial V} = P^\top \frac{\partial L}{\partial O}, \qquad \frac{\partial L}{\partial P} = \frac{\partial L}{\partial O} V^\top$$

poi si passa attraverso la softmax (riga per riga) per ottenere `∂L/∂S`, e infine:

$$\frac{\partial L}{\partial Q} = \frac{1}{\sqrt{d_k}}\frac{\partial L}{\partial S}K, \qquad \frac{\partial L}{\partial K} = \frac{1}{\sqrt{d_k}}\left(\frac{\partial L}{\partial S}\right)^\top Q$$

FlashAttention ricalcola `P` a blocchi nel backward invece di conservarlo — scambia ~30% di FLOP in più per un risparmio di memoria di ordini di grandezza.

---

### 3.3.2 Perché √d_k: la derivazione

Assumiamo componenti di `q` e `k` indipendenti, media 0, varianza 1. Il prodotto scalare è:

$$s = q \cdot k = \sum_{i=1}^{d_k} q_i k_i$$

$$\mathbb{E}[s] = 0, \qquad \text{Var}(s) = \sum_i \text{Var}(q_i k_i) = d_k$$

Deviazione standard `√d_k`. Con `d_k = 128`, i punteggi hanno σ ≈ 11,3 — molti superano ±30.

**Perché è un problema.** La softmax su valori con spread ~30 produce output estremamente appuntiti (un valore ≈1, tutti gli altri ≈1e-13). Ma dalla jacobiana vista sopra:

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$

Se `p_i → 1` o `p_i → 0`, tutte le derivate tendono a zero. **Il gradiente svanisce e l'attention smette di imparare.** Dividere per `√d_k` riporta la varianza a 1 e mantiene la softmax in regime differenziabile.

---

### 3.3.3 Perché le connessioni residue salvano l'addestramento

Senza residuo, il gradiente attraverso L strati è un prodotto di jacobiane:

$$\frac{\partial L}{\partial x_0} = \prod_{\ell=1}^{L} J_\ell$$

Se le norme delle jacobiane sono in media `‖J‖ = c`, il gradiente scala come `c^L`. Con c = 0,9 e L = 50: `0,9^50 ≈ 0,005` — il gradiente svanisce. Con c = 1,1: `1,1^50 ≈ 117` — esplode. La finestra utile è impossibilmente stretta.

#### Da dove viene `c`: gli autovalori della Jacobiana

L'euristica sopra tratta `c` come un numero scalare, ma `J` è una **matrice**: la quantità che davvero governa la crescita o l'estinzione del gradiente è il suo **raggio spettrale** — il modulo del più grande autovalore di `J`.

Se `J` è diagonalizzabile, `J = P \Lambda P^{-1}` con `Λ` la matrice diagonale degli autovalori, allora:

$$J^L = P \Lambda^L P^{-1}, \qquad \Lambda^L = \text{diag}(\lambda_1^L, \lambda_2^L, \dots)$$

Applicato a un vettore generico `v`, per `L` grande il termine con l'autovalore di modulo massimo `ρ(J) = \max_i |\lambda_i|` domina su tutti gli altri: `‖J^L v‖ ≈ ρ(J)^L · ‖v‖`. Il numero `c` dell'euristica è, in sostanza, il raggio spettrale medio delle jacobiane della rete.

**▸ Verifica numerica.** Prendiamo una Jacobiana 2×2 concreta:

$$J = \begin{pmatrix} 0.9 & 0.3 \\ 0.1 & 0.6 \end{pmatrix}$$

| quantità | valore |
| --- | ---: |
| autovalori di J | `0,9791` e `0,5209` |
| raggio spettrale ρ(J) = max(\|λ\|) | **0,9791** |

Applicando `J^L` a un vettore `v = (1, 1)` per `L` crescente:

| L | ‖J^L v‖ | ρ(J)^L · ‖v‖ | rapporto |
| --- | ---: | ---: | ---: |
| 1 | 1,3892 | 1,3847 | 1,0033 |
| 5 | 1,3676 | 1,2727 | 1,0746 |
| 10 | 1,2408 | 1,1453 | 1,0834 |
| 20 | 1,0052 | 0,9275 | 1,0838 |
| 50 | 0,5339 | 0,4926 | 1,0838 |

> 💡 Il rapporto fra la norma vera e la stima `ρ(J)^L·‖v‖` si stabilizza rapidamente attorno a una costante: per `L` grande, la crescita/estinzione è governata **esattamente** dal raggio spettrale, indipendentemente dal vettore di partenza (a parte una costante che dipende da quanto `v` è allineato con l'autovettore dominante). L'autovalore più piccolo (`0,5209`) diventa irrilevante dopo poche moltiplicazioni: è "nascosto" più in fretta di quello dominante.

#### Perché le RNN soffrono di più

In una rete profonda (o in un Transformer senza residuo) ogni strato ha la **propria** Jacobiana `J_ℓ`, appresa indipendentemente dalle altre: il prodotto `∏_ℓ J_ℓ` non è la potenza di un'unica matrice, ed `L` — il numero di strati — è tipicamente nell'ordine delle decine o basse centinaia.

In una **RNN classica**, invece, la **stessa** matrice di pesi ricorrenti `W_hh` viene applicata a **ogni** passo temporale. Il gradiente rispetto allo stato iniziale è, letteralmente, una potenza esatta di un'unica matrice:

$$\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^{T} J_{\text{ricorrente}} = J_{\text{ricorrente}}^{\,T}$$

Due conseguenze, entrambe più severe che nel caso *feedforward*:

1. **Nessuna possibilità di compensazione fra strati.** In una rete profonda, strati diversi possono imparare Jacobiane diverse che in parte si bilanciano a vicenda. In una RNN è la stessa identica trasformazione ripetuta: se il suo raggio spettrale è `< 1` (o `> 1`), **ogni** passo temporale contrae (o amplifica) nella stessa identica direzione, senza scampo.
2. **`T` è tipicamente molto più grande di `L`.** Il numero di strati di una rete profonda sta nell'ordine delle decine-centinaia; il numero di passi temporali su cui si "srotola" una RNN per una sequenza lunga sta facilmente nell'ordine delle centinaia-migliaia. Lo stesso raggio spettrale, applicato a un esponente molto più grande, dà un risultato molto più estremo:

| | esponente | ρ^esponente (con ρ = 0,9791 di sopra) |
| --- | ---: | ---: |
| rete profonda, L=50 strati | 50 | `0,348` |
| RNN, T=200 passi | 200 | `0,0147` |
| RNN, T=500 passi | 500 | `2,63 × 10⁻⁵` |
| RNN, T=1000 passi | 1000 | `6,92 × 10⁻¹⁰` |

> 💡 Con lo **stesso** raggio spettrale (0,9791, che pure è molto vicino a 1), una rete profonda a 50 strati mantiene ancora un terzo del segnale originale; una RNN srotolata su una sequenza di 1000 token lo riduce a un miliardesimo. È esattamente perché l'attention (§2.6) dà accesso diretto a ogni posizione precedente **senza** una catena di moltiplicazioni ripetute — la ragione strutturale, oltre alla parallelizzabilità, per cui i Transformer hanno soppiantato le RNN sulle sequenze lunghe.

Con il residuo `x_{ℓ+1} = x_ℓ + F(x_ℓ)`:

$$\frac{\partial x_{\ell+1}}{\partial x_\ell} = I + \frac{\partial F}{\partial x_\ell}$$

Il gradiente diventa:

$$\prod_\ell \left( I + J_\ell \right) = I + \sum_\ell J_\ell + \sum_{\ell < m} J_\ell J_m + \dots$$

L'identità garantisce un **percorso diretto** dal loss a ogni strato. Il gradiente non deve più sopravvivere a L moltiplicazioni.

**Lettura alternativa (Veit et al.):** una ResNet si comporta come un *ensemble* di 2^L percorsi di profondità variabile, dominato dai percorsi corti. Spiega anche perché rimuovere uno strato da un modello addestrato degrada poco le prestazioni.

#### Il problema della crescita della norma

Il residuo introduce però una patologia: la norma del flusso cresce con la profondità, perché ogni strato *aggiunge*. Rimedi standard:

$$W_{\text{out}} \sim \mathcal{N}\left(0, \frac{\sigma^2}{2L}\right)$$

Inizializzare le proiezioni di uscita (`W_o` e `W_down`) scalate di `1/√(2L)` mantiene la varianza del flusso residuo circa costante lungo la pila. È una riga di codice che decide se un modello da 70 strati converge o no.

---

### 3.3.4 AdamW nel dettaglio

Le equazioni complete, con correzione del bias:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \qquad \hat{m}_t = \frac{m_t}{1-\beta_1^t}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_t\right)$$

**Perché la correzione del bias.** `m_0 = 0`, quindi ai primi passi `m_t` è sottostimato di un fattore `(1−β₁^t)`. Senza correzione i primi aggiornamenti sarebbero troppo piccoli. A t=1 con β₁=0,9 la correzione vale 10×.

**Perché AdamW e non Adam.** In Adam classico il weight decay si aggiunge al gradiente (`g ← g + λθ`), quindi passa attraverso il denominatore `√v̂`: parametri con gradienti grandi ricevono *meno* decay. È un accoppiamento indesiderato. AdamW lo applica **disaccoppiato**, direttamente sui pesi. Differenza pratica misurabile su modelli grandi.

**Iperparametri standard:** `β₁=0,9`, `β₂=0,95` (più basso del 0,999 canonico — reagisce più in fretta ai cambi di regime tipici degli LLM), `ε=1e-8`, `λ=0,1`.

**Cosa non riceve weight decay:** bias, parametri di normalizzazione (γ, β) ed embedding. Decadere una scala di normalizzazione verso zero non ha senso semantico.

#### Learning rate schedule

$$\eta_t = \begin{cases}
\eta_{\max} \cdot \dfrac{t}{T_w} & t < T_w \quad \text{(warmup lineare)} \\[2ex]
\eta_{\min} + \dfrac{\eta_{\max}-\eta_{\min}}{2}\left(1 + \cos\dfrac{\pi(t - T_w)}{T - T_w}\right) & t \ge T_w \quad \text{(coseno)}
\end{cases}$$

**Perché il warmup.** All'inizio `v̂` è stimata su pochissimi campioni ed è inaffidabile; passi grandi con statistiche rumorose distruggono l'inizializzazione. Tipicamente 0,1–2% dei passi totali.

**Perché il coseno.** Passi grandi all'inizio per esplorare, piccoli alla fine per rifinire. Il decadimento finale a ~10% del massimo è empiricamente migliore che scendere a zero.

#### Perché non un metodo del second'ordine (Newton)

Un metodo del second'ordine userebbe non solo il gradiente ma anche la **Hessiana** `H` (la matrice di tutte le derivate seconde, generalizzazione della Jacobiana di §0.2 — già usata in §7.5.3) per fare un passo ottimale in un colpo solo:

$$\theta_{t+1} = \theta_t - H^{-1} \nabla L(\theta_t)$$

Vicino a un minimo, il metodo di Newton converge molto più velocemente di un metodo del prim'ordine (quadraticamente invece che linearmente): tiene conto non solo della *direzione* in cui la loss scende, ma di *quanto si curva* lungo ciascuna direzione, correggendo esattamente per l'ill-conditioning che il paragrafo successivo descrive per Adam solo in modo approssimato.

Il problema è puramente di scala. Per `N` parametri, `H` è una matrice `N × N`:

**▸ Verifica numerica.** Un modello da 7 miliardi di parametri (`N = 7·10⁹`):

| quantità | valore |
| --- | ---: |
| elementi di `H` (`N²`) | `4,9 × 10¹⁹` |
| memoria per `H` in fp32 (4 byte/elemento) | `1,96 × 10²⁰` byte ≈ **0,2 zettabyte** |
| memoria per lo stato AdamW completo (§3.2.6, 16 byte/parametro) | `1,12 × 10¹¹` byte ≈ **112 GB** |
| rapporto | **~1,75 miliardi di volte più memoria** |

Anche ignorando il costo di *invertire* `H` (`O(N³)`, ancora più proibitivo), il solo **salvare** la Hessiana di un modello da pochi miliardi di parametri richiederebbe più memoria di quanta ne esista installata su tutti i data center del mondo messi insieme. È per questo che l'intera ottimizzazione dei LLM è **first-order** (usa solo il gradiente, mai la matrice di derivate seconde): non è una scelta di qualità, è l'unica opzione computazionalmente possibile alla scala in cui si opera.

#### SGD vs Adam, il perché formale

Se il second'ordine è fuori portata, perché non il primo metodo del prim'ordine più semplice, la discesa del gradiente classica (SGD)? La risposta sta in come SGD tratta **tutte le direzioni allo stesso modo**, mentre la superficie di loss di un Transformer ha curvatura molto diversa lungo direzioni diverse (lo stesso fenomeno degli autovalori della Jacobiana visto in §3.3.3, qui applicato alla Hessiana della loss anziché allo Jacobiano dello strato).

**Il modello giocattolo del problema.** Vicino a un minimo, si approssima la loss con una forma quadratica con curvature (autovalori di `H`) molto diverse lungo due direzioni, `λ_1=100` (direzione "ripida") e `λ_2=1` (direzione "piatta"):

$$L(\theta) = \tfrac{1}{2}\big(\lambda_1 \theta_1^2 + \lambda_2 \theta_2^2\big), \qquad \nabla L = (\lambda_1 \theta_1,\ \lambda_2 \theta_2)$$

SGD con learning rate fisso `η` diverge sulla direzione ripida se `η > 2/λ_1` — il learning rate **massimo utilizzabile è dettato dalla direzione più curva**, anche se quella non è affatto il problema: è la direzione piatta a richiedere più passi per essere percorsa, e non c'è modo di velocizzarla senza violare il vincolo di stabilità sull'altra.

**▸ Verifica numerica.** Partendo da `θ=(1,1)`, SGD con `η=1,9/λ_1` (appena sotto il limite di stabilità) contro Adam (iperparametri standard, §3.3.4):

| passo | `θ_1` (ripida) — SGD | `θ_2` (piatta) — SGD | `θ_1` — Adam | `θ_2` — Adam |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1,000 | 1,000 | 1,000 | 1,000 |
| 10 | 0,349 | 0,825 | 0,180 | 0,180 |
| 50 | 0,0052 | 0,383 | −0,055 | −0,055 |
| 200 | ~0 | 0,0216 | 0,000018 | 0,000018 |

Con SGD, la direzione ripida (`θ_1`) converge quasi subito, ma la direzione piatta (`θ_2`) è ancora a `0,0216` dopo 200 passi — bloccata dallo stesso learning rate che deve restare piccolo per non far divergere l'altra direzione. Con Adam, **le due colonne sono identiche a ogni passo**: dividendo il gradiente di ciascun parametro per la radice della sua varianza recente (`\hat m_t / \sqrt{\hat v_t}`, §3.3.4), Adam riscala automaticamente il passo per-parametro in modo (approssimativamente) inversamente proporzionale alla curvatura locale — normalizzando l'avanzamento indipendentemente da quanto ripida o piatta sia la direzione, invece di essere vincolato dalla peggiore delle due.

Questo è, in sostanza, un **precondizionamento diagonale**: un'approssimazione economica (solo statistiche per-parametro, `O(N)` invece di `O(N²)`) di ciò che il termine `H⁻¹` di Newton farebbe esattamente. Adam non conosce la vera curvatura della loss — la stima grezzamente dalla grandezza recente dei gradienti — ma anche questa approssimazione economica basta a evitare il collo di bottiglia strutturale di SGD sulle direzioni piatte, che sui Transformer (con la loro superficie fortemente anisotropa, §3.3.3) sono la norma piuttosto che l'eccezione.

---

### 3.3.5 Stabilità numerica: i problemi reali

#### Softmax stabile

Calcolare `e^z` con z = 800 produce `inf`. Si sfrutta l'invarianza per traslazione:

$$\text{softmax}(z)_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$

L'esponente massimo diventa 0, `e^0 = 1`. Nessun overflow possibile. **Tutte** le implementazioni fanno questo.

#### Log-sum-exp

Per la loss serve `log Σ e^{z_j}`, calcolato come:

$$\text{LSE}(z) = \max(z) + \log\sum_j e^{z_j - \max(z)}$$

E la cross-entropy diventa `L = LSE(z) − z_y`, senza mai materializzare le probabilità.

#### bf16 vs fp16

| Formato | Esponente | Mantissa | Range | Precisione relativa |
|---|---|---|---|---|
| fp32 | 8 bit | 23 bit | ±3,4e38 | ~7 cifre |
| fp16 | 5 bit | 10 bit | ±65504 | ~3 cifre |
| **bf16** | **8 bit** | **7 bit** | **±3,4e38** | **~2 cifre** |

bf16 ha lo **stesso range di fp32** con meno precisione. Per il deep learning è il compromesso giusto: i gradienti hanno range dinamico enorme (1e-8 … 1e3) ma non richiedono molte cifre significative. Con fp16 serve il *loss scaling* (moltiplicare la loss per 2^k prima del backward per evitare underflow dei gradienti); con bf16 non serve. È il motivo per cui bf16 ha soppiantato fp16 nel training.

#### Cosa resta in fp32

Anche in mixed precision, alcune operazioni restano a piena precisione perché accumulano molti termini:

- accumulatori delle matmul (le tensor core lo fanno in hardware)
- statistiche di LayerNorm/RMSNorm
- la softmax finale e la loss
- gli stati dell'ottimizzatore e la copia master dei pesi

---

### 3.3.6 Inizializzazione

L'obiettivo: mantenere la varianza delle attivazioni costante attraverso gli strati al passo 0.

Per uno strato lineare con `n_in` ingressi e attivazione lineare/tanh (**Xavier/Glorot**):

$$\text{Var}(W) = \frac{2}{n_{in} + n_{out}}$$

Per ReLU-like, che azzera metà delle attivazioni (**He/Kaiming**):

$$\text{Var}(W) = \frac{2}{n_{in}}$$

Nei Transformer si usa tipicamente `N(0, 0.02²)` per tutte le matrici, **tranne** le proiezioni di uscita dei residui, scalate di `1/√(2L)` come discusso in 11.3.

**Perché non zero:** simmetria. Tutti i neuroni riceverebbero gradienti identici e resterebbero identici per sempre.
**Perché non troppo grande:** attivazioni esplosive, softmax saturata, gradienti nulli.


---
