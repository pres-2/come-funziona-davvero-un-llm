[← Indice](../README.md)

---

## 12. Addestramento: come il modello impara

### La funzione di perdita

Si usa la **cross-entropy**, che misura quanto la distribuzione predetta si discosta da quella reale:

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P(x_t \mid x_{<t})$$

In parole: *"prendi la probabilità che il modello ha assegnato al token che effettivamente compariva, fanne il logaritmo negativo, media su tutti i token"*.

- Modello sicuro e corretto (P ≈ 0,99) → `−log(0,99) ≈ 0,01` → perdita quasi nulla
- Modello sicuro ma sbagliato (P ≈ 0,001) → `−log(0,001) ≈ 6,9` → penalità pesante

La cross-entropy non premia solo la risposta giusta: **punisce severamente la certezza sbagliata**.

**Perché la cross-entropy e non l'errore quadratico:**

1. **Gradiente sano.** Con MSE su output softmax, `∂L/∂z` contiene un fattore `p(1−p)` che svanisce quando il modello è molto sicuro — anche se ha torto. Con la cross-entropy il gradiente è `p − y`, massimo proprio quando l'errore è grande.
2. **Interpretazione probabilistica.** Minimizzarla è esattamente la **massima verosimiglianza**.
3. **Teoria dell'informazione.** Misura i bit necessari a codificare i dati veri usando la distribuzione predetta. Minimizzarla è comprimere. **Un LLM è, letteralmente, un compressore del suo corpus.**

**Perplexity.** Metrica derivata: `PPL = e^L`. Si interpreta come "fra quanti token equiprobabili il modello sta effettivamente scegliendo".

### Backpropagation

1. **Forward pass** — l'input attraversa la rete, si calcola la perdita
2. **Backward pass** — via regola della catena si calcola `∂L/∂w` per ogni parametro: *quanto la perdita cambierebbe se muovessi leggermente questo peso*
3. **Update** — si aggiornano i pesi nella direzione che riduce la perdita

**La semplificazione elegante.** Combinando softmax e cross-entropy, il gradiente sui logit è:

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = \text{target}]$$

**Probabilità predetta meno probabilità vera.** Nient'altro. Per questo i framework implementano `cross_entropy` fusa con la softmax: è numericamente più stabile e computazionalmente banale. Le derivate di tutti gli altri componenti sono in §15.1.

### L'ottimizzatore

**AdamW** è lo standard. Mantiene per ogni parametro due medie mobili:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \qquad \text{(momento: direzione media recente)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \qquad \text{(varianza: quanto oscilla)}$$

$$w_{t+1} = w_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda w_t$$

L'effetto: parametri con gradienti stabili ricevono passi ampi; parametri con gradienti rumorosi ricevono passi cauti. L'ultimo termine (`weight decay`) tira i pesi verso zero, contrastando l'overfitting. Dettagli completi in §15.4.

### Dettagli pratici che fanno la differenza

- **Learning rate schedule.** Un *warmup* iniziale evita di distruggere i pesi casuali nei primi passi; poi un decadimento coseno porta gradualmente il learning rate quasi a zero.
- **Gradient clipping.** Se la norma del gradiente supera una soglia, la si riscala. Previene che un batch anomalo mandi in divergenza l'addestramento.
- **Mixed precision.** Calcoli in bf16 con accumulo dei pesi in fp32: dimezza memoria e raddoppia velocità.
- **Batch grandi.** Milioni di token per passo, aggregati su migliaia di GPU. Riduce il rumore della stima del gradiente.
- **Parallelismo.** Data, tensor e pipeline parallel combinati (§20.2).

---

### ▸ Il nostro modello — la loss e il gradiente

Il token corretto era `␣latt`, a cui il modello ha dato `P = 0.159`.

$$\mathcal{L} = -\log(0.159) = 1.839 \qquad \text{PPL} = e^{1.839} = 6.29$$

Il modello sta scegliendo con l'incertezza di un dado a ~6 facce. Con 12 token nel vocabolario, è già meglio del caso puro (che darebbe PPL = 12) — ragionevole per un modello a un solo strato con pesi inventati.


| token | p | y | p − y | |
| --- | ---: | ---: | ---: | --- |
| ␣gatt | 0.1552 | 0 | **+0.1552** | abbassa |
| ␣cagn | 0.1373 | 0 | **+0.1373** | abbassa |
| **␣latt** | 0.1589 | 1 | **−0.8411** | **ALZA, molto** |
| ␣pan | 0.1275 | 0 | **+0.1275** | abbassa |
| il | 0.0702 | 0 | +0.0702 | |
| … | … | … | **somma = 0.000000** | |

> 💡 La somma dei gradienti è **sempre** zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.



La somma è **sempre** esattamente zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.

Il gradiente risale poi attraverso tutta la rete — unembedding, RMSNorm, residui, MoE (solo gli esperti attivati!), attention, RoPE, embedding — e ogni peso si muove di un passo nella direzione che ridurrebbe questa loss.

**Ripeti su 2.000.000.000.000 di token.** Non c'è altro. Ciò che chiamiamo "conoscenza del mondo" è il punto fisso di questo processo, iterato migliaia di miliardi di volte.

---

### ▸ Il quadro completo del nostro modello

Abbiamo attraversato l'intera architettura. Ecco le forme di ogni tensore lungo il percorso:


| tensore | shape | note |
| --- | :---: | --- |
| testo | `` | "il gatto beve" |
| ID token | `[T=5]` | dopo BPE |
| vettori | `[5, 4]` | lookup in E [12, 4] |
| X ruotata | `[5, 4]` | RoPE su Q e K |
| Q, K, V | `[5, 2] ×2` | una coppia per testa |
| punteggi | `[5, 5]` | QUADRATICO in T |
| pesi attention | `[5, 5]` | maschera + softmax |
| attn out | `[5, 4]` | concat delle teste |
| + residuo | `[5, 4]` |  |
| MoE out | `[5, 4]` | top-2 di 4 esperti |
| + residuo, RMSNorm | `[5, 4]` |  |
| logit | `[12]` | solo ultima riga |
| probabilità | `[12]` | softmax |
| un token | `` | campionamento |

> 💡 Due forme sono i colli di bottiglia dei modelli reali: **[T, T]** dei punteggi (4,3 GB per strato con T=8192) e **[T, V]** dei logit. Ogni ottimizzazione del manuale attacca una delle due.



Due forme meritano attenzione perché sono i colli di bottiglia dei modelli veri:

- **`[T, T]`** dei punteggi — con T=8192 e 32 teste in bf16 sono 4,3 GB **per strato**. È ciò che FlashAttention elimina (§19).
- **`[T, V]`** dei logit — con V=128.000 sono gigabyte. Per questo in inferenza si calcolano solo per l'ultima posizione.

Tenere a mente queste forme rende leggibile tutto il resto del manuale. Ogni ottimizzazione che vedremo — GQA, KV cache, quantizzazione, PagedAttention — è un modo di rendere questi **stessi** passaggi più veloci o meno affamati di memoria. Non sono passaggi diversi.

---
