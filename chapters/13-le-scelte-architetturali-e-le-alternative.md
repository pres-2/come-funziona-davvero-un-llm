[← Indice](../README.md)

---

## 13. Le scelte architetturali e le alternative

Finora abbiamo visto *cosa* fa ogni componente. Questa sezione spiega **perché è organizzato in quel modo** e quali alternative esistono.

---

### 13.1 Encoder, decoder, encoder-decoder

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

```
INPUT  → [Encoder: bidirezionale] ──┐
                                    │  K, V
                                    ▼
OUTPUT ← [Decoder: causale + cross-attention]
                                    ▲
                                    │  Q
```

**Il vantaggio teorico:** l'input viene compreso senza il vincolo causale, il che ha senso — quando traduci una frase, la leggi tutta prima di iniziare.

**Perché si usa meno:** più complesso, e nella pratica un decoder-only abbastanza grande recupera il divario semplicemente mettendo l'input nel prompt. Sopravvive in nicchie con separazione netta input/output (traduzione specializzata, alcuni modelli speech-to-text).

| | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| **Attention** | Bidirezionale | Causale | Bidir. + causale + cross |
| **Obiettivo** | Masked LM | Next-token | Denoising / seq2seq |
| **Genera testo** | No | Sì | Sì |
| **Uso tipico** | Comprensione, embedding | Tutto | Traduzione |

---

### 13.2 Le scelte dimensionali e da dove vengono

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

### 13.3 Le alternative al Transformer

Il difetto strutturale dell'attention (§6) è il **costo quadratico**: `O(T²)` in calcolo e memoria. Raddoppiare il contesto quadruplica il lavoro. Ecco le direzioni di ricerca principali.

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

> **Nota di prospettiva:** il Transformer resiste dal 2017 non perché sia ottimale in astratto, ma perché è **eccezionalmente adatto all'hardware**: quasi tutto si riduce a grandi moltiplicazioni matriciali, esattamente ciò che le GPU fanno meglio. Un'architettura migliore sulla carta ma peggiore da mappare su hardware parallelo perde nella pratica.

---

---
