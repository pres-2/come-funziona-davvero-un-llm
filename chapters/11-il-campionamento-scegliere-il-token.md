[← Indice](../README.md)

---

## 11. Il campionamento: scegliere il token

Abbiamo una distribuzione. Ora bisogna estrarne un token.

### Greedy

Prendi sempre l'argmax. Deterministico, ma tende a testo ripetitivo e piatto.

### Temperature

Si riscalano i logit prima della softmax:

$$P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

- `T → 0⁺`: il termine col logit massimo domina → distribuzione degenere sull'argmax (è il greedy)
- `T = 1`: distribuzione nativa del modello
- `T → ∞`: distribuzione uniforme sul vocabolario, testo casuale

**Nota sottile:** `T > 1` non "rende il modello più creativo" in senso utile — appiattisce la distribuzione includendo token che il modello considera improbabili *per buone ragioni*. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.

### Top-k

Considera solo i k token più probabili, azzera il resto, rinormalizza. Impedisce di pescare code assurde.

### Top-p (nucleus)

Considera il più piccolo insieme di token la cui probabilità cumulata raggiunge `p` (es. 0,9).

**Perché è meglio di top-k.** La forma della distribuzione varia enormemente da contesto a contesto:

- Dopo "La capitale della Francia è", la distribuzione è appuntita: un token ha 0,95. Con top-k=50 si includono 49 token assurdi, che a temperatura alta possono essere pescati.
- Dopo "Ieri ho visto un", la distribuzione è piatta: mille token sono plausibili. Con top-k=50 si tronca arbitrariamente la creatività.

Top-p è **adattivo**: prende quanti token servono a coprire massa `p`. La distribuzione decide da sé quanto ampia debba essere la scelta.

**Varianti recenti:** *min-p* (soglia relativa al token più probabile: tieni i token con `P > p_min × P_max`), che si comporta meglio a temperature alte; *typical sampling*, che seleziona in base alla vicinanza all'entropia della distribuzione.

### Repetition penalty

Riduce i logit dei token già emessi, per contrastare i loop.

---

### ▸ Il nostro modello — le strategie a confronto

**Greedy** → sempre `␣latt`.

**Temperature:**


| T | ␣latt | ␣gatt | ␣cagn | |
| --- | ---: | ---: | ---: | --- |
| 0.5 | 0.234 | 0.224 | 0.175 | _più appuntita_ |
| **1.0** | **0.159** | **0.155** | **0.137** | _nativa_ |
| 1.5 | 0.132 | 0.130 | 0.120 | _più piatta_ |

> 💡 T → 0 tende all'argmax, T → ∞ all'uniforme. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.



**Top-p = 0.9.** Guardando la colonna cumulata della tabella precedente, servono **10 token** per raggiungere 0.9. La distribuzione è piatta perché il modello è molto incerto — con un solo strato non poteva essere altrimenti.

---
