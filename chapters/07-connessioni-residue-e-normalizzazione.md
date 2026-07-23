[← Indice](../README.md)

---

## 7. Connessioni residue e normalizzazione

Due accorgimenti tecnici senza i quali reti profonde semplicemente non si addestrano.

### Connessioni residue

$$x_{\ell+1} = x_\ell + F(x_\ell)$$

Il blocco non sostituisce l'input: **aggiunge** il proprio contributo. Due benefici indipendenti.

**1. Il gradiente sopravvive.** Senza residuo, il gradiente attraverso L strati è un prodotto di L jacobiane: se la norma media è `c`, scala come `c^L`. Con c=0.9 e L=50: `0.9^50 ≈ 0.005`, svanisce. Con c=1.1: `1.1^50 ≈ 117`, esplode. La finestra utile è impossibilmente stretta.

Con il residuo la derivata diventa `I + ∂F/∂x`: l'identità garantisce un **percorso diretto** dal loss a ogni strato. Derivazione completa in §15.3.

**2. Il flusso residuo è un canale condiviso.** Poiché ogni blocco *aggiunge*, può leggere ciò che i precedenti hanno scritto senza distruggerlo. Diverse informazioni occupano sottospazi approssimativamente diversi delle d dimensioni.

È la lente più utile per capire l'intera pila: non una catena in cui ogni anello passa il testimone, ma una **lavagna comune** su cui tutti scrivono per addizione. Spiega anche perché rimuovere un singolo blocco intermedio da un modello addestrato degrada le prestazioni solo marginalmente.

### Normalizzazione

Mantiene le attivazioni in un intervallo stabile. **LayerNorm** normalizza ogni vettore rispetto a media e varianza delle sue componenti:

$$\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

**RMSNorm**, oggi preferita, omette il centraggio sulla media:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}$$

Meno operazioni, praticamente stessa qualità.

**Pre-norm vs post-norm.** Applicare la normalizzazione *prima* del sotto-modulo invece che dopo rende l'addestramento di reti molto profonde molto più stabile, perché lascia il flusso residuo "pulito". È lo standard attuale.

---

### ▸ Il nostro modello — primo residuo


| | |
| --- | ---: |
| x post-RoPE  [0.812, −0.437, 0.315, 0.025] | `norma 0.975` |
| + attn out    [0.076, 0.308, 0.064, 0.289] |  |
| = **residuo**    **[0.888, −0.129, 0.379, 0.314]** | **norma 1.023** |

> 💡 La norma cresce a ogni strato: è il comportamento normale di un'architettura additiva.



La norma è cresciuta (0.975 → 1.023). È il comportamento normale: cresce a ogni strato, spesso di un ordine di grandezza lungo tutta la rete.

---
