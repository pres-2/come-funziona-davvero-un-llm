[← Indice](../README.md)

---

## 10. L'uscita: dal vettore alla parola

### Proiezione finale

Dopo l'ultimo blocco e la normalizzazione finale, il vettore va convertito in una distribuzione di probabilità su tutto il vocabolario:

$$\mathbf{z} = W_U \, h_{\text{final}} \in \mathbb{R}^{V}$$

`W_U` ha dimensione `[V, d]`. Il risultato `z` è il vettore dei **logit**: un punteggio grezzo, non normalizzato, per ogni token del vocabolario.

**Weight tying.** Spesso `W_U` è vincolata a essere la trasposta della matrice di embedding `E`. Risparmia `V × d` parametri e ha senso concettualmente: la stessa geometria che descrive i token in ingresso li descrive in uscita. Il logit di ogni token diventa il **prodotto scalare fra lo stato finale e l'embedding di quel token** — cioè "quanto lo stato punta nella direzione di questo token".

### Da logit a probabilità

$$P(x_t = i) = \text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

---

### ▸ Il nostro modello — unembedding


| | |
| --- | ---: |
| _h_final = [1.440, −0.212, 1.273, 0.512]  —  prodotto scalare con ogni embedding_ | |
| logit(␣latt) = 1.440(0.1) + (−0.212)(0.0) + 1.273(0.9) + 0.512(0.2) | `+1.392` |
| logit(␣gatt) = 1.440(0.9) + (−0.212)(−0.1) + 1.273(0.0) + 0.512(0.1) | `+1.368` |
| logit(␣pan)  = 1.440(0.0) + (−0.212)(0.0) + 1.273(0.8) + 0.512(0.3) | `+1.172` |
| logit(␣bev)  = 1.440(−0.2) + (−0.212)(0.9) + 1.273(0.3) + 0.512(−0.1) | `−0.148` |



Softmax su tutti i 12 token del vocabolario:


| token | logit | P | cumulata |
| --- | ---: | ---: | ---: |
| **␣latt** ★ | +1.392 | 0.1589 | 0.159 |
| ␣gatt | +1.368 | 0.1552 | 0.314 |
| ␣cagn | +1.245 | 0.1373 | 0.451 |
| ␣pan | +1.172 | 0.1275 | 0.579 |
| il | +0.574 | 0.0702 | 0.649 |
| o | +0.461 | 0.0627 | 0.712 |
| e | +0.410 | 0.0595 | 0.771 |
| ino | +0.400 | 0.0590 | 0.830 |
| a | +0.359 | 0.0566 | 0.887 |
| `⟨bos⟩` | 0.000 | 0.0395 | 0.926 |
| `⟨eos⟩` | 0.000 | 0.0395 | 0.966 |
| ␣bev | −0.148 | 0.0341 | 1.000 |

★ **␣latt** in cima. Ma **␣pan** è subito dietro: entrambi sono cibi, e con 4 dimensioni il modello non ha modo di sapere che *bere* richiede un liquido. **␣bev** ha la probabilità più bassa: una radice verbale non si ripete subito.



**Il modello mette `␣latt` in cima.** Con un solo strato e pesi scelti a mano è in parte fortuna, ma la catena causale è quella giusta:


> **attention** — porta ␣gatt dentro il vettore di ␣bev
> ↓
> **router** — riconosce il contesto e sceglie l'esperto *cibo*
> ↓
> **esperto** — scrive +0.486 sulla dimensione cibo
> ↓
> **unembedding** — ␣latt e ␣pan hanno dim2 alta → logit alti

> 💡 La catena causale che porta alla predizione corretta, tracciabile end-to-end.



Nota che `␣pan` (0.128) è subito dietro `␣latt` (0.159): entrambi sono cibi, il modello non ha elementi per distinguerli. Ed è **corretto** che sia così — "il gatto beve pane" è agrammaticale, ma serve la nozione che *bere* richiede un liquido, e a un modello con 4 dimensioni non la si può chiedere.

Nota anche che `␣bev` ha la probabilità **più bassa**: il modello ha imparato che una radice verbale non si ripete subito. È l'unico logit negativo.

---
