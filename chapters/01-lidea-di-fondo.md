[← Indice](../README.md)

---

## 1. L'idea di fondo

Un LLM (*Large Language Model*) fa **una cosa sola**: dato un testo, predice quale sia il pezzo di testo successivo più probabile.

Tutto il resto — ragionare, tradurre, scrivere codice — emerge da questa singola capacità, applicata ripetutamente su una rete abbastanza grande addestrata su abbastanza testo.


![Dall'esterno un LLM fa una cosa sola: dato del testo, produce un token. Tutto il resto è questo ciclo ripetuto.](../assets/diagrams/scatola-nera.svg)

*Dall'esterno un LLM fa una cosa sola: dato del testo, produce un token. Tutto il resto è questo ciclo ripetuto.*


Formalmente, il modello stima la probabilità:

$$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

*"Data la sequenza di token vista finora, quanto è probabile ciascun possibile token successivo?"*

La probabilità di un'intera frase si scompone come prodotto (regola della catena):

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

Questo si chiama **modello autoregressivo**: ogni token generato rientra nell'input per generare il successivo.

> **Perché funziona così bene?** Per predire bene la parola dopo "La capitale della Francia è ___" devi *sapere* la geografia. Per predire il token dopo `def fibonacci(n):` devi *capire* la ricorsione. La predizione del token successivo è un compito che, per essere risolto bene, costringe il modello a costruire rappresentazioni del mondo.

---

### Il modello che seguiremo per tutta la guida

Da qui in avanti, ogni componente viene presentato in due tempi:

1. **Perché esiste** e come funziona in generale — la teoria, valida per qualunque modello
2. **Cosa fa sui nostri numeri** — un modello giocattolo completo, che seguiamo dall'inizio alla fine

Il modello giocattolo non è una semplificazione concettuale: esegue **esattamente** gli stessi passaggi di un modello da 70 miliardi di parametri. Cambiano solo le dimensioni.

| | modello giocattolo | modello reale (7B) |
|---|---|---|
| vocabolario `V` | 12 token | 128.000 |
| dimensione `d` | 4 | 4096 |
| teste `h` | 2 | 32 |
| strati `L` | 1 | 32 |
| esperti MoE | 4 (top-2) | 64 (top-2) |

**Il compito:** completare la frase `"il gatto beve"`.

Ogni numero che leggerai è stato calcolato, non inventato. Se rifai i conti a mano, tornano.

---
