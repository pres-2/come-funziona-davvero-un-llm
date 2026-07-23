[← Indice](../README.md)

---

## Il quadro in una pagina

```
TESTO
  ↓  tokenizzazione (BPE)
ID INTERI
  ↓  matrice di embedding
VETTORI  [T, d]
  ↓  informazione posizionale (RoPE)
VETTORI POSIZIONATI
  ↓
  ┌─── × N blocchi ──────────────────┐
  │  norm → attention  → + residuo   │  ← i token comunicano
  │  norm → feed-fwd   → + residuo   │  ← ogni token elabora
  └──────────────────────────────────┘
  ↓  norm finale
  ↓  proiezione su vocabolario
LOGIT  [V]
  ↓  softmax (con temperature)
PROBABILITÀ
  ↓  campionamento
TOKEN SUCCESSIVO ──┐
  ↑                │
  └────────────────┘  (autoregressione)
```

Sei idee da portare via:

1. **Il compito è uno solo** — predire il token successivo. Tutto il resto è conseguenza.
2. **Due operazioni alternate** — l'attention mescola informazione fra token, il feed-forward la elabora per ciascun token. Ripetute decine di volte.
3. **Il flusso residuo è un canale condiviso** — i blocchi non si passano il testimone, scrivono per addizione su una lavagna comune. È la chiave per capire perché la pila funziona ed è così robusta.
4. **L'architettura ha vinto per ragioni pratiche, non teoriche** — decoder-only perché produce più segnale per unità di calcolo; Transformer perché si riduce a moltiplicazioni matriciali, cioè a ciò che le GPU fanno meglio.
5. **Prefill e decode sono mondi diversi** — il primo è limitato dal calcolo, il secondo dalla banda di memoria. Quasi ogni scelta di ottimizzazione, prezzo e latenza discende da questa asimmetria.
6. **Il calcolo si può spendere in due momenti** — in addestramento (una volta, ammortizzato per sempre) o in inferenza (ogni richiesta, ma senza ri-addestrare). I reasoning model sono la scoperta che il secondo asse funziona quanto il primo.
