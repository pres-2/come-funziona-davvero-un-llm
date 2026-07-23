[← Indice](../README.md)

---

## 9. Il blocco Transformer: mettere tutto insieme

Abbiamo visto i pezzi separatamente. Un LLM è una pila di **N blocchi identici**, ciascuno dei quali combina esattamente ciò che abbiamo costruito:


![Un blocco pre-norm. Il flusso residuo (a sinistra) non viene mai interrotto: ogni sotto-modulo vi aggiunge il proprio contributo.](../assets/diagrams/blocco-transformer.svg)

*Un blocco pre-norm. Il flusso residuo (a sinistra) non viene mai interrotto: ogni sotto-modulo vi aggiunge il proprio contributo.*


Due sotto-moduli con ruoli distinti, alternati:

- **Attention** → i token *comunicano fra loro*. È dove avviene lo scambio di informazione contestuale.
- **Feed-forward** → ogni token *elabora individualmente*. È dove sta la maggior parte della conoscenza memorizzata.

Entrambi preceduti da normalizzazione e seguiti da una somma residua.

### Perché tutti i blocchi sono identici

Non c'è nessuna ragione teorica per cui il blocco 3 debba avere la stessa forma del blocco 30. Sono identici per motivi pratici:

- **Uniformità di implementazione** — un solo kernel ottimizzato, riusato N volte
- **Facilità di scala** — cambiare dimensione del modello significa cambiare un numero
- **Nessuna evidenza che l'eterogeneità aiuti** — è stata provata, senza guadagni che giustifichino la complessità

La specializzazione emerge comunque **durante l'addestramento**: strati diversi imparano ruoli diversi pur avendo forma identica.

### Cosa succede strato per strato

Non c'è una divisione netta, ma le analisi di interpretabilità indicano una progressione approssimativa:

| Profondità | Tipo di elaborazione |
|---|---|
| **Strati iniziali** | Caratteristiche superficiali: ricomposizione dei token in parole, categoria grammaticale, identità lessicale |
| **Strati intermedi** | Struttura sintattica, risoluzione dei riferimenti, recupero di fatti dal FFN, costruzione del significato di frase |
| **Strati finali** | Consolidamento verso la predizione: la rappresentazione si allinea allo spazio del vocabolario |

Lo strumento per osservarlo è la **logit lens**: applicare la testa di unembedding alle attivazioni intermedie per vedere "cosa predirebbe il modello se si fermasse qui". Tipicamente la risposta corretta emerge verso il 60–70% della profondità e poi si consolida.

---
