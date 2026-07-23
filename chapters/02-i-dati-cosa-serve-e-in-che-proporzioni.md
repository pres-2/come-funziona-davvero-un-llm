[← Indice](../README.md)

---

## 2. I dati: cosa serve e in che proporzioni

I modelli moderni vengono addestrati su **10¹²–10¹³ token** (migliaia di miliardi): web, libri, codice sorgente, articoli scientifici, documentazione.

La composizione della miscela non è neutra — **determina le competenze del modello**. Due osservazioni empiriche importanti:

- Aggiungere **codice** migliora il ragionamento anche su compiti non di programmazione. L'ipotesi è che il codice sia testo con struttura logica esplicita e verificabile, e che il modello ne assorba i pattern di composizione.
- Il **testo duplicato** viene memorizzato anziché generalizzato: la deduplicazione è una delle leve di qualità più efficaci a parità di volume.

### La legge di scala

Una scoperta empirica importante (Hoffmann et al., 2022 — i cosiddetti "risultati Chinchilla"): per un dato budget di calcolo, esiste un rapporto ottimale fra **parametri del modello** e **token di addestramento**. La regola pratica emersa era circa **20 token per parametro**.

Un modello troppo grande addestrato su pochi dati spreca capacità; un modello piccolo con troppi dati satura. In pratica oggi si addestra ben oltre quel rapporto, perché conta anche il costo dell'inferenza — un modello più piccolo e ben addestrato è più economico da servire per anni.

---
