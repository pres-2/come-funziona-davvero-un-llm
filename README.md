# Come funziona davvero un LLM

**Guida passo passo, dalla costruzione all'inferenza — spiegata da zero, matematicamente completa, con un modello giocattolo tracciato a mano dall'inizio alla fine.**

Ogni capitolo alterna due registri: la **teoria** (valida per qualunque modello linguistico) e le sezioni **▸ Il nostro modello**, dove lo stesso concetto viene applicato a un LLM giocattolo — vocabolario di 12 token, `d_model = 4`, 2 teste di attention, 4 esperti MoE — seguito dall'input fino alla loss. Ogni numero è stato calcolato ed eseguito, non stimato a occhio.

Il testo è diviso in **8 file**, uno per ciascuna macro-parte; ogni file raccoglie più capitoli numerati (visibili come sezioni `##` con la propria mini-TOC in cima al file).

---

## Come leggerla

- **Parti davvero da zero, anche matematicamente:** comincia da [00 — Prerequisiti matematici](capitoli/00-prerequisiti-matematici.md) — prodotto scalare, gradiente, entropia, con esempi piccoli e verificabili a mano. Poi segui 01 e 02 in ordine, con carta e penna sulle sezioni ▸.
- **La matematica di base ti è già familiare:** salta il file 00, parti da [01 — Dai token all'attention](capitoli/01-dai-token-allattention.md).
- **Conosci già le basi del funzionamento di un LLM:** leggi solo la teoria (salta le sezioni ▸), poi vai a [03](capitoli/03-perche-e-fatto-cosi.md) e [06](capitoli/06-domande-difficili-e-codice.md).
- **Lavori su sistemi/infrastruttura:** [03](capitoli/03-perche-e-fatto-cosi.md) → [05](capitoli/05-far-girare-il-modello.md). L'intensità aritmetica (§14.5, dentro il file 03) è il concetto che spiega quasi tutto il resto.
- **Ti interessano i modelli di ragionamento:** il capitolo 17, dentro [04 — Dal modello all'assistente](capitoli/04-dal-modello-allassistente.md), è autoconsistente ma segue naturalmente dal capitolo 16 nello stesso file.
- **Devi rispondere a domande difficili:** il capitolo 21, in cima a [06](capitoli/06-domande-difficili-e-codice.md), è scritto esattamente per quello.

---

## Indice

| File | Contenuto | Capitoli |
|---|---|---|
| [`00-prerequisiti-matematici.md`](capitoli/00-prerequisiti-matematici.md) | **Parte 0 — Prerequisiti matematici.** Vettori e prodotto scalare · gradiente e discesa del gradiente · regola della catena · Jacobiana · entropia e cross-entropy | 0 |
| [`01-dai-token-allattention.md`](capitoli/01-dai-token-allattention.md) | **Parte I.A — Dai token all'attention.** Come un testo diventa numeri e come i token comunicano fra loro: tokenizzazione (BPE), embedding, posizione (RoPE), self-attention | 1–6 |
| [`02-dal-residuo-alladdestramento.md`](capitoli/02-dal-residuo-alladdestramento.md) | **Parte I.B — Dal residuo all'addestramento.** Residui e normalizzazione, feed-forward e **MoE**, il blocco Transformer completo, l'uscita, il campionamento, l'addestramento | 7–12 |
| [`03-perche-e-fatto-cosi.md`](capitoli/03-perche-e-fatto-cosi.md) | **Parte II — Perché è fatto così.** Scelte architetturali e alternative (SSM, Mamba...) · il conto esatto di parametri e FLOP · la matematica dell'addestramento per esteso | 13–15 |
| [`04-dal-modello-allassistente.md`](capitoli/04-dal-modello-allassistente.md) | **Parte III — Dal modello all'assistente.** SFT e RLHF (Bradley-Terry, PPO, DPO) · i reasoning model (test-time compute, DeepSeek-R1, GRPO) | 16–17 |
| [`05-far-girare-il-modello.md`](capitoli/05-far-girare-il-modello.md) | **Parte IV — Far girare il modello.** Inferenza (prefill vs decode) · ottimizzazioni (KV cache, FlashAttention, speculative decoding) · infrastruttura (parallelismi, serving, quantizzazione) | 18–20 |
| [`06-domande-difficili-e-codice.md`](capitoli/06-domande-difficili-e-codice.md) | **Parte V.A — Domande difficili e codice.** ~25 domande tecniche · implementazione da GPT-2 minimo al modello moderno (RoPE/GQA/SwiGLU) | 21–22 |
| [`07-valutazione-limiti-e-glossario.md`](capitoli/07-valutazione-limiti-e-glossario.md) | **Parte V.B — Valutazione, limiti e glossario.** Metriche e contaminazione · cosa un LLM non può fare · glossario · quadro riassuntivo finale | 23–25 |

Ogni file inizia con una mini-TOC che linka direttamente ai capitoli che contiene.

---

## Una mappa dei contenuti futuri

Il file [`mappa-contenuti-llm.md`](mappa-contenuti-llm.md) analizza capitolo per capitolo cosa manca ancora per una comprensione matematica completa (ALiBi, RAG, LoRA/QLoRA, multimodalità, agenti, e altro), con priorità indicative. Utile se vuoi contribuire.

## Continuare il lavoro con un agente

La cartella [`handoff/`](handoff/) contiene tutto il necessario per riprendere il lavoro senza aver seguito la conversazione originale:

- [`handoff/riepilogo-conversazione.md`](handoff/riepilogo-conversazione.md) — cronologia di come si è arrivati allo stato attuale, decisioni prese e perché, i numeri di riferimento del modello giocattolo
- [`handoff/convenzioni-e-pipeline.md`](handoff/convenzioni-e-pipeline.md) — come sono fatte tabelle, barre, diagrammi SVG e palette colori; bug già trovati e corretti
- [`handoff/build-tools/`](handoff/build-tools/) — gli script Python usati per generare i contenuti, come riferimento

Il file [`CLAUDE.md`](CLAUDE.md) alla radice viene letto automaticamente da Claude Code all'apertura del progetto e riassume le regole da rispettare.

## Struttura del repository

```
.
├── README.md                    questo file
├── CLAUDE.md                    letto automaticamente da Claude Code all'apertura
├── mappa-contenuti-llm.md       analisi dei contenuti mancanti/proponibili
├── capitoli/                    8 file markdown, un file per macro-parte
│   ├── 00-prerequisiti-matematici.md
│   ├── 01-dai-token-allattention.md
│   ├── 02-dal-residuo-alladdestramento.md
│   ├── 03-perche-e-fatto-cosi.md
│   ├── 04-dal-modello-allassistente.md
│   ├── 05-far-girare-il-modello.md
│   ├── 06-domande-difficili-e-codice.md
│   └── 07-valutazione-limiti-e-glossario.md
├── assets/
│   └── diagrams/                14 diagrammi SVG standalone, colori fissi
│       ├── scatola-nera.svg
│       ├── blocco-transformer.svg
│       └── ...
└── handoff/                     per riprendere il lavoro senza il contesto originale
    ├── riepilogo-conversazione.md
    ├── convenzioni-e-pipeline.md
    └── build-tools/             script Python di riferimento
```

Le formule matematiche usano la sintassi LaTeX (`$$...$$` per display, `` $...$ `` inline), renderizzata nativamente da GitHub. Tabelle, calcoli passo-passo e diagrammi di flusso sono Markdown puro (GFM); i diagrammi strutturali (il blocco Transformer, MoE, il flusso prefill/decode, i parallelismi, ecc.) sono file SVG standalone in `assets/diagrams/`.

## Licenza

Il contenuto è distribuito con licenza [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.it): puoi condividerlo e adattarlo liberamente, anche per usi commerciali, a condizione di attribuire la fonte e di distribuire eventuali opere derivate con la stessa licenza.
