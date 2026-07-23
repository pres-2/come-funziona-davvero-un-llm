# Come funziona davvero un LLM

**Guida passo passo, dalla costruzione all'inferenza — spiegata da zero, matematicamente completa, con un modello giocattolo tracciato a mano dall'inizio alla fine.**

Ogni capitolo alterna due registri: la **teoria** (valida per qualunque modello linguistico) e le sezioni **▸ Il nostro modello**, dove lo stesso concetto viene applicato a un LLM giocattolo — vocabolario di 12 token, `d_model = 4`, 2 teste di attention, 4 esperti MoE — seguito dall'input fino alla loss. Ogni numero è stato calcolato ed eseguito, non stimato a occhio.

---

## Come leggerla

- **Parti davvero da zero, anche matematicamente:** comincia dal [capitolo 0](chapters/00-prerequisiti-matematici.md) — prodotto scalare, gradiente, entropia, spiegati con esempi piccoli e verificabili a mano. Poi segui i capitoli 1–12 in ordine, con carta e penna sulle sezioni ▸.
- **La matematica di base ti è già familiare:** salta il capitolo 0, parti dal [capitolo 1](chapters/01-lidea-di-fondo.md).
- **Conosci già le basi del funzionamento di un LLM:** leggi solo la teoria (salta le sezioni ▸), poi vai ai capitoli 13, 14 e 21.
- **Lavori su sistemi/infrastruttura:** 14 → 18 → 19 → 20. L'intensità aritmetica (§14.5) è il concetto che spiega quasi tutto il resto.
- **Ti interessano i modelli di ragionamento:** il [capitolo 17](chapters/17-i-reasoning-model-ragionare-al-momento-dellinferenza.md) è autoconsistente, ma leggi prima il 16 per l'RL.
- **Devi rispondere a domande difficili:** il [capitolo 21](chapters/21-le-domande-difficili.md) è scritto esattamente per quello.

---

## Indice

### Parte 0 — Prerequisiti matematici

| | |
|---|---|
| 0 | [Prerequisiti matematici](chapters/00-prerequisiti-matematici.md) — vettori e prodotto scalare · gradiente e discesa del gradiente · regola della catena · Jacobiana · entropia e cross-entropy |

### Parte I — Il percorso di un token

| | |
|---|---|
| 1 | [L'idea di fondo](chapters/01-lidea-di-fondo.md) — cosa fa davvero un LLM, il modello che seguiremo |
| 2 | [I dati](chapters/02-i-dati-cosa-serve-e-in-che-proporzioni.md) — composizione del corpus, legge di scala |
| 3 | [Tokenizzazione](chapters/03-tokenizzazione-dal-testo-ai-numeri.md) — BPE · WordPiece · Unigram · glitch token |
| 4 | [Embedding](chapters/04-embedding-dai-numeri-allo-spazio-semantico.md) — spazio semantico · sovrapposizione |
| 5 | [Posizione](chapters/05-posizione-dire-al-modello-dove-si-trova-ogni-parola.md) — sinusoidale · RoPE |
| 6 | [Self-attention](chapters/06-self-attention-far-comunicare-i-token.md) — Q/K/V · √d_k · maschera causale · multi-head · GQA |
| 7 | [Residui e normalizzazione](chapters/07-connessioni-residue-e-normalizzazione.md) — perché sommare · LayerNorm vs RMSNorm |
| 8 | [Il feed-forward](chapters/08-il-feed-forward-dove-sta-la-conoscenza.md) — SwiGLU · memoria chiave-valore · **MoE** |
| 9 | [Il blocco Transformer](chapters/09-il-blocco-transformer-mettere-tutto-insieme.md) — la pila completa |
| 10 | [L'uscita](chapters/10-luscita-dal-vettore-alla-parola.md) — unembedding · weight tying |
| 11 | [Il campionamento](chapters/11-il-campionamento-scegliere-il-token.md) — temperature · top-k · top-p |
| 12 | [Addestramento](chapters/12-addestramento-come-il-modello-impara.md) — cross-entropy · backprop · AdamW |

### Parte II — Perché è fatto così

| | |
|---|---|
| 13 | [Le scelte architetturali](chapters/13-le-scelte-architetturali-e-le-alternative.md) — encoder/decoder · profondità vs larghezza · SSM e alternative |
| 14 | [Il conto esatto](chapters/14-il-conto-esatto-dimensioni-parametri-flop.md) — forme dei tensori · 6N · MFU · intensità aritmetica |
| 15 | [La matematica dell'addestramento](chapters/15-la-matematica-delladdestramento-per-esteso.md) — derivate · perché √d_k · residui · AdamW |

### Parte III — Dal modello all'assistente

| | |
|---|---|
| 16 | [SFT e RLHF](chapters/16-dopo-il-pre-training-sft-e-rlhf.md) — Bradley-Terry · PPO · derivazione di DPO |
| 17 | [I reasoning model](chapters/17-i-reasoning-model-ragionare-al-momento-dellinferenza.md) — test-time compute · ORM/PRM · MCTS · GRPO · DeepSeek-R1 |

### Parte IV — Far girare il modello

| | |
|---|---|
| 18 | [Inferenza](chapters/18-inferenza-cosa-succede-quando-scrivi-un-prompt.md) — prefill vs decode |
| 19 | [Ottimizzazioni](chapters/19-ottimizzazioni-pratiche-dellinferenza.md) — KV cache · FlashAttention · speculative decoding |
| 20 | [Infrastruttura](chapters/20-infrastruttura-lhardware-e-il-calcolo-distribuito.md) — GPU · i 5 parallelismi · serving · quantizzazione |

### Parte V — Approfondimenti

| | |
|---|---|
| 21 | [Le domande difficili](chapters/21-le-domande-difficili.md) — ~25 domande su architettura, matematica, comportamento, costi |
| 22 | [Codice](chapters/22-codice-dal-minimo-al-moderno.md) — GPT-2 · RoPE/GQA/SwiGLU · calcolatore di budget · introspezione |
| 23 | [Valutare un modello](chapters/23-valutare-un-modello-cosa-si-misura-e-cosa-sfugge.md) — metriche · contaminazione · interpretabilità · sicurezza |
| 24 | [Cosa un LLM non può fare](chapters/24-cosa-un-llm-non-puo-fare-e-perche.md) |
| 25 | [Glossario](chapters/25-glossario.md) |
| — | [Il quadro in una pagina](chapters/99-quadro-in-una-pagina.md) — sintesi finale |

---

## Una mappa dei contenuti futuri

Il file [`mappa-contenuti-llm.md`](mappa-contenuti-llm.md) analizza capitolo per capitolo cosa manca ancora per una comprensione matematica completa (ALiBi, RAG, LoRA/QLoRA, multimodalità, agenti, e altro), con priorità indicative. Utile se vuoi contribuire.

## Struttura del repository

```
.
├── README.md                    questo file
├── mappa-contenuti-llm.md       analisi dei contenuti mancanti/proponibili
├── chapters/                    un file markdown per capitolo
│   ├── 00-prerequisiti-matematici.md
│   ├── 01-lidea-di-fondo.md
│   ├── ...
│   └── 99-quadro-in-una-pagina.md
└── assets/
    └── diagrams/                14 diagrammi SVG standalone, colori fissi
        ├── scatola-nera.svg
        ├── blocco-transformer.svg
        └── ...
```

Le formule matematiche usano la sintassi LaTeX (`$$...$$` per display, `` $...$ `` inline), renderizzata nativamente da GitHub. Tabelle, calcoli passo-passo e diagrammi di flusso sono Markdown puro (GFM); i diagrammi strutturali (il blocco Transformer, MoE, il flusso prefill/decode, i parallelismi, ecc.) sono file SVG standalone in `assets/diagrams/`.

## Licenza

Il contenuto è distribuito con licenza [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.it): puoi condividerlo e adattarlo liberamente, anche per usi commerciali, a condizione di attribuire la fonte e di distribuire eventuali opere derivate con la stessa licenza.
