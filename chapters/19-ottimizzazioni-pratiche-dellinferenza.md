[← Indice](../README.md)

---

## 19. Ottimizzazioni pratiche dell'inferenza

### KV cache

**Il problema.** Per generare il token 101 servono le Key e Value dei token 1–100. Ricalcolarle a ogni passo significa ripetere lo stesso lavoro migliaia di volte.

**La soluzione.** Si memorizzano K e V di ogni token in ogni strato. Al passo successivo si calcolano solo quelli del token nuovo.

**Il costo.** La memoria cresce linearmente col contesto:

$$\text{memoria} = 2 \times N_{\text{strati}} \times T \times d_{kv} \times \text{byte per elemento}$$

Per un modello da 70B con contesto lungo, questo arriva facilmente a decine di GB — spesso più dei pesi del modello stessi. È il motivo per cui esistono GQA e MQA (§6).

### FlashAttention

La matrice di attention `[T, T]` per T = 32.000 avrebbe un miliardo di elementi. Scriverla e rileggerla dalla memoria della GPU è il vero collo di bottiglia — non i FLOP.

FlashAttention riorganizza il calcolo a blocchi che stanno nella memoria veloce on-chip (SRAM), calcolando la softmax in modo incrementale. **Non materializza mai la matrice completa.** Stesso risultato matematico, molte volte più veloce e con memoria lineare in T.

### Quantizzazione

Ridurre la precisione numerica dei pesi: da fp16 (16 bit) a int8 o int4. Un modello da 70B passa da ~140 GB a ~35 GB in int4, con perdita di qualità contenuta se si usano schemi accorti (GPTQ, AWQ, che preservano i pesi più sensibili).

### Speculative decoding

Un modello piccolo e veloce propone k token; il modello grande li verifica tutti **in un unico forward pass** (verificare è parallelizzabile, generare no). I token corretti si accettano in blocco, dal primo errore si riparte. Risultato identico al decoding normale, ma 2–3× più veloce.

### Continuous batching

Servire più richieste insieme sfrutta meglio la GPU. Invece di aspettare che l'intero batch finisca, le sequenze completate escono e nuove richieste entrano immediatamente negli slot liberi. È il meccanismo alla base di server come vLLM.

---
