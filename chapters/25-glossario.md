[← Indice](../README.md)

---

## 25. Glossario

| Termine | Significato |
|---|---|
| **Token** | Unità minima di testo processata; tipicamente un pezzo di parola |
| **Embedding** | Vettore denso che rappresenta un token |
| **d_model / hidden size** | Dimensione dei vettori interni al modello |
| **Logit** | Punteggio grezzo pre-softmax, uno per token del vocabolario |
| **Softmax** | Trasforma punteggi in probabilità che sommano a 1 |
| **Attention** | Meccanismo con cui i token si scambiano informazione pesata |
| **Head** | Un canale di attention indipendente |
| **Maschera causale** | Impedisce a un token di vedere quelli successivi |
| **FFN / MLP** | Rete densa che elabora ogni token individualmente |
| **Flusso residuo** | Il vettore che attraversa la rete, arricchito a ogni blocco |
| **Contesto** | Numero massimo di token che il modello può considerare |
| **KV cache** | Memoria delle Key/Value già calcolate, per accelerare la generazione |
| **Temperature** | Parametro che regola la casualità del campionamento |
| **Perplexity** | `e^loss` — misura di incertezza del modello |
| **Pre-training** | Addestramento iniziale sulla predizione del token successivo |
| **SFT** | Fine-tuning su coppie istruzione-risposta curate |
| **RLHF / DPO** | Tecniche di allineamento alle preferenze umane |
| **Quantizzazione** | Riduzione della precisione numerica dei pesi |
| **Emergenza** | Capacità che compaiono oltre una certa scala, non presenti prima |
| **Prefill** | Fase in cui il prompt viene elaborato tutto in parallelo |
| **Decode** | Fase di generazione, un token alla volta, sequenziale |
| **TTFT** | *Time to first token* — latenza del prefill |
| **TPOT** | *Time per output token* — velocità del decode |
| **Compute-bound** | Limitato dalla potenza di calcolo disponibile |
| **Memory-bound** | Limitato dalla velocità di lettura dalla memoria |
| **Decoder-only** | Architettura con sola attention causale; standard degli LLM |
| **Encoder-only** | Architettura bidirezionale (BERT); comprende, non genera |
| **Cross-attention** | Attention con Query dal decoder e Key/Value dall'encoder |
| **MoE** | *Mixture of Experts* — molti FFN, pochi attivi per token |
| **Router** | Rete che sceglie quali esperti attivare in un MoE |
| **Parametri attivi** | Quanti parametri partecipano davvero a un singolo token |
| **GQA / MQA** | Varianti di attention che condividono K/V per ridurre la cache |
| **SSM** | *State Space Model* (Mamba) — alternativa ricorrente all'attention |
| **Batching** | Servire più richieste insieme per ammortizzare la lettura dei pesi |
| **Test-time compute** | Calcolo speso in inferenza anziché in addestramento |
| **CoT** | *Chain-of-Thought* — ragionamento esplicito prima della risposta |
| **ORM / PRM** | Verificatori del risultato / del processo di ragionamento |
| **GRPO** | Variante di PPO che usa la media del gruppo come baseline |
| **Self-consistency** | Generare N risposte e prendere la maggioranza |
| **Distillazione** | Trasferire il comportamento da un modello grande a uno piccolo |
| **Soft target** | La distribuzione completa del teacher, non solo il token scelto |
| **Attention sink** | Il primo token che raccoglie attenzione residua |
| **Glitch token** | Token nel vocabolario quasi assente nei dati, con embedding casuale |
| **Sovrapposizione** | Più feature che condividono le stesse dimensioni |
| **Logit lens** | Applicare l'unembedding alle attivazioni intermedie |
| **Prompt injection** | Istruzioni ostili inserite in contenuto che il modello elabora |

---
