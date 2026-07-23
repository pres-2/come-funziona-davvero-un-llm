[← Indice](../README.md)

---

## 8. Il feed-forward: dove sta la conoscenza

### Cosa fa e perché

L'attention ha raccolto il contesto rilevante. Ora serve *elaborarlo*: applicare ciò che il modello sa. Dopo l'attention, ogni vettore token passa **indipendentemente** attraverso una piccola rete densa:

$$\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2$$

La dimensione interna è tipicamente **4× la dimensione del modello** (es. 4096 → 16384 → 4096): espandi, applica una non-linearità, comprimi.

Nessuna comunicazione fra token, a differenza dell'attention. Se l'attention è *"raccogliere il contesto rilevante"*, il FFN è *"consultare ciò che so su questo"*.

### Perché serve una non-linearità

Senza, una pila di trasformazioni lineari collasserebbe in un'unica trasformazione lineare — `W₃(W₂(W₁x)) = (W₃W₂W₁)x` — e la profondità sarebbe inutile.

| Funzione | Formula | Note |
|---|---|---|
| **ReLU** | `max(0, x)` | Semplice, veloce, storica |
| **GELU** | `x · Φ(x)` | Più liscia; Φ = CDF della normale |
| **SwiGLU** | `(W₁x ⊗ σ(W₃x)) W₂` | Usa un *gate* moltiplicativo; standard attuale |

**SwiGLU** aggiunge una terza matrice che agisce da valvola: modula quanto ogni componente passa. Costa più parametri ma dà consistentemente risultati migliori a parità di calcolo. Con SwiGLU l'espansione è ~2,7× invece di 4×, perché ci sono tre matrici invece di due.

### Perché l'espansione 4×

L'intuizione: lo strato di espansione proietta il vettore in uno spazio dove le feature rilevanti diventano **linearmente separabili**, la non-linearità le filtra, la compressione riporta il risultato nel flusso residuo.

Con un fattore troppo basso lo spazio intermedio è troppo angusto per separare i pattern; troppo alto, i parametri aggiuntivi rendono meno di quanto renderebbero altrove. 4× è il punto d'equilibrio trovato empiricamente e mai davvero superato.

### Dove sta la conoscenza

Il FFN contiene tipicamente **due terzi dei parametri totali** del modello. La lettura corrente (Geva et al., ROME/MEMIT) è che funzioni come **memoria chiave-valore**:

$$\text{FFN}(x) = \sum_i \underbrace{\sigma(k_i \cdot x)}_{\text{quanto è attiva la chiave } i} \cdot \underbrace{v_i}_{\text{cosa scrive nel residuo}}$$

dove `k_i` è la riga i-esima di `W_up` e `v_i` la colonna i-esima di `W_down`. Un pattern nell'input attiva certe chiavi, che iniettano i valori associati nel flusso residuo.

Il **model editing** sfrutta questo: ROME identifica lo strato e i neuroni responsabili di un fatto e modifica `W_down` con un aggiornamento di rango 1 per cambiarlo chirurgicamente. Funziona, ma con effetti collaterali su fatti correlati — la conoscenza è distribuita, non atomica.

---

### 14.1 Mixture of Experts

#### Il problema di scala

Più parametri nel FFN = più conoscenza. Ma anche più calcolo per **ogni** token generato. Le due cose sono rigidamente accoppiate.

**MoE le disaccoppia.** Si sostituisce il singolo FFN con **E esperti paralleli**, più una piccola rete di **routing** che decide, token per token, quali `k` attivare (tipicamente k = 2 su E = 8, 64 o più).


![Mixture of Experts: molti parametri in memoria, pochi attivi per token.](../assets/diagrams/moe-generico.svg)

*Mixture of Experts: molti parametri in memoria, pochi attivi per token.*


Il router calcola i punteggi e applica softmax:

$$g = \text{softmax}(W_r \cdot x)$$

seleziona i top-k, e combina le uscite pesandole con quei punteggi rinormalizzati:

$$\text{MoE}(x) = \sum_{e \in \text{top-}k} g_e \cdot \text{FFN}_e(x)$$

#### Perché conviene

| | Modello denso | Modello MoE |
|---|---|---|
| Parametri totali | 70B | 400B |
| Parametri **attivi** per token | 70B | ~40B |
| Costo per token | alto | più basso |
| Conoscenza immagazzinabile | limitata dai 70B | proporzionale ai 400B |

Si ottiene la capacità di memorizzazione di un modello enorme al costo computazionale di uno molto più piccolo. **Il prezzo:** tutti i parametri devono comunque stare in memoria, anche quelli spenti. MoE scambia calcolo con memoria.

#### Le difficoltà

**Collasso del router.** Senza correttivi, il router impara a mandare tutto ai soliti pochi esperti, che diventano bravi, mentre gli altri non ricevono mai gradiente e restano inutili. Si aggiunge una **auxiliary load-balancing loss** che penalizza le distribuzioni sbilanciate:

$$\mathcal{L}_{aux} = \alpha \cdot E \sum_{e=1}^{E} f_e \cdot P_e$$

dove `f_e` è la frazione di token instradati all'esperto `e` e `P_e` la probabilità media assegnatagli. Il prodotto è minimo quando il carico è uniforme.

**Complessità distribuita.** Gli esperti stanno su GPU diverse; ogni token va instradato attraverso la rete con un'operazione **all-to-all** — la primitiva di comunicazione più costosa (§20.3).

**Instabilità.** Il routing è una decisione discreta dentro un sistema addestrato con gradienti continui: è una fonte nota di irregolarità in addestramento.

---

### ▸ Il nostro modello — il MoE in azione

Il FFN del nostro modello è un MoE con 4 esperti, top-2 attivi. Immaginiamo che si siano specializzati così:

| Esperto | Specializzazione |
|---|---|
| 0 | soggetti animali |
| 1 | verbi e azioni |
| 2 | cibo e liquidi |
| 3 | morfologia e suffissi |

*(La specializzazione non viene imposta: emerge dall'addestramento. Qui la nominiamo per leggibilità.)*

#### Il router legge il contesto

Input: il residuo `[0.888, -0.129, 0.379, 0.314]` — un vettore che dice "soggetto animale, con azione, in contesto di cibo".


![Il router legge il contesto e accende 2 esperti su 4. Gli altri due non vengono nemmeno eseguiti: metà dei parametri del FFN resta spenta per questo token.](../assets/diagrams/moe-4-esperti.svg)

*Il router legge il contesto e accende 2 esperti su 4. Gli altri due non vengono nemmeno eseguiti: metà dei parametri del FFN resta spenta per questo token.*



| | valore | |
| --- | ---: | :--- |
| E₀ animali | `0.226` | `██████░░░░░░░░`  |
| E₁ azioni | `0.100` | `███░░░░░░░░░░░`  |
| E₂ cibo | `0.513` | `█████████████░`  |
| E₃ morfologia | `0.161` | `████░░░░░░░░░░`  |

**top-2 selezionati:** E₂ (cibo) e E₀ (animali) — pesi rinormalizzati 0.694 e 0.306

> 💡 Il router legge il contesto «soggetto animale + azione + cibo» e accende gli esperti giusti. E₁ e E₃ non vengono nemmeno eseguiti.



Il router ha capito il contesto: siamo dopo "il gatto beve", quindi servono gli esperti "cibo" e "animali". Gli esperti 1 e 3 **non vengono nemmeno eseguiti**.

#### L'output combinato


| | |
| --- | ---: |
| E₂ (cibo)     [0.000, 0.000, **0.700**, 0.050] | `× 0.694` |
| E₀ (animali)  [0.300, −0.050, 0.000, 0.000] | `× 0.306` |
| = **[0.092, −0.015, 0.486, 0.035]** |  |
| _+0.486 sulla dimensione **cibo**: il modello scrive nel residuo «qui ci vuole qualcosa di commestibile»_ | |



**Questo è il momento in cui la conoscenza entra in gioco.** Il modello sta scrivendo nel flusso residuo: *"qui ci vuole qualcosa di commestibile"*. È esattamente ciò che serve per predire `␣latt`.

#### Secondo residuo e normalizzazione


| | |
| --- | ---: |
| residuo 1   [0.888, −0.129, 0.379, 0.314] |  |
| + MoE out   [0.092, −0.015, 0.486, 0.035] |  |
| = **x_finale**  **[0.979, −0.144, 0.865, 0.348]** | **norma 1.360** |



Il ciclo attention → FFN si ripete **L volte**. In GPT-2 piccolo 12, in un modello frontiera 80–120. Ogni giro raffina un po'. Nel nostro caso ci fermiamo dopo uno.

Prima dell'uscita, RMSNorm finale:


| | |
| --- | ---: |
| componenti al quadrato | `[0.958, 0.021, 0.748, 0.121]` |
| rms = √(media) | `0.680` |
| x / rms | **[1.440, −0.212, 1.273, 0.512]** |



---
