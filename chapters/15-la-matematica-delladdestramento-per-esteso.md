[← Indice](../README.md)

---

## 15. La matematica dell'addestramento, per esteso

### 15.1 Backpropagation: le derivate vere

La backpropagation è la regola della catena applicata sistematicamente. Vediamo le derivate dei componenti principali — sono le formule che ogni framework implementa.

#### Strato lineare

Dato `Y = XW` con `X: [T, d_in]`, `W: [d_in, d_out]`, e ricevuto `∂L/∂Y` dall'alto:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top, \qquad \frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$$

Nota che il backward costa **due** moltiplicazioni matriciali contro una del forward — da cui il fattore 6N invece di 2N.

#### Softmax

Per `p = softmax(z)`, la jacobiana è:

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$

In forma vettoriale, dato `g = ∂L/∂p`:

$$\frac{\partial L}{\partial z} = p \odot \left(g - (p \cdot g)\right)$$

dove `p·g` è uno scalare (prodotto scalare). Notare che non serve materializzare la jacobiana `[V, V]`.

#### Cross-entropy + softmax combinati

Qui avviene la semplificazione più elegante del deep learning. Se `L = −log p_y` (y = classe corretta) e `p = softmax(z)`:

$$\frac{\partial L}{\partial z_i} = p_i - \mathbb{1}[i = y]$$

Il gradiente è semplicemente **"probabilità predetta meno probabilità vera"**. Per questo i framework implementano `cross_entropy` fusa con la softmax: è numericamente più stabile e computazionalmente banale.

**Interpretazione:** se il modello assegna 0,9 al token corretto, il gradiente su quel logit è `0,9 − 1 = −0,1` (spingi in su, poco). Se assegna 0,1, il gradiente è `−0,9` (spingi in su, molto).

#### LayerNorm

Con `y = γ ⊙ x̂ + β`, `x̂ = (x − μ)/σ`, la derivata rispetto all'input è:

$$\frac{\partial L}{\partial x_i} = \frac{1}{\sigma}\left( g_i - \bar{g} - \hat{x}_i \cdot \overline{g \odot \hat{x}} \right)$$

dove `g = ∂L/∂y ⊙ γ` e la barra indica la media sulle d dimensioni. I due termini sottratti sono ciò che rende LayerNorm **auto-stabilizzante**: proietta via le componenti del gradiente che cambierebbero media e scala.

#### Attention

Per `O = softmax(S)V` con `S = QKᵀ/√d_k`:

$$\frac{\partial L}{\partial V} = P^\top \frac{\partial L}{\partial O}, \qquad \frac{\partial L}{\partial P} = \frac{\partial L}{\partial O} V^\top$$

poi si passa attraverso la softmax (riga per riga) per ottenere `∂L/∂S`, e infine:

$$\frac{\partial L}{\partial Q} = \frac{1}{\sqrt{d_k}}\frac{\partial L}{\partial S}K, \qquad \frac{\partial L}{\partial K} = \frac{1}{\sqrt{d_k}}\left(\frac{\partial L}{\partial S}\right)^\top Q$$

FlashAttention ricalcola `P` a blocchi nel backward invece di conservarlo — scambia ~30% di FLOP in più per un risparmio di memoria di ordini di grandezza.

---

### 15.2 Perché √d_k: la derivazione

Assumiamo componenti di `q` e `k` indipendenti, media 0, varianza 1. Il prodotto scalare è:

$$s = q \cdot k = \sum_{i=1}^{d_k} q_i k_i$$

$$\mathbb{E}[s] = 0, \qquad \text{Var}(s) = \sum_i \text{Var}(q_i k_i) = d_k$$

Deviazione standard `√d_k`. Con `d_k = 128`, i punteggi hanno σ ≈ 11,3 — molti superano ±30.

**Perché è un problema.** La softmax su valori con spread ~30 produce output estremamente appuntiti (un valore ≈1, tutti gli altri ≈1e-13). Ma dalla jacobiana vista sopra:

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$

Se `p_i → 1` o `p_i → 0`, tutte le derivate tendono a zero. **Il gradiente svanisce e l'attention smette di imparare.** Dividere per `√d_k` riporta la varianza a 1 e mantiene la softmax in regime differenziabile.

---

### 15.3 Perché le connessioni residue salvano l'addestramento

Senza residuo, il gradiente attraverso L strati è un prodotto di jacobiane:

$$\frac{\partial L}{\partial x_0} = \prod_{\ell=1}^{L} J_\ell$$

Se le norme delle jacobiane sono in media `‖J‖ = c`, il gradiente scala come `c^L`. Con c = 0,9 e L = 50: `0,9^50 ≈ 0,005` — il gradiente svanisce. Con c = 1,1: `1,1^50 ≈ 117` — esplode. La finestra utile è impossibilmente stretta.

Con il residuo `x_{ℓ+1} = x_ℓ + F(x_ℓ)`:

$$\frac{\partial x_{\ell+1}}{\partial x_\ell} = I + \frac{\partial F}{\partial x_\ell}$$

Il gradiente diventa:

$$\prod_\ell \left( I + J_\ell \right) = I + \sum_\ell J_\ell + \sum_{\ell < m} J_\ell J_m + \dots$$

L'identità garantisce un **percorso diretto** dal loss a ogni strato. Il gradiente non deve più sopravvivere a L moltiplicazioni.

**Lettura alternativa (Veit et al.):** una ResNet si comporta come un *ensemble* di 2^L percorsi di profondità variabile, dominato dai percorsi corti. Spiega anche perché rimuovere uno strato da un modello addestrato degrada poco le prestazioni.

#### Il problema della crescita della norma

Il residuo introduce però una patologia: la norma del flusso cresce con la profondità, perché ogni strato *aggiunge*. Rimedi standard:

$$W_{\text{out}} \sim \mathcal{N}\left(0, \frac{\sigma^2}{2L}\right)$$

Inizializzare le proiezioni di uscita (`W_o` e `W_down`) scalate di `1/√(2L)` mantiene la varianza del flusso residuo circa costante lungo la pila. È una riga di codice che decide se un modello da 70 strati converge o no.

---

### 15.4 AdamW nel dettaglio

Le equazioni complete, con correzione del bias:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \qquad \hat{m}_t = \frac{m_t}{1-\beta_1^t}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda\theta_t\right)$$

**Perché la correzione del bias.** `m_0 = 0`, quindi ai primi passi `m_t` è sottostimato di un fattore `(1−β₁^t)`. Senza correzione i primi aggiornamenti sarebbero troppo piccoli. A t=1 con β₁=0,9 la correzione vale 10×.

**Perché AdamW e non Adam.** In Adam classico il weight decay si aggiunge al gradiente (`g ← g + λθ`), quindi passa attraverso il denominatore `√v̂`: parametri con gradienti grandi ricevono *meno* decay. È un accoppiamento indesiderato. AdamW lo applica **disaccoppiato**, direttamente sui pesi. Differenza pratica misurabile su modelli grandi.

**Iperparametri standard:** `β₁=0,9`, `β₂=0,95` (più basso del 0,999 canonico — reagisce più in fretta ai cambi di regime tipici degli LLM), `ε=1e-8`, `λ=0,1`.

**Cosa non riceve weight decay:** bias, parametri di normalizzazione (γ, β) ed embedding. Decadere una scala di normalizzazione verso zero non ha senso semantico.

#### Learning rate schedule

$$\eta_t = \begin{cases}
\eta_{\max} \cdot \dfrac{t}{T_w} & t < T_w \quad \text{(warmup lineare)} \\[2ex]
\eta_{\min} + \dfrac{\eta_{\max}-\eta_{\min}}{2}\left(1 + \cos\dfrac{\pi(t - T_w)}{T - T_w}\right) & t \ge T_w \quad \text{(coseno)}
\end{cases}$$

**Perché il warmup.** All'inizio `v̂` è stimata su pochissimi campioni ed è inaffidabile; passi grandi con statistiche rumorose distruggono l'inizializzazione. Tipicamente 0,1–2% dei passi totali.

**Perché il coseno.** Passi grandi all'inizio per esplorare, piccoli alla fine per rifinire. Il decadimento finale a ~10% del massimo è empiricamente migliore che scendere a zero.

---

### 15.5 Stabilità numerica: i problemi reali

#### Softmax stabile

Calcolare `e^z` con z = 800 produce `inf`. Si sfrutta l'invarianza per traslazione:

$$\text{softmax}(z)_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$

L'esponente massimo diventa 0, `e^0 = 1`. Nessun overflow possibile. **Tutte** le implementazioni fanno questo.

#### Log-sum-exp

Per la loss serve `log Σ e^{z_j}`, calcolato come:

$$\text{LSE}(z) = \max(z) + \log\sum_j e^{z_j - \max(z)}$$

E la cross-entropy diventa `L = LSE(z) − z_y`, senza mai materializzare le probabilità.

#### bf16 vs fp16

| Formato | Esponente | Mantissa | Range | Precisione relativa |
|---|---|---|---|---|
| fp32 | 8 bit | 23 bit | ±3,4e38 | ~7 cifre |
| fp16 | 5 bit | 10 bit | ±65504 | ~3 cifre |
| **bf16** | **8 bit** | **7 bit** | **±3,4e38** | **~2 cifre** |

bf16 ha lo **stesso range di fp32** con meno precisione. Per il deep learning è il compromesso giusto: i gradienti hanno range dinamico enorme (1e-8 … 1e3) ma non richiedono molte cifre significative. Con fp16 serve il *loss scaling* (moltiplicare la loss per 2^k prima del backward per evitare underflow dei gradienti); con bf16 non serve. È il motivo per cui bf16 ha soppiantato fp16 nel training.

#### Cosa resta in fp32

Anche in mixed precision, alcune operazioni restano a piena precisione perché accumulano molti termini:

- accumulatori delle matmul (le tensor core lo fanno in hardware)
- statistiche di LayerNorm/RMSNorm
- la softmax finale e la loss
- gli stati dell'ottimizzatore e la copia master dei pesi

---

### 15.6 Inizializzazione

L'obiettivo: mantenere la varianza delle attivazioni costante attraverso gli strati al passo 0.

Per uno strato lineare con `n_in` ingressi e attivazione lineare/tanh (**Xavier/Glorot**):

$$\text{Var}(W) = \frac{2}{n_{in} + n_{out}}$$

Per ReLU-like, che azzera metà delle attivazioni (**He/Kaiming**):

$$\text{Var}(W) = \frac{2}{n_{in}}$$

Nei Transformer si usa tipicamente `N(0, 0.02²)` per tutte le matrici, **tranne** le proiezioni di uscita dei residui, scalate di `1/√(2L)` come discusso in 11.3.

**Perché non zero:** simmetria. Tutti i neuroni riceverebbero gradienti identici e resterebbero identici per sempre.
**Perché non troppo grande:** attivazioni esplosive, softmax saturata, gradienti nulli.


---
