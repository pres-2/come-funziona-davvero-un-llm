[← Indice](../README.md)

---

## 6. Self-attention: far comunicare i token

### Il problema che risolve

Nella frase *"Il gatto non è saltato sul tavolo perché **era** troppo alto"*, a cosa si riferisce "era"? Al tavolo. In *"...perché **era** troppo stanco"*, si riferisce al gatto.

Per capirlo serve che il token "era" possa **guardare indietro e pesare selettivamente** i token precedenti. L'attention fa esattamente questo.

### Query, Key, Value

Ogni vettore token viene proiettato in tre ruoli distinti, tramite tre matrici di pesi apprese:

$$Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V$$

L'analogia della **ricerca in biblioteca**:

| Componente | Ruolo | Analogia |
|---|---|---|
| **Query** (Q) | cosa questo token sta cercando | la tua domanda al bibliotecario |
| **Key** (K) | cosa questo token offre | l'etichetta sul dorso di ogni libro |
| **Value** (V) | l'informazione effettiva da trasferire | il contenuto del libro |

Il token confronta la propria Query con tutte le Key disponibili, e in base alla corrispondenza raccoglie i Value.

### La formula

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$

Smontiamola pezzo per pezzo.

#### 1. `QKᵀ` — i punteggi di rilevanza

Prodotto scalare fra ogni query e ogni key. Si ottiene una matrice `[T, T]` dove l'elemento `(i, j)` dice: *quanto il token i è interessato al token j*.

#### 2. `/ √d_k` — la normalizzazione di scala

I componenti di q e k sono all'incirca indipendenti con varianza ~1, quindi il prodotto scalare su `d_k` dimensioni ha varianza `d_k` e deviazione standard `√d_k`. Con `d_k = 128` i punteggi arriverebbero a ±30.

Su valori così grandi la softmax **satura**: un peso ≈1, tutti gli altri ≈0. E poiché la derivata della softmax contiene il fattore `p(1−p)`, il gradiente si annulla — l'attention smette di imparare. La divisione riporta la varianza a 1. Derivazione completa in §15.2.

#### 3. `+ M` — la maschera causale

Un LLM generativo non deve poter "sbirciare il futuro": mentre predice il token 5 non può vedere il token 6. Si aggiunge una matrice triangolare con `−∞` sopra la diagonale:


| | the | cat | sat | on |
| --- | :---: | :---: | :---: | :---: |
| **the** | 0 | −∞ | −∞ | −∞ |
| **cat** | 0 | 0 | −∞ | −∞ |
| **sat** | 0 | 0 | 0 | −∞ |
| **on** | 0 | 0 | 0 | 0 |
`visibile` · `mascherato`



Dopo la softmax, `−∞` diventa peso esattamente 0.

**Perché è geniale.** Permette di calcolare **tutte le posizioni in parallelo** in un unico passaggio, mantenendo il compito onesto: la posizione 1 predice il token 2, la 2 predice il 3, e così via — T esempi di addestramento da una sola sequenza. È la ragione principale per cui i Transformer si addestrano ordini di grandezza più in fretta delle RNN, che devono procedere un passo alla volta.

#### 4. `softmax(...)` — da punteggi a pesi

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Trasforma i punteggi in una distribuzione di probabilità. Tre proprietà che servono tutte:

1. **Non negatività + somma 1** → l'output è una combinazione *convessa* dei Value, quindi resta nella stessa scala
2. **Differenziabile ovunque**, a differenza di un max secco
3. **Invarianza per traslazione**: `softmax(z + c) = softmax(z)`. È ciò che permette il trucco di stabilità numerica — si sottrae il massimo prima di esponenziare, così non c'è mai overflow

#### 5. `... V` — la raccolta

Media pesata dei Value usando quei pesi. Il risultato è il nuovo vettore del token, arricchito con l'informazione dei token rilevanti.

> **In sintesi:** ogni token chiede "cosa mi serve sapere?", confronta la domanda con quello che ogni altro token offre, e mescola le informazioni in proporzione alla rilevanza.

### Multi-head attention

Un solo meccanismo di attention cattura un tipo di relazione. Ma una frase ha relazioni simultanee su piani diversi: sintattica, di coreferenza, semantica, morfologica.

Soluzione: eseguire **h attention in parallelo** (le *teste*), ciascuna con proprie matrici e dimensione ridotta `d_k = d/h`. Poi concatenare e proiettare:

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \, W_O$$

Il costo computazionale totale resta simile a una singola testa a piena dimensione, ma il modello guadagna **più prospettive indipendenti** sulla stessa sequenza.

Studi di interpretabilità hanno trovato teste con ruoli sorprendentemente specifici: una segue le dipendenze soggetto-verbo, un'altra collega i pronomi ai referenti, un'altra ancora ("induction head") riconosce pattern ripetuti e li completa — meccanismo ritenuto centrale per l'apprendimento in-contesto.

#### Varianti moderne: MQA e GQA

Durante la generazione, le Key e i Value dei token già processati vengono conservati in memoria (la **KV cache**, §19). Con molte teste, questa cache diventa il collo di bottiglia.

- **MQA** (*Multi-Query Attention*): tutte le teste condividono un'unica coppia K/V. Cache minima, ma qualche perdita di qualità.
- **GQA** (*Grouped-Query Attention*): compromesso — gruppi di teste condividono K/V. È la scelta standard nei modelli recenti.

**Perché GQA funziona** senza perdere quasi nulla: le teste dello stesso strato imparano pattern di rilevanza *correlati*, e il rango effettivo delle matrici K/V è molto inferiore al numero di teste. Condividerle rimuove ridondanza più che informazione. Le Query restano invece tutte distinte, ed è lì che sta la specializzazione: la domanda è diversa, la biblioteca consultata è la stessa.

---

### ▸ Il nostro modello — self-attention

Con `d=4` e `h=2`, ogni testa lavora su `d_head = 2` dimensioni:


| | testa 0 | testa 1 |
| --- | :---: | :---: |
| dimensioni | [0, 1] | [2, 3] |
| cattura | animale · azione | cibo · morfologia |
| tipo di domanda | «chi fa cosa» | «di cosa si parla» |

> 💡 Con d=4 e h=2, ogni testa lavora su d_head = 2 dimensioni. Il costo totale è lo stesso di una testa piena, ma il modello guadagna prospettive indipendenti.



Nel modello giocattolo `W_Q = W_K = W_V = I` (identità) per tenere i conti leggibili. In un modello vero sono matrici dense apprese, ed è proprio lì che sta l'intelligenza del meccanismo: decidono *cosa* ciascun token cerca e offre.

#### I punteggi

Calcoliamo la riga di **`␣bev`** (posizione 4), quella che deve predire il token successivo. Testa 0, dimensioni 0-1:


| | |
| --- | ---: |
| _q(␣bev) = [0.812, −0.437]  —  prodotti scalari contro ogni key_ | |
| contro `⟨bos⟩`  [0.000, 0.000] | `0.000` |
| contro il     [0.024, 0.222] | `−0.078` |
| contro ␣gatt  [−0.284, 0.860] | `−0.606` |
| contro o      [0.000, 0.000] | `0.000` |
| contro ␣bev   [0.812, −0.437] | `0.850` |
| _divisi per √d_k = √2 = 1.414_ | |
| [0.000, −0.055, −0.428, 0.000, 0.601] |  |



#### La maschera

`␣bev` è in posizione 4, quindi vede tutto ciò che lo precede. Ma `<bos>` in posizione 0 non deve vedere nulla dopo di sé:


| | `⟨bos⟩` | il | ␣gatt | o | ␣bev |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`⟨bos⟩`** | 0.000 | −∞ | −∞ | −∞ | −∞ |
| **il** | · | · | −∞ | −∞ | −∞ |
| **␣gatt** | · | · | · | −∞ | −∞ |
| **o** | · | · | · | · | −∞ |
| **␣bev** | 0.000 | -0.055 | -0.428 | 0.000 | 0.601 |

_ogni riga vede solo sé stessa e ciò che la precede_
`visibile` · `mascherato (−∞)`

> 💡 La maschera causale permette di calcolare **tutte** le posizioni in parallelo mantenendo il compito onesto: 5 esempi di addestramento da una sola sequenza.



#### Softmax


| | |
| --- | ---: |
| e^0.000 | `1.000` |
| e^−0.055 | `0.947` |
| e^−0.428 | `0.651` |
| e^0.000 | `1.000` |
| e^0.601 | `1.824` |
| **somma** | **5.422** |
| | valore | |
| --- | ---: | :--- |
| `⟨bos⟩` | `0.184` | `██████░░░░░░░░`  |
| il | `0.175` | `██████░░░░░░░░`  |
| ␣gatt | `0.120` | `████░░░░░░░░░░`  |
| o | `0.184` | `██████░░░░░░░░`  |
| ␣bev | `0.336` | `████████████░░`  |

somma dei pesi = 1.000 ✓




![Il token 'beve' distribuisce la sua attenzione: quasi metà su sé stesso, il resto sul soggetto e sull'articolo.](../assets/diagrams/pesi-attention.svg)

*Il token "beve" distribuisce la sua attenzione: quasi metà su sé stesso, il resto sul soggetto e sull'articolo.*


**Testa 1** (dim 2-3, "cibo e morfologia"), stessa procedura:


| | valore | |
| --- | ---: | :--- |
| `⟨bos⟩` | `0.199` | `███████░░░░░░░`  |
| il | `0.198` | `███████░░░░░░░`  |
| ␣gatt | `0.198` | `███████░░░░░░░`  |
| o | `0.190` | `███████░░░░░░░`  |
| ␣bev | `0.214` | `███████░░░░░░░`  |

> 💡 **Testa 1**: distribuzione quasi uniforme. Su queste dimensioni ␣bev non trova nulla di rilevante. Le due teste si comportano diversamente sullo stesso input — esattamente il loro scopo.



Distribuzione quasi **uniforme**: su queste dimensioni `␣bev` non trova nulla di particolarmente rilevante. Le due teste si comportano in modo diverso sullo stesso input — esattamente il loro scopo.

> **Attention sink.** Nota che `<bos>` riceve peso non trascurabile (0.184 e 0.199) pur avendo vettore nullo. Non è un caso: la softmax **deve** distribuire massa totale 1, e quando una testa non trova nulla di rilevante deve scaricare quel peso da qualche parte. Nei modelli reali il primo token diventa una "discarica" di attenzione, con conseguenze pratiche sullo streaming (§21).

#### La raccolta dei Value


| | |
| --- | ---: |
| _media pesata dei Value, testa 0 (dimensioni 0-1)_ | |
| 0.184·v[`⟨bos⟩`] + 0.175·v[il] + 0.120·v[␣gatt] + 0.184·v[o] + 0.336·v[␣bev] |  |
| dim0 = 0.184(0.0) + 0.175(0.2) + 0.120(0.9) + 0.184(0.0) + 0.336(−0.2) | `0.076` |
| dim1 = 0.184(0.0) + 0.175(0.1) + 0.120(−0.1) + 0.184(0.0) + 0.336(0.9) | `0.308` |



Concatenando le due teste:


```
attn_out[␣bev] = [0.076, 0.308 | 0.064, 0.289]
                  └─ testa 0 ─┘ └─ testa 1 ─┘
```

> 💡 Le uscite delle due teste vengono concatenate per riformare un vettore di dimensione d = 4.



#### Il momento chiave


|  | dim0 | dim1 | dim2 | dim3 |
| --- | ---: | ---: | ---: | ---: |
| prima (post-RoPE) | 0.812 | -0.437 | 0.315 | 0.025 |
| **contributo attn** | 0.076 | 0.308 | 0.064 | 0.289 |

> 💡 Il contributo dell'attention porta un pezzo di **␣gatt** e di **il** dentro la rappresentazione di **␣bev**. L'informazione ha attraversato le posizioni.



Il contributo dell'attention porta un pezzo di `␣gatt` e di `il` dentro la rappresentazione di `␣bev`. **L'informazione ha attraversato le posizioni.** Il vettore non rappresenta più il verbo in astratto, ma *"radice di bere, con un soggetto animale davanti"*.

---
