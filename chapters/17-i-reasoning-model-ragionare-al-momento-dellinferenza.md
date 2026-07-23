[← Indice](../README.md)

---

## 17. I reasoning model: ragionare al momento dell'inferenza

Fino a metà 2024, migliorare un LLM significava una cosa sola: **train-time compute**. Più parametri, più token, più FLOP in addestramento. Poi è emerso un secondo asse, ortogonale al primo: far "pensare più a lungo" il modello **durante l'inferenza**.

Il cambio di prospettiva è netto. Invece di insegnare al modello *cosa* rispondere, gli si insegna *come* arrivare alla risposta — e gli si dà il tempo di farlo.

---

### 17.1 Perché è nato: i rendimenti decrescenti

Le scaling law sono **leggi di potenza**: la performance migliora come `C^α` con α piccolo. Su scala log-log è una retta, il che è incoraggiante, ma significa che ogni miglioramento incrementale costa un ordine di grandezza in più.

Durante il 2024 è diventato evidente che i guadagni da pura scala si stavano assottigliando rispetto al costo. La domanda "abbiamo raggiunto un muro?" era mal posta: non è un muro, è una curva che si appiattisce — e conviene cercare un asse diverso.

L'asse diverso è questo: un modello che genera 20 token per rispondere ha speso 20 passi di computazione. Uno che ne genera 2000 ragionando prima di rispondere ne ha spesi 2000. **Come discusso nella sezione sulla Turing-completezza, ogni token generato è profondità computazionale aggiuntiva.** Un modello a 64 strati resta a 64 strati, ma la catena di forward pass può essere lunga quanto serve.

L'evidenza empirica è che anche il test-time compute segue una scaling law, e che i due assi sono in una relazione di sostituibilità: più calcolo in inferenza può compensare meno calcolo in addestramento, e viceversa.

---

### 17.2 Le due famiglie di tecniche

Tutto ciò che si fa in questo spazio ricade in due categorie:

```
                    TEST-TIME COMPUTE
                           │
         ┌─────────────────┴─────────────────┐
         │                                   │
   RICERCA CON                        MODIFICA DELLA
   VERIFICATORI                    DISTRIBUZIONE PROPOSTA
   (output-focused)                   (input-focused)
         │                                   │
  genera N risposte,               il modello genera
  un verificatore                  intrinsecamente
  sceglie la migliore              token di ragionamento
         │                                   │
  ┌──────┼──────┐                    ┌───────┼───────┐
  │      │      │                    │               │
maggio- Best-  MCTS /            prompting        training
ranza   of-N   beam search       ("step by       (STaR, RL)
                                   step")
```

**Ricerca con verificatori** — il modello resta invariato, si genera di più e si filtra. Vantaggio: nessun re-training. Svantaggio: serve un buon verificatore, e il costo cresce linearmente con N.

**Modifica della distribuzione** — si sposta il modello stesso verso una distribuzione dove i token di ragionamento sono più probabili. Costa training, ma poi il comportamento è intrinseco.

---

### 17.3 I verificatori: ORM e PRM

Due tipi, con differenza cruciale:

| | **ORM** (Outcome Reward Model) | **PRM** (Process Reward Model) |
|---|---|---|
| Cosa giudica | solo la risposta finale | ogni singolo passo del ragionamento |
| Segnale | 1 punteggio per generazione | 1 punteggio per passo |
| Dati necessari | risposta corretta | annotazione passo per passo |
| Costo di annotazione | basso | alto |
| Problema | non distingue "giusto per caso" da "giusto ragionando" | difficile da addestrare bene, soggetto a reward hacking |

Il PRM permette di **potare presto** i rami di ragionamento sbagliati, invece di scoprire alla fine che la risposta è errata. In compenso richiede dati molto più costosi (qualcuno deve giudicare ogni passo) e va ri-addestrato periodicamente per evitare che venga sfruttato.

---

### 17.4 Le tecniche di ricerca, dalla più semplice alla più complessa

#### Majority voting (self-consistency)

Nessun verificatore. Genera N risposte a temperatura moderata, prendi la maggioranza.


```
domanda → ragionamento A → 42  ✓
          ragionamento B → 42  ✓
          ragionamento C → 17  ✗
          ragionamento D → 42  ✓
                             ↓
                         maggioranza → 42
```

> 💡 Gli errori divergono in direzioni diverse (infiniti modi di sbagliare), le risposte corrette convergono (un modo solo di avere ragione). La maggioranza filtra il rumore.



**Perché funziona:** gli errori divergono in direzioni diverse (ci sono infiniti modi di sbagliare), le risposte corrette convergono (c'è un modo solo di avere ragione). La maggioranza filtra il rumore. Richiede però che la risposta sia confrontabile — funziona su matematica, non su testo libero.

#### Best-of-N

Genera N risposte, un ORM le valuta, si prende la migliore. Variante **weighted**: si sommano i punteggi delle risposte identiche invece di prendere solo il massimo — combina Best-of-N con il voto di maggioranza.

#### Beam search con PRM

Invece di generare N risposte complete, si esplora **passo per passo**, mantenendo i k rami migliori:

```
              [problema]
                  │
     ┌────────────┼────────────┐
   passo1a      passo1b      passo1c
   PRM: 0.9     PRM: 0.4     PRM: 0.8      ← scarta 1b
     │                         │
  ┌──┴──┐                   ┌──┴──┐
p2a   p2b                 p2c   p2d
0.7   0.9                 0.3   0.85       ← tieni i migliori 3
```

Molto più efficiente: si smette di sprecare calcolo sui rami che il PRM giudica già compromessi.

#### Monte Carlo Tree Search

La versione completa, presa dal mondo dei giochi. Quattro fasi cicliche:

1. **Selection** — scegli un nodo da espandere, bilanciando *exploitation* (il ramo con punteggio migliore) ed *exploration* (i rami poco visitati). La formula UCT tipica:

$$\text{UCT}(n) = \underbrace{\frac{W_n}{N_n}}_{\text{qualità media}} + c\underbrace{\sqrt{\frac{\ln N_{\text{parent}}}{N_n}}}_{\text{bonus esplorazione}}$$

Il secondo termine è grande per i nodi poco visitati: garantisce che non si resti bloccati sul primo ramo promettente.

2. **Expansion** — genera nuovi passi di ragionamento dal nodo scelto
3. **Rollout** — completa il ragionamento fino a una risposta, anche in modo grezzo
4. **Backpropagation** — propaga il punteggio ottenuto ai nodi antenati

**Nota pratica importante:** DeepSeek ha provato MCTS per addestrare R1 e **non ci è riuscita**. Lo spazio di ricerca dei token è enormemente più grande di quello di una scacchiera, e addestrare un PRM abbastanza granulare senza incorrere in reward hacking si è rivelato proibitivo. È un promemoria utile: le tecniche eleganti sui giochi non si trasferiscono automaticamente al linguaggio.

---

### 17.5 Modificare la distribuzione: da prompting a training

#### Via prompt

L'intuizione visiva: nella distribuzione dei token successivi, alcuni portano a un ragionamento (`"Prima"`, `"Consideriamo"`, `"Scomponiamo"`) e altri direttamente a una risposta. Il greedy decoding tende a prendere questi ultimi.

Aggiungere *"ragioniamo passo per passo"* **ri-pesa la distribuzione** in favore dei token di ragionamento. Non insegna nulla al modello: sposta soltanto la regione della distribuzione da cui sta campionando.

Limiti: è statico e lineare. Se il modello imbocca un ragionamento sbagliato al primo passo, tende a proseguirci — non ha imparato a tornare indietro.

#### STaR: il modello genera i propri dati

**Self-Taught Reasoner** è un ciclo di auto-miglioramento:


```
                  il modello genera
                 ragionamento + risposta
                          │
            ┌─────────────┴─────────────┐
            │                           │
     risposta CORRETTA           risposta SBAGLIATA
            │                           │
   salva (domanda,              fornisci la risposta
   ragionamento,                come "hint", chiedi di
   risposta)                    ragionare a ritroso
            │                           │
            └─────────────┬─────────────┘
                           ↓
          fine-tuning supervisionato sul dataset raccolto
                           ↓
                       ↻ ripeti
```

> 💡 Il ramo con l'*hint* («rationalization») è la parte astuta: recupera segnale anche dai fallimenti, che altrimenti andrebbero persi.



Il passaggio con l'hint (**rationalization**) è la parte astuta: recupera segnale anche dai fallimenti, che altrimenti andrebbero persi.

È di fatto una macchina per generare **dati sintetici di ragionamento** — e quei dati servono poi anche per la distillazione.

---

### 17.6 DeepSeek-R1: il caso di studio

Vale la pena seguirlo nel dettaglio perché è aperto, documentato, e mostra scelte controintuitive.

#### R1-Zero: solo RL, nessun esempio di ragionamento

Partendo dal modello base, **senza alcun fine-tuning supervisionato su dati di ragionamento**, si applica direttamente RL con due reward puramente meccaniche:

- **Accuracy reward** — la risposta è verificabilmente corretta? (matematica, codice che passa i test)
- **Format reward** — il ragionamento è racchiuso nei tag `<think>`?

Il prompt di sistema specifica *che* deve esserci un blocco di pensiero, ma **non dice mai come debba essere fatto**. Nessun esempio, nessuna struttura imposta.

**Il risultato notevole:** il modello scopre da solo che ragionamenti più lunghi portano a risposte più corrette, e la lunghezza media del blocco `<think>` cresce spontaneamente durante l'addestramento. Emergono comportamenti mai insegnati esplicitamente: auto-verifica, riconsiderazione ("aspetta, ricontrolliamo"), esplorazione di approcci alternativi.

Questa curva crescente della lunghezza di ragionamento è la dimostrazione più diretta dello spostamento verso il test-time compute: il modello *sceglie* di spendere più calcolo in inferenza perché il reward lo premia.

**Il difetto:** leggibilità pessima e mescolanza di lingue nel ragionamento. Ottimizzando solo per correttezza, il modello non ha motivo di essere comprensibile.

#### GRPO: l'algoritmo di RL usato

**Group Relative Policy Optimization** semplifica PPO eliminando il value model. Invece di stimare un baseline con una rete separata, genera un **gruppo** di G risposte allo stesso prompt e usa la loro media come baseline:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}$$

Il vantaggio di ogni risposta è quanto è migliore della media del gruppo, normalizzato. L'obiettivo:

$$\mathcal{J}_{GRPO} = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G} \min\big(\rho_i A_i, \; \text{clip}(\rho_i, 1{-}\epsilon, 1{+}\epsilon)A_i\big)\right] - \beta \, \mathbb{D}_{KL}[\pi_\theta \| \pi_{\text{ref}}]$$

**Il guadagno pratico:** PPO richiede quattro modelli in memoria (policy, reference, reward, value); GRPO ne richiede tre — il value model sparisce. Su modelli da centinaia di miliardi di parametri, è la differenza fra fattibile e non fattibile.

L'intuizione è semplice: *"fra queste G risposte allo stesso problema, rendi più probabili le scelte che hanno portato alle migliori e meno probabili quelle che hanno portato alle peggiori."*

#### R1: la pipeline completa in 5 fasi

R1-Zero funzionava ma era inusabile. R1 aggiunge struttura attorno allo stesso nucleo:

| Fase | Cosa | Perché |
|---|---|---|
| **1. Cold start** | SFT su un piccolo set di ragionamenti di alta qualità | Evitare il caos iniziale e la scarsa leggibilità |
| **2. RL orientato al ragionamento** | Come R1-Zero, più una reward di consistenza linguistica | Sviluppare la capacità mantenendo la lingua stabile |
| **3. Rejection sampling** | Il modello genera; si tengono solo le buone → 600k campioni di ragionamento + 200k non-ragionamento | Costruire un grande dataset sintetico di qualità |
| **4. SFT** | Fine-tuning del **modello base** sugli 800k campioni | Ripartire pulito con dati molto migliori |
| **5. RL finale** | Allineamento su utilità e innocuità | Renderlo un assistente, non solo un risolutore |

Il punto che spesso sfugge: la fase 4 riparte dal **modello base**, non dal modello della fase 2. Le fasi 1–3 servono soprattutto a **produrre i dati**; il modello finale viene addestrato da capo su quei dati. Il grosso del lavoro è generare campioni di alta qualità.

#### Distillazione

R1 ha 671B parametri — improponibile su hardware consumer. La distillazione trasferisce il comportamento a modelli piccoli:

Si fa semplicemente **SFT dei modelli piccoli sugli 800k campioni generati da R1**. Il modello piccolo impara non solo le risposte, ma il modo di arrivarci.

La forma più ricca usa la distribuzione completa del teacher invece del solo token campionato:

$$\mathcal{L} = \mathbb{D}_{KL}\big[P_{\text{teacher}}(\cdot|x) \,\|\, P_{\text{student}}(\cdot|x)\big]$$

Il teacher fornisce *"latte 0.6, acqua 0.25, pane 0.1..."* invece del solo `"latte"` — molto più informativo di un'etichetta secca. Sono i cosiddetti **soft target**.

Risultato controintuitivo ma robusto: **distillare un modello piccolo da uno grande batte addestrare quel modello piccolo con RL da zero.** Il modello piccolo spesso non ha la capacità di *scoprire* i comportamenti di ragionamento con RL, ma ha abbastanza capacità per *imitarli*.

---

### 17.7 Cosa cambia, in pratica

**Per chi usa questi modelli:**

- Il costo si sposta sui token di output, che ora possono essere migliaia anche per risposte brevi
- La latenza aumenta molto: il "pensiero" va generato prima della risposta
- Il ragionamento mostrato **non è necessariamente il processo reale** — è testo generato che correla con la risposta corretta, non un log di esecuzione
- Non conviene su tutto: aiuta molto su compiti compositivi (matematica, codice, logica multi-passo), quasi nulla sul richiamo fattuale o sulla scrittura creativa

**Per l'infrastruttura:**

- La fase di decode diventa dominante — e il decode è memory-bound (§14.5). Ottimizzarla vale ancora di più.
- Il continuous batching diventa essenziale: le generazioni hanno lunghezze enormemente variabili
- Il prefix caching aiuta poco (i ragionamenti sono unici); la banda di memoria diventa il vincolo primario

**Il compromesso di fondo:** train-time compute è un costo **una tantum** ammortizzato su tutte le richieste future. Test-time compute è un costo **ricorrente**, pagato a ogni richiesta. Un modello che ragiona è più economico da creare e più caro da servire. Quale convenga dipende da quante richieste ci si aspetta — e questo è, in ultima analisi, un calcolo economico più che tecnico.


---
