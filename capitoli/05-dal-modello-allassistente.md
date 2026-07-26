[← Indice](../README.md)

---

# Parte 4 — Dal modello all'assistente

SFT e RLHF, e i modelli di ragionamento (test-time compute, DeepSeek-R1, GRPO).

**In questo file:**

- [4.1 Dopo il pre-training: SFT e RLHF](#41-dopo-il-pre-training-sft-e-rlhf)
- [4.2 I reasoning model: ragionare al momento dell'inferenza](#42-i-reasoning-model-ragionare-al-momento-dellinferenza)

---

## 4.1 Dopo il pre-training: SFT e RLHF

Un modello pre-addestrato sa completare testo, ma non è ancora un assistente. Chiedendogli "Come si fa il pane?" potrebbe rispondere con altre domande simili — perché nei dati del web le domande spesso compaiono in liste di domande.

### Fase 1 — Supervised Fine-Tuning (SFT)

Si continua l'addestramento (stessa loss di cross-entropy) su un dataset molto più piccolo ma curato: coppie **istruzione → risposta di qualità**, scritte o revisionate da persone.

Il modello impara il *formato* del dialogo: che dopo una domanda viene una risposta, che le risposte hanno una struttura, che il ruolo è quello di assistente.

#### Come si costruisce il dataset SFT

Un dataset SFT di qualità richiede due proprietà in tensione: **diversità** (coprire il ventaglio di compiti che gli utenti chiederanno davvero — domande fattuali, scrittura creativa, codice, ragionamento, conversazione) e **qualità** (ogni risposta dev'essere effettivamente buona: corretta, ben strutturata, nel tono giusto), su un volume che l'annotazione puramente umana rende costoso raggiungere.

**Self-instruct** è la tecnica standard per scalare la diversità senza scalare proporzionalmente il costo umano:

1. Si parte da un piccolo insieme "seme" di esempi istruzione→risposta scritti da persone (poche centinaia).
2. Si usa un LLM già capace per **generare nuove istruzioni**, nello stile e nella varietà di quelle nel seme, ma diverse da esse.
3. Lo stesso LLM (o un modello più forte) **genera le risposte** alle nuove istruzioni.
4. Si **filtrano** le coppie generate: si scartano quelle troppo simili a istruzioni già presenti (per garantire diversità reale, non ripetizioni riformulate — tipicamente misurata con la similarità testuale ROUGE-L fra la nuova istruzione e ogni istruzione già nel pool, scartando sopra una soglia), e quelle di qualità insufficiente (risposte troppo corte, che rifiutano senza motivo, o palesemente sbagliate).
5. Le coppie superstiti si aggiungono al pool, e il ciclo si ripete: il pool cresce, e ogni round successivo genera istruzioni ancora più varie perché ha più esempi da cui prendere spunto.

**▸ Ordine di grandezza reale.** Il paper originale di Self-Instruct (Wang et al., 2022) parte da **175 task scritti a mano** e, dopo la generazione e il filtro per similarità, arriva a circa **52.000 coppie istruzione-risposta** — un fattore di amplificazione di circa 300× rispetto al seme umano iniziale, a una frazione del costo che l'annotazione manuale dello stesso volume avrebbe richiesto.

Il rischio di questo approccio è che la qualità sia vincolata a quella del modello generatore: errori e bias del modello che genera i dati si propagano nel dataset e quindi nel modello addestrato su di essi — motivo per cui, in pratica, un filtro di qualità (umano o automatico) resta necessario anche quando la generazione è automatizzata.

### Fase 2 — Allineamento alle preferenze

L'SFT insegna a rispondere; questa fase insegna a rispondere *bene*.

**RLHF** (*Reinforcement Learning from Human Feedback*), lo schema classico:

1. Si generano più risposte alla stessa domanda.
2. Annotatori umani le ordinano per preferenza.
3. Si addestra un **reward model** a predire quel giudizio umano.
4. Si ottimizza l'LLM con RL (tipicamente PPO) per massimizzare il reward, con un vincolo KL che impedisce di allontanarsi troppo dal modello SFT.

#### Il reward model, in formule

Si usa il modello di **Bradley-Terry**: date due risposte `y_w` (preferita) e `y_l` (rifiutata) al prompt `x`, la probabilità che un umano preferisca la prima è:

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

dove `σ` è la sigmoide. Si addestra `r` massimizzando la verosimiglianza delle preferenze osservate:

$$\mathcal{L}_{RM} = -\mathbb{E}_{(x,y_w,y_l)}\Big[\log \sigma\big(r(x,y_w) - r(x,y_l)\big)\Big]$$

Nota che **conta solo la differenza** dei reward, non il valore assoluto: la scala è arbitraria. Il reward model è tipicamente l'LLM stesso con la testa di unembedding sostituita da una proiezione scalare.

#### L'obiettivo di RL

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim D, \, y \sim \pi_\theta}\Big[ r(x,y) \Big] - \beta \, \mathbb{D}_{KL}\big[\pi_\theta(y|x) \,\|\, \pi_{\text{SFT}}(y|x)\big]$$

Il termine KL è essenziale. Senza, il modello scopre input che ingannano il reward model — il **reward hacking**: testo ripetitivo che contiene le parole che il reward model ha imparato ad associare a risposte buone, senza esserlo. Il KL lo ancora alla distribuzione di partenza.

`β` regola il compromesso: troppo alto, il modello non si allinea; troppo basso, degenera.

#### Perché PPO e non policy gradient semplice

Il gradiente REINFORCE `∇ log π(y|x) · R` ha varianza enorme. PPO applica due correttivi:

1. **Baseline / vantaggio.** Si sottrae un valore atteso stimato da una *value head*: `A = R − V(x)`. Riduce la varianza senza introdurre bias.
2. **Clipping del rapporto.** Si limita quanto la policy può cambiare in un passo:

$$L^{CLIP} = \mathbb{E}\Big[\min\big(\rho_t A_t, \; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t\big)\Big], \qquad \rho_t = \frac{\pi_\theta(a_t)}{\pi_{\theta_{old}}(a_t)}$$

Il clipping impedisce aggiornamenti distruttivi quando il rapporto si allontana troppo da 1.

**Il costo pratico:** PPO richiede **quattro modelli in memoria** contemporaneamente — policy, reference (per il KL), reward model, value model. Per un 70B è un'infrastruttura pesante e notoriamente delicata da far convergere.

#### DPO: eliminare il reward model

**Direct Preference Optimization** parte da un'osservazione: la soluzione ottima dell'obiettivo KL-vincolato ha forma chiusa,

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{SFT}}(y|x) \, e^{r(x,y)/\beta}$$

da cui si può invertire per esprimere il reward in funzione della policy:

$$r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{\text{SFT}}(y|x)} + \beta \log Z(x)$$

Sostituendo nella loss di Bradley-Terry, il termine `log Z(x)` si **cancella** (compare in entrambi i reward della differenza), e resta:

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log \sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$

**È una loss supervisionata ordinaria.** Niente reward model, niente rollout, niente RL. Servono solo due modelli in memoria (policy e reference). Molto più semplice, stabile ed economico.

**Il trade-off:** DPO impara solo dalle coppie nel dataset (*off-policy*), mentre PPO esplora generando attivamente. Su dataset di preferenze ampi la differenza è piccola; in regimi dove l'esplorazione conta, PPO mantiene un vantaggio.

#### Le varianti di DPO: cosa correggono, con le formule

**IPO — corregge l'overfitting sulle preferenze deterministiche.** La loss di DPO è un log-sigmoide: se le preferenze nel dataset sono nette (mai ambigue, mai contraddittorie), il gradiente continua a spingere la differenza dei log-rapporti verso `+∞` senza mai saturare del tutto, perché il minimo della log-sigmoide si raggiunge solo al limite — il modello tende a diventare sempre più estremo, sovra-adattandosi al dataset invece di generalizzare. **IPO** (*Identity Preference Optimization*) sostituisce il log-sigmoide con una **loss quadratica** che regredisce verso un bersaglio finito:

$$\mathcal{L}_{IPO} = \mathbb{E}\left[\left(\underbrace{\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}}_{\text{stessa quantità di DPO}} - \frac{1}{2}\right)^2\right]$$

Con un bersaglio numerico fisso (`1/2`, invece di "il più grande possibile"), il gradiente si annulla quando la differenza lo raggiunge, **anche se le preferenze nel dataset sono perfettamente coerenti** — niente più spinta a estremizzare la policy oltre quel punto.

**KTO — non richiede coppie.** Sia DPO sia IPO hanno bisogno di **coppie** `(y_w, y_l)` per lo stesso prompt: qualcuno deve aver confrontato due risposte. Ma gran parte del feedback reale è **un giudizio isolato** su una singola risposta (👍/👎, "buona"/"cattiva"), molto più economico da raccogliere. **KTO** (*Kahneman-Tversky Optimization*, ispirata alla teoria del prospetto) allena su singoli esempi etichettati, con una funzione di valore diversa a seconda che la risposta sia desiderabile o meno:

$$\mathcal{L}_{KTO} = \mathbb{E}\left[ w(y) \cdot \Big(1 - v(x,y)\Big)\right], \qquad v(x,y) = \begin{cases} \sigma\big(\beta\, r_\theta(x,y) - z_0\big) & \text{se } y \text{ è desiderabile} \\ \sigma\big(z_0 - \beta\, r_\theta(x,y)\big) & \text{se } y \text{ è indesiderabile} \end{cases}$$

dove `r_θ(x,y) = log(π_θ(y|x)/π_ref(y|x))` (lo stesso log-rapporto di DPO, ma calcolato su un singolo esempio, non su una coppia), `z_0` è un punto di riferimento stimato dal batch, e `w(y)` pesa diversamente guadagni e perdite (l'idea centrale della teoria del prospetto: una perdita pesa psicologicamente più di un guadagno equivalente). Il vantaggio pratico: si allena su qualunque log di feedback binario già esistente, senza dover mai costruire coppie.

**ORPO — fonde SFT e allineamento in un solo passaggio.** DPO e KTO presuppongono un modello **già passato per SFT**, e richiedono di tenere in memoria anche il modello di riferimento `π_ref` per calcolare il rapporto. **ORPO** (*Odds Ratio Preference Optimization*) elimina entrambe le cose: aggiunge alla normale loss di cross-entropy dell'SFT (§4.1 sopra) un termine basato sull'**odds ratio** fra risposta preferita e rifiutata, calcolato con il modello stesso in allenamento (nessun secondo modello):

$$\mathcal{L}_{ORPO} = \mathcal{L}_{SFT}(y_w) + \lambda \cdot \Big(-\log \sigma\big(\log \text{odds}_\theta(y_w|x) - \log \text{odds}_\theta(y_l|x)\big)\Big), \qquad \text{odds}_\theta(y|x) = \frac{P_\theta(y|x)}{1-P_\theta(y|x)}$$

Il primo termine allena a produrre `y_w` (SFT ordinario); il secondo penalizza direttamente `y_l` rispetto a `y_w` in termini di odds ratio. Un solo modello in memoria, un solo passaggio di training, invece di SFT seguito da un allineamento separato con un secondo modello di riferimento.

#### RLAIF e Constitutional AI

Le annotazioni umane sono il collo di bottiglia economico. **RLAIF** sostituisce l'annotatore umano con un LLM che giudica secondo criteri espliciti. La **Constitutional AI** formalizza quei criteri in un insieme scritto di principi: il modello critica e rivede le proprie risposte contro la costituzione, generando i dati di preferenza da sé.

> **Nota importante:** questa fase cambia il *comportamento*, non la conoscenza. Le competenze fattuali arrivano quasi tutte dal pre-training. Si osserva anzi un lieve **alignment tax**: piccolo calo su alcuni benchmark di conoscenza pura in cambio di grande guadagno in utilità pratica.

---

---

## 4.2 I reasoning model: ragionare al momento dell'inferenza

Fino a metà 2024, migliorare un LLM significava una cosa sola: **train-time compute**. Più parametri, più token, più FLOP in addestramento. Poi è emerso un secondo asse, ortogonale al primo: far "pensare più a lungo" il modello **durante l'inferenza**.

Il cambio di prospettiva è netto. Invece di insegnare al modello *cosa* rispondere, gli si insegna *come* arrivare alla risposta — e gli si dà il tempo di farlo.

---

### 4.2.1 Perché è nato: i rendimenti decrescenti

Le scaling law sono **leggi di potenza**: la performance migliora come `C^α` con α piccolo. Su scala log-log è una retta, il che è incoraggiante, ma significa che ogni miglioramento incrementale costa un ordine di grandezza in più.

Durante il 2024 è diventato evidente che i guadagni da pura scala si stavano assottigliando rispetto al costo. La domanda "abbiamo raggiunto un muro?" era mal posta: non è un muro, è una curva che si appiattisce — e conviene cercare un asse diverso.

L'asse diverso è questo: un modello che genera 20 token per rispondere ha speso 20 passi di computazione. Uno che ne genera 2000 ragionando prima di rispondere ne ha spesi 2000. **Come discusso nella sezione sulla Turing-completezza, ogni token generato è profondità computazionale aggiuntiva.** Un modello a 64 strati resta a 64 strati, ma la catena di forward pass può essere lunga quanto serve.

L'evidenza empirica è che anche il test-time compute segue una scaling law, e che i due assi sono in una relazione di sostituibilità: più calcolo in inferenza può compensare meno calcolo in addestramento, e viceversa.

---

### 4.2.2 Le due famiglie di tecniche

Tutto ciò che si fa in questo spazio ricade in due categorie:

![Le due famiglie di tecniche: filtrare a valle, oppure spostare il modello a monte.](../assets/diagrams/test-time-compute.svg)

*Le due famiglie di tecniche: filtrare a valle, oppure spostare il modello a monte.*

**Ricerca con verificatori** — il modello resta invariato, si genera di più e si filtra. Vantaggio: nessun re-training. Svantaggio: serve un buon verificatore, e il costo cresce linearmente con N.

**Modifica della distribuzione** — si sposta il modello stesso verso una distribuzione dove i token di ragionamento sono più probabili. Costa training, ma poi il comportamento è intrinseco.

---

### 4.2.3 I verificatori: ORM e PRM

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

### 4.2.4 Le tecniche di ricerca, dalla più semplice alla più complessa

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

![Beam search guidata da un Process Reward Model: i rami deboli si abbandonano subito, senza sprecare calcolo fino alla risposta finale.](../assets/diagrams/beam-search-prm.svg)

*Beam search guidata da un Process Reward Model: i rami deboli si abbandonano subito, senza sprecare calcolo fino alla risposta finale.*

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

### 4.2.5 Modificare la distribuzione: da prompting a training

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

### 4.2.6 DeepSeek-R1: il caso di studio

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

### 4.2.7 Cosa cambia, in pratica

**Per chi usa questi modelli:**

- Il costo si sposta sui token di output, che ora possono essere migliaia anche per risposte brevi
- La latenza aumenta molto: il "pensiero" va generato prima della risposta
- Il ragionamento mostrato **non è necessariamente il processo reale** — è testo generato che correla con la risposta corretta, non un log di esecuzione
- Non conviene su tutto: aiuta molto su compiti compositivi (matematica, codice, logica multi-passo), quasi nulla sul richiamo fattuale o sulla scrittura creativa

**Per l'infrastruttura:**

- La fase di decode diventa dominante — e il decode è memory-bound (§3.2.5). Ottimizzarla vale ancora di più.
- Il continuous batching diventa essenziale: le generazioni hanno lunghezze enormemente variabili
- Il prefix caching aiuta poco (i ragionamenti sono unici); la banda di memoria diventa il vincolo primario

**Il compromesso di fondo:** train-time compute è un costo **una tantum** ammortizzato su tutte le richieste future. Test-time compute è un costo **ricorrente**, pagato a ogni richiesta. Un modello che ragiona è più economico da creare e più caro da servire. Quale convenga dipende da quante richieste ci si aspetta — e questo è, in ultima analisi, un calcolo economico più che tecnico.


---
