[← Indice](../README.md)

---

## 16. Dopo il pre-training: SFT e RLHF

Un modello pre-addestrato sa completare testo, ma non è ancora un assistente. Chiedendogli "Come si fa il pane?" potrebbe rispondere con altre domande simili — perché nei dati del web le domande spesso compaiono in liste di domande.

### Fase 1 — Supervised Fine-Tuning (SFT)

Si continua l'addestramento (stessa loss di cross-entropy) su un dataset molto più piccolo ma curato: coppie **istruzione → risposta di qualità**, scritte o revisionate da persone.

Il modello impara il *formato* del dialogo: che dopo una domanda viene una risposta, che le risposte hanno una struttura, che il ruolo è quello di assistente.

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

**Varianti:** *IPO* (corregge l'overfitting di DPO sulle preferenze deterministiche), *KTO* (funziona con giudizi binari buono/cattivo invece che coppie), *ORPO* (fonde SFT e allineamento in un unico passaggio).

#### RLAIF e Constitutional AI

Le annotazioni umane sono il collo di bottiglia economico. **RLAIF** sostituisce l'annotatore umano con un LLM che giudica secondo criteri espliciti. La **Constitutional AI** formalizza quei criteri in un insieme scritto di principi: il modello critica e rivede le proprie risposte contro la costituzione, generando i dati di preferenza da sé.

> **Nota importante:** questa fase cambia il *comportamento*, non la conoscenza. Le competenze fattuali arrivano quasi tutte dal pre-training. Si osserva anzi un lieve **alignment tax**: piccolo calo su alcuni benchmark di conoscenza pura in cambio di grande guadagno in utilità pratica.

---
