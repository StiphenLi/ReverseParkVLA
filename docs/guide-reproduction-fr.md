# Stationnement autonome avec π0.5 et apprentissage par renforcement

[Aller au guide de reproduction](#mode-opératoire-de-reproduction)

**Question d’ingénierie.** Un véhicule doit se garer en marche arrière dans une place désignée entre deux véhicules. Une politique vision–langage–action (VLA) propose la manœuvre à partir des caméras, de la consigne et de l’état du véhicule. Une seconde politique, entraînée par renforcement, peut corriger le braquage et la vitesse cible à mesure que le véhicule se rapproche de la place. Comment savoir si cette correction améliore le stationnement et dans quelles conditions elle échoue ?

**Périmètre du projet dans les CV.** Chercheur, mai à décembre 2025. Le livrable présenté est la **conception d’une architecture et d’un protocole comparatif en boucle fermée**. Le scénario, les interfaces et les exemples numériques ci-dessous permettent de défendre cette conception. Aucun journal d’épisodes, checkpoint automobile ni taux de réussite mesuré n’a été fourni pour ce sujet. Les évaluations antérieures d’un autre usage de π0.5 ne se transfèrent pas au stationnement.

## Réponse d’ouverture · 45 secondes

> J’ai conçu une approche de stationnement automatique qui combine imitation et apprentissage par renforcement. Le cas étudié est la marche arrière dans une place entre deux voitures. π0.5 reçoit les images, la consigne et l’état du véhicule, puis propose une courte séquence de braquages et de vitesses cibles. J’ai prévu de conserver cette politique comme référence et de limiter SAC à des corrections locales. J’ai défini la comparaison dans CARLA sur les mêmes positions initiales, avec quatre critères principaux : réussite du stationnement, collisions, erreur de position et erreur de cap. Cela permet de vérifier si une amélioration de la précision finale se paie par davantage d’accrochages ou de manœuvres interrompues.

## Présentation STAR dans les trois langues

### Français

**Stationnement autonome avec π0.5 · Chercheur**  
Conception · Apprentissage par imitation et par renforcement · Mai – déc. 2025

- **Outils** — π0.5 (VLA), LoRA, Soft Actor-Critic (SAC), CARLA.
- **Contexte** — Étudier le stationnement en marche arrière entre deux véhicules dans CARLA.
- **Mission** — Concevoir une politique qui exploite les images et la consigne pour rejoindre la place désignée.
- **Actions** — Prévoir une adaptation de **π0.5 par imitation** sur des manœuvres simulées, puis une correction bornée du braquage et de la vitesse cible par SAC.
- **Résultats** — Définir un **protocole en boucle fermée** pour comparer les deux politiques sur le taux de réussite, les collisions et les écarts de position et de cap.

### English

**Autonomous Parking with π0.5 · Researcher**  
System design · Imitation and reinforcement learning · May – Dec 2025

- **Tools** — π0.5 (VLA), LoRA, Soft Actor-Critic (SAC), CARLA.
- **Situation** — Investigated how to reverse into a bay between two parked vehicles in CARLA.
- **Task** — Designed a policy to reach a designated bay using camera images and a parking instruction.
- **Action** — Specified **imitation learning for π0.5** from simulated manoeuvres and bounded SAC corrections to steering and target speed.
- **Results** — Defined a **closed-loop evaluation protocol** to compare both policies on parking success, collisions, final position and heading error.

### 中文

**基于 π0.5 与强化学习的自动泊车方案设计 ｜ 研究员**  
2025.05 – 2025.12

- **技术栈** — π0.5 视觉–语言–动作模型、LoRA、Soft Actor-Critic（SAC）、CARLA。
- **项目背景** — 面向 CARLA 中相邻车位有车的倒车入库场景，研究低速自动泊车。
- **项目任务** — 设计以车载图像和泊车指令为输入的策略，使车辆驶入指定车位并停稳。
- **主要行动** — 设计两阶段方案，先用仿真示范轨迹对 **π0.5 进行模仿学习**，再用 SAC 对转向和目标车速施加有界修正。
- **项目成果** — 制定**闭环评测方案**，在相同初始条件下比较基础策略与残差策略的泊车成功率、碰撞率、终点位置误差和航向误差。

## Architecture à dessiner au tableau

```text
Caméras avant / arrière + instruction + état du véhicule et cible relative
                     │
                     ▼
       π0.5 adapté par imitation avec LoRA
                     │
            séquence nominale (braquage, vitesse signée)
                     │ première paire ou court préfixe
                     ├─────────────────────────┐
                     ▼                         ▼
       Politique résiduelle SAC        Référence VLA seul
       contexte, écart, commande               │
                     │                         │
                     ▼                         │
       commande nominale + correction bornée   │
                     └────────────┬────────────┘
                                  ▼
             Interface véhicule et physique CARLA
                                  ▼
                 nouvelle observation à l’instant suivant
```

| Sous-système | Entrées et sorties | Question à savoir traiter |
|---|---|---|
| Désignation de la place | Instruction, identifiant de place et pose relative de la cible dans le repère ego | « Gare-toi à droite » est ambigu si trois places sont libres. Définir comment la cible est fournie et quel degré de précision est supposé. |
| Perception et état | Vues avant et arrière, vitesse signée, braquage précédent, pose relative de la place | L’image arrière renseigne le dégagement, tandis que l’avant peut balayer la voiture voisine lorsque le véhicule braque en reculant. |
| Politique de base | π0.5 produit un segment de commandes continues | À chaque réobservation, exécuter seulement le premier pas ou un court préfixe limite l’accumulation d’une erreur initiale. |
| Correction résiduelle | SAC produit deux corrections continues bornées, pour le braquage et la vitesse cible | Comparer au même VLA sans correction permet d’attribuer une différence à la seconde politique. |
| Interface véhicule | Convertit angle et vitesse cible en direction, accélérateur, frein et sens de marche | Une vitesse négative désigne la marche arrière. Un adaptateur doit gérer le passage par zéro et la sélection de marche, puis appliquer les mêmes limites à toutes les politiques. |
| Évaluation | Emprise du véhicule, géométrie des places, contacts, cap et vitesse mesurés dans le simulateur | Distinguer les états exacts disponibles pour le calcul des scores des entrées réellement accordées à la politique. |

**Pourquoi choisir π0.5 ?** C’est un VLA conçu pour la robotique. L’implémentation de référence combine vision SigLIP, contexte de type PaliGemma et expert d’action continu entraîné par *flow matching*. Le préentraînement fournit un point de départ multimodal. La signification « angle de braquage / vitesse » est définie et apprise dans l’adaptation automobile. Le champ de vecteurs du flow matching transforme un bruit en séquence d’actions ; SAC apprend ensuite une correction à partir des récompenses obtenues en interaction. Ce sont deux mécanismes d’apprentissage distincts. [Article π0.5](https://www.pi.website/download/pi05.pdf) · [Modèle openpi](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)

**Chronologie à connaître.** Les auteurs ont annoncé π0.5 en avril 2025. La publication du modèle dans openpi est datée de septembre 2025. Le CV conserve la période globale mai–décembre ; pour dater une éventuelle expérimentation sur les poids publics, s’appuyer sur les traces correspondantes. [Annonce d’avril](https://www.pi.website/blog/pi05) · [Historique openpi](https://github.com/Physical-Intelligence/openpi#updates)

## Construire les démonstrations et adapter la sortie continue

1. **Définir le scénario initial.** Tirer une place cible, deux véhicules voisins et un départ dans l’allée. Faire varier la distance d’approche, le décalage latéral, l’orientation et le côté de la place. Garder des configurations entières pour le test. Commencer par des obstacles statiques rend les échecs d’apprentissage plus faciles à diagnostiquer.
2. **Créer des démonstrations avec les bons signaux.** Une référence possible est un planificateur Hybrid A* avec un contrôleur de suivi adapté à la marche arrière. Un pilote expert en simulation constitue une autre source. Enregistrer à la même horloge images, pose, vitesse signée, angle demandé, place cible et instant d’application. Vérifier manuellement des virages en marche arrière pour contrôler les conventions de signe.
3. **Traiter le transfert entre robot et véhicule.** openpi comporte par défaut une largeur d’action de 32 et un horizon de 50 pas. Pour un prototype, on peut sélectionner un horizon court, conserver la largeur attendue par les projections et superviser les deux canaux utilisés avec un masque explicite. Masquer les vues absentes, normaliser les commandes sur l’entraînement et tester l’aller-retour entre unités physiques et normalisées. [Configuration de référence](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0_config.py)
4. **Entraîner par imitation.** Sur chaque fenêtre, la cible est le segment futur de commandes du démonstrateur. Geler les poids d’origine et apprendre des adaptateurs LoRA dans les projections retenues de l’expert d’action. LoRA ajoute une mise à jour de faible rang `ΔW = (α/r)BA`. Relever les noms des modules entraînables, le pourcentage de paramètres, la perte masquée et les erreurs de commande en unités physiques. [Article LoRA](https://arxiv.org/abs/2106.09685)
5. **Vérifier en boucle fermée.** Une politique peut imiter correctement les commandes d’expert sur ses images et dévier après sa première erreur. Rejouer une manœuvre enregistrée pour tester l’interface, puis laisser la politique contrôler le véhicule et recevoir les observations issues de son propre déplacement.
6. **S’appuyer éventuellement sur un jeu réel.** Le **Dragon Lake Parking Dataset** fournit des trajectoires observées en parking. Il permettrait d’étudier les géométries d’approche ou les vitesses typiques et de mieux choisir les conditions initiales simulées. Des trajectoires en vue extérieure ne fournissent pas automatiquement les images embarquées ni les commandes synchronisées attendues pour l’imitation. L’usage de DLP relève ici d’une extension proposée. [Dépôt du MPC Lab, UC Berkeley](https://github.com/MPC-Berkeley/dlp-dataset)

## Ce que SAC apprend exactement

La commande nominale est `u₀ = (δ₀, v₀)`, en angle de braquage et vitesse cible signée. L’acteur reçoit un état court, la commande nominale et, idéalement, un résumé visuel gelé qui permet de tenir compte des obstacles. Il produit deux valeurs normalisées. La première est multipliée par une amplitude angulaire maximale, la seconde par une amplitude de vitesse maximale. Borner ensuite la commande totale et limiter sa variation dans le temps. Une correction bornée limite l’écart à la base, sans garantir un dégagement autour des obstacles.

**Pendant l’entraînement proposé**, figer le VLA après imitation. Échantillonner des trajectoires dans CARLA et stocker les transitions du correcteur dans une mémoire de rejeu. Définir la même convention pour l’acteur, les critiques et la mémoire : par exemple, les critiques évaluent le résidu proposé, avec la commande nominale incluse dans l’état. Conserver également la commande réellement exécutée après saturation à des fins de diagnostic. Une fois la politique de base figée, la distribution de ses commandes ne change plus du fait de son propre entraînement. Si son échantillonnage reste stochastique, inclure le nominal effectivement tiré dans chaque transition.

**Mise à jour SAC.** Les deux critiques estiment la valeur d’un couple état–résidu. La cible utilise la récompense, le minimum des valeurs cibles suivantes et un terme d’entropie. L’acteur cherche un résidu qui procure un bon retour avec l’exploration régulée par la température. Distinguer un terminal physique (collision, réussite) d’une interruption technique ou d’une limite de temps pour traiter correctement l’amorçage de valeur. Au test, figer le correcteur et préciser la convention de tirage des deux politiques. [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) · [Apprentissage résiduel en commande robotique](https://arxiv.org/abs/1812.03201)

**Exemple sans unité ambiguë.** Si la base propose −12° et −0,80 m/s et que le résidu vaut +2° et +0,10 m/s, la demande devient −10° et −0,70 m/s avant limitation. Avec une convention de vitesse positive vers l’avant, le véhicule recule moins vite. Le signe de l’angle doit être défini indépendamment du sens de marche. Dans un modèle bicyclette, `ψ̇ = v tan(δ)/L` : à angle identique, le signe de la variation de cap s’inverse en marche arrière. Le champ `steer` de CARLA est normalisé ; il faut une conversion entre angle physique et interface véhicule. [API du simulateur](https://carla.readthedocs.io/en/latest/python_api/#carlavehiclecontrol)

## Récompense, réussite et cas qui trompent les métriques

Une récompense de conception peut combiner progression vers la place, alignement, pénalité de collision, coût de variation de commande et prime terminale. Pour la progression, mesurer la variation d’un potentiel entre deux instants évite de payer indéfiniment le simple fait de rester près de la cible. Un coût à la distance euclidienne à chaque instant peut décourager une manœuvre nécessaire consistant à avancer d’abord pour mieux reculer. Comparer les trajectoires obtenues lorsque le coût est modifié.

Un **succès proposé** exige simultanément que l’emprise complète du véhicule soit dans la place désignée, que le cap corresponde au sens de stationnement, que la vitesse reste faible pendant un intervalle de confirmation et qu’aucun contact ne soit survenu pendant l’épisode. Prévoir des catégories distinctes « mauvaise place », « collision », « hors délai » et « dépassement de ligne ». Les seuils de position et de cap sont des paramètres de l’évaluateur, annoncés avant les essais.

| Cas | Mauvaise interprétation | Vérification utile |
|---|---|---|
| Centre du véhicule à 10 cm de la cible | Déclarer la réussite alors qu’un coin dépasse de la place | Tester l’emprise dans le polygone, puis mesurer l’angle entre véhicule et place |
| Le robot d’essai virtuel reste immobile | Peu de collisions peut sembler performant | Publier aussi réussite, expirations et durée |
| Le véhicule accroche un voisin puis se replace | La pose finale donne l’impression d’un succès | Conserver un drapeau de collision sur tout l’épisode |
| Deux orientations diffèrent de 180° | Une géométrie de rectangle peut sembler bien alignée | Utiliser une erreur de cap orientée si la marche arrière est exigée |
| La politique progresse puis repart en boucle | La récompense intermédiaire augmente sans stationnement | Examiner le retour par terme, la durée, les inversions et le score terminal |

## Évaluation comparative en boucle fermée

| Politique | Ce que la comparaison mesure |
|---|---|
| Planification géométrique + suivi | Niveau de référence pour les mêmes contraintes de géométrie et de dynamique. Indiquer les informations privilégiées du planificateur. |
| π0.5 adapté par imitation | Qualité de la manœuvre nominale et sensibilité aux départs hors distribution. |
| π0.5 + résidu SAC | Valeur ajoutée de la correction. Utiliser les mêmes limites, observations de base, scénarios et budgets de temps. Si SAC reçoit des informations supplémentaires, tester séparément cet avantage. |
| SAC sans π0.5, en ablation | Utilité du prior d’imitation à nombre d’interactions égal. |
| Résidu désactivé après apprentissage | Contrôle logiciel : avec les mêmes tirages, retrouver les trajectoires nominales lorsque le résidu est forcé à zéro. |

**Mesures primaires.** Taux de réussite et taux de collision sur tous les épisodes. Erreur finale de position en mètres et erreur de cap en degrés. Mesurer ces erreurs au dernier état valide pour tous les épisodes où elles sont définies, puis également sur les seuls succès avec le dénominateur explicite. Un planificateur qui abandonne les cas difficiles peut paraître très précis si l’on regarde seulement ses réussites.

**Mesures secondaires.** Durée et distance de manœuvre, changements de sens, dégagement minimal, variation de braquage, vitesse à l’entrée dans la place et temps d’inférence de bout en bout. Un correcteur qui gagne un centimètre au prix de multiples reprises peut dégrader l’usage. Distinguer absence d’obstacle et absence de détection dans la mesure du dégagement.

**Comparaison statistique.** Figurer dans le rapport l’identifiant du parking, la place, la graine, le départ et la géométrie des voisins. Réutiliser les épisodes exacts entre méthodes. Compter les cas « succès pour les deux », « seulement base », « seulement base + SAC » et « échec pour les deux ». Répéter l’entraînement avec plusieurs graines avant d’attribuer une différence au choix d’algorithme. Réserver des configurations de places et des perturbations jamais utilisées pour régler la récompense.

**Exemple de calcul entièrement fictif.** Sur 20 épisodes appariés, imaginer 11 succès communs, 1 succès uniquement pour la base, 4 uniquement avec correction et 4 échecs communs. Le taux est de 12/20 = 60 % pour la base et 15/20 = 75 % avec correction, soit +15 points sur ce jeu fictif. Le cas perdu mérite une revue et la taille de l’échantillon est faible. Ces chiffres illustrent le calcul. Aucun de ces pourcentages ne figure dans les CV.

## Diagnostic · « Le véhicule s’aligne mais accroche le voisin avant »

1. Rejouer le même départ avec les deux politiques, la même caméra et les mêmes tirages de la base. Marquer le premier instant de divergence des commandes, puis le premier contact.
2. Superposer la trajectoire du centre et les quatre coins. Lors d’un braquage en reculant, le balayage de l’avant peut expliquer une collision invisible sur le trajet du centre.
3. Examiner côte à côte image avant, image arrière, commande nominale, correction et commande appliquée. Si le résidu sature en direction du voisin, tester sa sensibilité à la proximité de l’obstacle et l’information dont il dispose.
4. Contrôler les conversions d’angle et de signe de vitesse. Rejouer une commande simple avec braquage constant dans chaque sens. Une seule erreur de repère peut produire un échec qui ressemble à un défaut d’apprentissage.
5. Tester une correction à la fois : entrée visuelle supplémentaire, pénalité de proximité ou borne résiduelle modifiée. Rejouer le jeu entier afin de vérifier que la correction du cas particulier ne dégrade pas les manœuvres étroites.

## Questions de relance avec réponses

1. **En quoi est-ce différent de RoadVLA ?** RoadVLA prédit une trajectoire ego en boucle ouverte sur nuScenes. Ici, les commandes modifient l’état du véhicule dans CARLA et déterminent les observations suivantes. Le succès se mesure à l’échelle de la manœuvre.
2. **Pourquoi une politique résiduelle ?** Pour conserver la manœuvre nominale issue de l’imitation, faciliter l’exploration autour de commandes plausibles et isoler l’effet du RL par une comparaison appariée. Une base qui vise la mauvaise place reste un problème que de petits résidus corrigeront difficilement.
3. **Pourquoi utiliser SAC ?** Les corrections de direction et de vitesse sont continues. SAC permet de réutiliser les interactions via la mémoire de rejeu. Le coût supplémentaire est le réglage des critiques, de l’exploration et de la récompense. Un correcteur classique est aussi une référence pertinente.
4. **Pourquoi un VLA si la pose cible est déjà fournie ?** Le modèle peut exploiter le contexte visuel et la consigne, mais l’apport n’est pas acquis. Tester une politique géométrique puis retirer le texte ou la vision. Une consigne constante ne démontre pas la compréhension du langage.
5. **Comment tester la compréhension de la consigne ?** Sur la même vue et le même état, changer la cible de façon cohérente et mesurer quelle place est effectivement atteinte. Comparer instruction seule, identifiant de place et pose explicite. Une place géométrique fournie au modèle peut suffire à résoudre la tâche.
6. **Pourquoi des démonstrations simulées ?** Elles fournissent des observations embarquées et des commandes synchronisées sous une dynamique contrôlable. DLP pourrait renseigner le réalisme des départs. La généralisation du simulateur au monde réel demanderait sa propre validation.
7. **Que se passe-t-il si l’expert ne réussit que des cas simples ?** Le corpus est biaisé. Journaliser les échecs de génération par famille de places, contrôler la couverture et séparer la difficulté de l’environnement de celle de l’apprentissage.
8. **Comment éviter l’utilisation d’informations privilégiées ?** L’évaluateur peut accéder aux polygones exacts et aux collisions CARLA. Pour chaque entrée acteur, documenter si elle vient d’une caméra, d’une localisation ou d’une vérité terrain simulée. Fournir les mêmes entrées aux politiques comparables.
9. **Que signifie une collision rare en évaluation ?** Il faut son dénominateur, la répartition des scénarios et un intervalle d’incertitude. Zéro contact sur un petit jeu ne suffit pas à conclure à une absence de risque.
10. **Comment identifier une commande instable ?** Examiner la fréquence des changements de signe, la variation de direction, les inversions de marche et leur relation aux images. Un écart de cap faible en fin de manœuvre peut masquer des reprises brusques.
11. **Que coûterait le fonctionnement temps réel ?** Mesurer perception, génération du segment, résidu, conversion et latence entre dernier capteur et commande physique. Une fréquence élevée du correcteur ne compense pas une observation visuelle périmée.
12. **Quelle est ta contribution personnelle défendable avec le dossier actuel ?** La formulation du problème, la séparation entre politique nominale et correcteur, le choix des métriques et le protocole pour attribuer un éventuel gain. Une performance obtenue exigerait un export de trajectoires, des contacts et des résultats par épisode.
13. **Quelle serait la première expérience ?** Rejouer une démonstration avec l’adaptateur véhicule pour vérifier que les unités, l’angle, le sens de marche et l’horloge sont cohérents. Démontrer ensuite que l’évaluateur distingue véhicule centré, mauvaise place, coin hors marquage et collision.
14. **Quelles pièces conserver pour répondre « montrez-moi » ?** Configuration des observations et des actions, version du simulateur et du checkpoint, identifiants des scénarios, vidéo d’un succès et d’un échec, commandes avant/après limitation et fichier de résultats par épisode.

**Réponse courte en chinois.** 这个项目面向低速倒车入库。我设计了由基础策略和残差策略组成的两阶段方案。π0.5 根据相机图像、车位指令和车辆状态生成转向与目标车速，SAC 在此基础上学习有界修正。为了判断强化学习是否真正有用，我设计了相同起点、相同车位和相同障碍物布局的闭环对照实验，同时统计泊车成功率、碰撞率、终点位置误差和航向误差。目前可以展示的是方案和评测设计，实际性能需要用逐回合记录验证。

## Mode opératoire de reproduction

Le [dépôt de stationnement](https://github.com/StiphenLi/pi05-autonomous-parking) contient la géométrie, l’expert, le collecteur, les politiques, l’entraînement, les métriques et le service de fine-tuning. La reconstruction comporte un banc léger qui a été exécuté et un parcours visuel qui se lance sur une installation CARLA/openpi. Les résultats mesurés plus bas proviennent de la reconstruction CPU. Ils sont distincts du projet de conception daté dans le CV et du petit tableau fictif utilisé plus haut pour expliquer les comparaisons appariées.

### Pourquoi valider le banc cinématique avant le modèle visuel ?

Un système peut échouer à cause de la géométrie, du sens de marche, de l’actuation, de la perception ou de l’apprentissage. Le banc léger permet de retirer deux inconnues : la perception et la latence d’un grand modèle. Si un expert ayant accès à la pose exacte ne sait pas garer le véhicule, une longue adaptation de π0.5 serait difficile à diagnostiquer. Le code commence par un expert à géométrie connue, le teste des deux côtés, ajuste un élève léger puis entraîne le résidu sur cet élève. Le chemin CARLA remplace ensuite dynamique et observations par une simulation visuelle, avec sa propre campagne supervisée.

### Lire une transition d’apprentissage

Au pas k, l’état court donne la position relative de la place, le cap, la vitesse, le braquage précédent et le côté de l’approche. Ajouter la commande nominale à cet état pour l’acteur et les critiques SAC. Si le correcteur produisait toujours la même correction pour deux commandes de base différentes, la politique combinée pourrait tourner dans deux sens opposés depuis une même pose. Stocker le résidu choisi et la récompense de la commande réellement exécutée, après saturation. À l’instant suivant, recalculer le nominal à partir de l’observation du véhicule déplacé. Une collision ou un succès est terminal. Pour une expiration, Stable-Baselines3 peut amorcer sur le dernier état ; le wrapper retourne donc le bon nominal dans cette observation terminale de temps limité.

**Convention de cible.** L’état cinématique utilise l’essieu arrière. L’évaluateur teste les quatre coins et l’erreur de position du centre de carrosserie. Confondre ces deux points introduirait un biais de 1,17 m dans la maquette, même avec un cap exact. Le code CARLA lit aussi la boîte englobante du véhicule simulé et les événements de contact pour vérifier l’emprise réelle.

**Mise au point d’une campagne visuelle.** Avant toute optimisation longue, exporter un épisode, visualiser l’image arrière au début du braquage et vérifier qu’une vitesse cible négative correspond à un recul dans le journal CARLA. Tester une seule fenêtre d’apprentissage avec deux canaux. Contrôler que les gradients correspondent aux poids LoRA, sauvegarder puis recharger le modèle, enfin faire un appel WebSocket sur l’observation initiale. Une fois ce circuit fermé, lancer le budget proposé de fine-tuning et séparer validation des checkpoints et évaluation finale. Le protocole distingue le budget envisagé pour cette branche et les 6 000 mises à jour d’environnement réellement demandées à SAC sur le banc CPU.

### Comment interpréter une régression ?

Pour chaque graine, comparer `nominal_steer` à `applied_steer` puis relier le premier écart à la pose du véhicule au pas suivant. Sur un stationnement en marche arrière, un faible résidu maintenu de nombreuses étapes déplace sensiblement l’avant du véhicule. Trois hypothèses sont à départager sur des graines de développement : exploration trop forte en fin d’apprentissage, récompense de progression qui tolère une approche trop proche du voisin, ou politique nominale déjà presque parfaite dans cette famille de poses. Tester une hypothèse et un changement à la fois. Une référence forte et un résultat négatif constituent une expérience interprétable.

### Commandes, interfaces et campagne de référence

Les commandes ci-dessous se lancent depuis le clone du dépôt associé à cette fiche.

### 1. Reproduire le banc CPU

Depuis la racine du clone, installer Python 3.11 ou 3.12, créer et activer un environnement virtuel. Pour l’imitation seule, NumPy suffit. Les dépendances RL ajoutent PyTorch, Gymnasium et Stable-Baselines3.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m parking.experiment demos --episodes 32 --seed 0
python -m parking.experiment train-rl --steps 6000 --seed 42
python -m parking.experiment evaluate --episodes 20 --seed 2000000 --compare-rl
```

Par défaut, ces commandes écrivent `runs/parking/imitation.npz`, `residual.zip`, `evaluation.csv` et `evaluation.json`. Les résultats de la campagne de référence figurent dans `reference/`. Les graines de test commencent à 2 000 000, au-delà du domaine des graines générées par l’environnement RL. Une nouvelle campagne d’étude peut utiliser `--steps 30000` ou davantage, avec un dossier distinct et plusieurs graines d’entraînement.

### 2. Géométrie et expert de démonstration

Le repère du parking a son axe longitudinal de place selon +y. Le calcul cinématique utilise le milieu de l’essieu arrière. L’empattement est 2,65 m, l’enveloppe 4,38 × 1,82 m et le centre de carrosserie est situé à 1,17 m devant l’essieu de référence. La place mesure 2,96 × 5,43 m. Deux voitures voisines limitent le dégagement latéral. Les départs sont tirés des deux côtés avec perturbation en position et cap.

**Construction de l’expert.** Partir de la pose garée et simuler une sortie en marche avant. Le tracé est d’abord rectiligne jusqu’au dégagement de l’avant du véhicule, puis décrit un arc de rayon 5 m. Parcourir cette courbe en sens inverse fournit une géométrie de référence réalisable en marche arrière. Un contrôleur de poursuite vise un point plus près de la place sur cette courbe. Il réduit la vitesse à l’approche de la pose finale. Cette méthode traite une famille définie de places et de géométries. Un parking arbitraire demanderait un planificateur capable de choisir d’autres manœuvres.

**Simulation.** Les mises à jour se font à 10 Hz. L’état de la bicyclette comprend position, cap, vitesse et braquage. Le pas utilise un arc de courbure constante avec limites sur les variations de vitesse et de braquage. Le test de collision projette les contours rectangulaires sur les axes séparateurs. Le succès exige l’emprise entière dans la place, une erreur de cap inférieure ou égale à 8°, une vitesse sous 0,055 m/s pendant six pas consécutifs et aucune collision. L’épisode expire après 230 pas. Ces seuils ont été choisis pour cette étude.

### 3. Apprentissage et interfaces

| Bloc | Contrat et justification |
|---|---|
| État court | Sept valeurs : écarts longitudinaux et latéraux vers la cible dans le repère ego divisés par 12 m, sinus et cosinus de l’erreur de cap, vitesse et braquage normalisés, côté d’approche. La pose de la place est supposée connue. |
| Action nominale | Deux valeurs entre −1 et 1. La première commande un angle, amplitude 0,58 rad. La seconde commande une vitesse signée, amplitude 1,35 m/s. Une valeur négative de la deuxième composante correspond à la marche arrière. |
| Imitation CPU | Régression ridge sur des caractéristiques de Fourier aléatoires. Le script collecte les démonstrations qui réussissent, puis interroge l’expert sur les états visités par l’élève pendant trois passes de type DAgger. Cette étape lui apprend à revenir après une petite erreur. |
| Imitation π0.5 | Deux images RGB 224 × 224, les sept valeurs d’état et une consigne de stationnement. L’expert d’action génère dix pas. Les deux canaux automobiles sont supervisés par flow matching ; un filtre limite les mises à jour aux paramètres LoRA. La politique applique le premier pas avant de réobserver. |
| Résidu SAC | L’acteur MLP reçoit les sept valeurs et la commande nominale mise en cache. Il produit deux corrections, bornées à ±0,22 en direction normalisée et ±0,20 en vitesse normalisée. La commande totale est ensuite saturée. Les deux critiques apprennent la valeur du résidu dans cet état. |
| Évaluation | La position du centre et le cap sont mesurés à l’arrêt, au contact ou à l’expiration. L’export conserve toutes les issues, y compris collisions et abandons. |

Le correcteur obtient `2 × progression vers la cible − 0,025 − 0,04 × variation absolue cumulée des deux commandes` par pas. Il reçoit +20 pour la réussite, −24 au contact et −4 à l’expiration. La récompense rend visible une hypothèse réfutable : approcher la place tout en pénalisant les contacts suffit-il à préserver le balayage de l’avant ? Les essais CPU montrent que ce n’est pas acquis. L’entraînement utilise deux couches de 64 unités, taux 0,0003, gamma 0,98, coefficient de mise à jour de la cible 0,005, lots de 128, 256 pas d’exploration initiale et une mémoire de 100 000 transitions. [SAC](https://arxiv.org/abs/1801.01290) · [Implémentation Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)

### 4. Collecter les démonstrations CARLA

Utiliser un **serveur CARLA 0.9.15 dédié à cette expérience**. À l’initialisation, le backend génère une carte OpenDRIVE plate et remplace la carte du serveur ciblé. Il dessine la place, crée les véhicules, installe deux caméras et un capteur de collision, puis passe en mode synchrone. À la fermeture, il détruit ses acteurs. Le rendu des caméras doit rester actif, même en mode hors écran. Les angles changent de signe entre le repère mathématique et celui de CARLA. Le backend effectue cette conversion dans les deux sens. [Synchronisation CARLA](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/) · [Capteurs](https://carla.readthedocs.io/en/0.9.15/ref_sensors/)

Dans un environnement client Python **3.10** avec le serveur déjà lancé sur le port 2000 :

```bash
python -m pip install -r requirements-carla.txt
python -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 4 --out runs/carla-check
python -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out runs/carla-train
```

Vérifier les succès de l’expert avant de collecter à grande échelle. Les fichiers `episode_<graine>.npz` contiennent pour chaque pas `front,rear,state,actions` dans l’ordre temporel. Chaque image est immédiatement antérieure à sa commande. Le collecteur écarte les échecs des démonstrations supervisées et affiche leur nombre. Un dossier de séquences déjà rempli est refusé pour éviter de mélanger deux collectes. Conserver un jeu de places et de départs réservé à la validation et un troisième au test. La consigne est constante dans cette expérience. Le test mesure l’aptitude à rejoindre la place donnée, et ne qualifie pas la compréhension générale du langage.

### 5. Adapter le véritable π0.5

Sur Linux avec GPU compatible JAX, utiliser l’environnement officiel openpi et le commit ci-dessous. Le modèle préentraîné et les données CARLA sont des entrées externes. La mémoire nécessaire dépend du batch et du matériel. La documentation openpi donne ses estimations pour l’adaptation LoRA. Les trois commandes de préparation et d’entraînement utilisent le même identifiant de dataset et le même dossier de travail. Les exemples supposent deux clones voisins, `pi05-autonomous-parking` et `openpi`, et une variable `PARK` pointant vers le premier. [Installation et checkpoints openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)

```bash
# Depuis le répertoire qui contient le clone du projet
export PARK="$PWD/pi05-autonomous-parking"
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
export OPENPI="$PWD"
export HF_LEROBOT_HOME="$PARK/runs/lerobot"
uv run python "$PARK/pi05_pipeline.py" convert --openpi "$OPENPI" --episodes "$PARK/runs/carla-train/episodes"
uv run python "$PARK/pi05_pipeline.py" stats --openpi "$OPENPI" --work "$PARK/runs/pi05"
uv run python "$PARK/pi05_pipeline.py" train --openpi "$OPENPI" --work "$PARK/runs/pi05" --batch 2 --steps 4000
```

Le convertisseur écrit les épisodes à 10 Hz au format attendu par la version LeRobot d’openpi. Le schéma réutilise les clés d’images du pipeline LIBERO. Ici `image` est la caméra avant et `wrist_image` transporte la caméra arrière. Les mêmes clés sont utilisées à l’inférence. Les deux actions sont **absolues dans l’espace de commande normalisé**. La transformation en deltas articulaires est désactivée. La normalisation est ajustée sur les épisodes d’entraînement. Les paramètres d’origine proviennent de `pi05_base`. Le code verrouille la révision openpi avant de limiter la perte du champ de vecteurs aux deux canaux supervisés. Il conserve le format de projection du checkpoint. Pour reprendre une campagne interrompue, ajouter `--resume` avec le même nom d’expérience.

Choisir un dossier de pas numérique réellement présent sous `runs/pi05/checkpoints/pi05_central_parking/parking_lora`. Vérifier la présence de `params` et `assets`. Lancer le service dans l’environnement openpi en remplaçant la valeur de `CHECKPOINT` par ce dossier :

```bash
uv run python "$PARK/pi05_pipeline.py" serve --openpi "$OPENPI" --work "$PARK/runs/pi05" --checkpoint "$CHECKPOINT" --port 8000
```

### 6. Apprendre et évaluer le résidu avec π0.5 dans la boucle

Dans l’environnement client Python 3.10 de CARLA, installer aussi le petit client WebSocket depuis **le même clone openpi**. Le serveur de politique écoute sur localhost. Lancer client et serveurs sur la même machine ou établir un accès local aux ports. Sur Windows, remplacer les variables Bash par les chemins correspondants.

```bash
python -m pip install -e "$OPENPI/packages/openpi-client"
cd "$PARK"
python -m parking.experiment train-rl --backend carla --policy pi05 --steps 30000 --seed 42 --out runs/carla-sac
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 2000000 --episodes 30 --compare-rl --out runs/carla-sac
```

Les branches nominale et résiduelle reçoivent les mêmes configurations initiales. Le générateur π0.5 peut tirer un bruit différent entre passages. Pour quantifier cette variabilité, répéter l’évaluation sur plusieurs tirages et sur plusieurs graines d’apprentissage. Archiver adresse/version de politique, empreinte du checkpoint, table par épisode et exemples d’échecs. Pour un test d’attribution déterministe, figer également la clé de bruit ou mettre le nominal en cache sur des observations strictement identiques.

### 7. Résultats rejoués et diagnostic

| Banc CPU, 20 graines réservées | Imitation légère | Imitation + SAC, 6 000 pas |
|---|---:|---:|
| Réussites | 20/20 | 0/20 |
| Collisions | 0/20 | 20/20 |
| Erreur moyenne du centre au terme de l’épisode | 0,114 m | 2,153 m |
| Erreur moyenne de cap | 0,429° | 23,085° |

L’expert a fourni 32 démonstrations acceptées. Après agrégation des états de rattrapage, l’imitation a utilisé 12 086 états étiquetés. Dans cette géométrie étroite et sur cette graine, SAC dégrade un nominal déjà solide. Une expérience suivante doit tester une pénalité explicite sur l’amplitude du résidu, différentes bornes et une validation séparée pour choisir le checkpoint. Conserver les vingt graines de test pour le jugement final. Ces résultats CPU ne mesurent pas le transfert visuel de π0.5. Le parcours lourd demande une exécution dédiée avant de lui attribuer un taux de réussite.

**Ordre de diagnostic.** Si l’expert CARLA échoue sur tous les épisodes, vérifier d’abord repère, sens de marche, dimensions et frein de l’interface. Si les images arrivent en décalage, comparer les numéros de frame et l’horloge synchrone. Si l’expert réussit et π0.5 échoue, vérifier ordre avant/arrière, ordre direction/vitesse et dénormalisation, puis comparer quelques commandes en rejeu hors ligne. Si seul le résidu échoue, comparer ses corrections avant saturation au dégagement et à l’instant du premier contact.

**Carte du code.** `parking/core.py` définit la géométrie, l’expert et le banc CPU. `parking/carla_backend.py` implémente la simulation visuelle. `parking/policies.py` réunit l’imitation légère et le client π0.5. `pi05_pipeline.py` gère données, fine-tuning et serveur. `parking/experiment.py` orchestre collecte, optimisation et comparaison. `test_parking.py` vérifie la géométrie, les deux côtés d’approche et la mémorisation d’un contact.
