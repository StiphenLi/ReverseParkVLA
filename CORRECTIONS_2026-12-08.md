# Corrections du 8 décembre 2026

Base examinée : `d051cc3`. Aucun entraînement, téléchargement de poids/données, serveur CARLA, épisode, simulation ou rejeu des résultats de référence n'a été lancé pendant cette correction.

## Défauts corrigés

- **Sortie automobile π0.5** : la configuration héritait de `LiberoOutputs`, qui expose sept canaux. `ParkingDataConfig` conserve le repack compatible avec LeRobot et les deux vues, mais utilise `ParkingOutputs` pour exposer exactement `[braquage, vitesse_signée]`, après dénormalisation. La tête préentraînée reste à 32 dimensions, les actions étiquetées restent à deux dimensions, le modèle spécifique supervise ces deux canaux ; aucune modification incompatible de forme des poids préentraînés.
- **Contrat client** : un bloc vide causait `IndexError`, les canaux supplémentaires et les valeurs non finies après le premier pas étaient acceptés. Les clients en ligne et hors ligne exigent désormais un bloc non vide, deux canaux et des valeurs finies. Seule la première paire est exécutée, après saturation dans [-1, 1]. Les métriques hors ligne portent sur cette commande saturée.
- **Collisions CARLA** : `score(body=...)` vérifiait aussi les obstacles fictifs aux dimensions CPU. Cela pouvait déclarer une collision malgré l'absence de contact entre les corps CARLA mesurés. Les appels avec carrosserie mesurée utilisent désormais le contact calculé par le backend à partir des acteurs réels et du capteur ; le banc bicyclette conserve son test géométrique.
- **Provenance temporelle des données** : le backend contrôle l'égalité de frame et d'horodatage des caméras. La collecte conserve `frame` et `timestamp` avant la commande. La conversion vérifie toute la collection avant la création de LeRobot : frames consécutives, temps espacés de 0,1 s, RGB uint8 224×224, états N×7, commandes N×2 finies et bornées. Les anciennes collectes sans temps doivent être refaites pour l'entraînement. `load_episode` garde une lecture legacy explicite pour l'inspection hors ligne, qui ne prouve pas leur synchronisation.

## Interfaces examinées et conservées

Le repack LIBERO correspond bien aux clés créées (`image`, `wrist_image`, `state`, `actions`) ; l'adaptateur les transforme vers les clés modèle. Il n'y avait pas de raison de changer ces clés. Les statistiques sont calculées avant le padding sur sept états et deux actions, uniquement sur le jeu d'entraînement. Les transforms de modèle padent ensuite à 32, et l'inférence recharge les statistiques du checkpoint. Les commandes sont absolues, donc aucune conversion delta n'est activée.

Le filtre entraîne les adaptateurs LoRA de l'expert d'action et gèle les autres paramètres. La loss est limitée aux deux canaux automobiles. Le masque de la troisième image inactive et l'injection de l'état discrétisé suivent openpi fourni. Cette cohérence a été examinée dans le code vendored ; elle n'est pas une validation GPU du modèle.

Gymnasium distingue bien collision/succès (`terminated`) de la limite de temps (`truncated`). Le timeout conserve une véritable commande nominale dans l'observation suivante pour le bootstrap SAC. Une fixture numérique protège ce comportement existant. Les bornes du résidu, la récompense et les hyperparamètres n'ont pas été retouchés.

## Vérifications effectuées

Dans l'environnement NumPy/Gymnasium disponible, la commande suivante passe : **9 tests**, sans physique ni apprentissage. Les appels de backend des tests sont des fixtures fixes ; aucune connexion CARLA n'est établie.

```bash
python -m unittest test_contracts test_visual_data test_parking.ParkingTests.test_geometry -v
```

Les défauts de contact, bloc d'action, temps et conversion ont été reproduits avant correction. Les fixtures contrôlent aussi BGRA→RGB, l'élimination des anciennes frames de caméra, l'ordre direction/vitesse et le bootstrap de troncature. Les fichiers Python du projet et du fournisseur ont été compilés statiquement avec `compile()` sans import ni création de modèle. Le test `test_expert_both_sides`, la découverte globale de tests et `replay_reference.py` n'ont pas été exécutés car ils lancent des trajectoires.

## Prérequis externes et ordre de lancement par l'utilisateur

Ces commandes sont des étapes futures et n'ont pas été exécutées ici. Choisir des dossiers `runs/...` ne contenant pas une autre campagne. Ne pas écraser `reference/`.

1. **CPU** : Python 3.11/3.12, dépendances `requirements.txt`. Lancer les neuf tests ci-dessus. Pour lancer ensuite la campagne :

   ```bash
   python -m parking.experiment demos --episodes 32 --seed 0 --out runs/parking-new
   python -m parking.experiment train-rl --steps 6000 --seed 42 --out runs/parking-new
   python -m parking.experiment evaluate --episodes 20 --seed 2000000 --compare-rl --out runs/parking-new
   ```

2. **CARLA** : serveur 0.9.15 dédié et rendu RGB actif, client Python 3.10 avec `requirements-carla.txt`. Le backend remplace la carte du serveur : utiliser une session réservée. Avant toute collecte massive, vérifier l'expert et les deux côtés dans CARLA, puis collecter séparément entraînement, validation et test avec des graines disjointes :

   ```bash
   python -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 4 --out runs/carla-check
   python -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out runs/carla-train
   python -m parking.experiment demos --backend carla --seed 100000 --episodes 20 --save-images --out runs/carla-validation
   ```

3. **π0.5** : machine Linux avec GPU NVIDIA compatible JAX/CUDA12, pilote et mémoire suffisants, Python 3.11, `uv`, accès réseau pour les dépendances verrouillées, tokenizer et poids π0.5 base. Le moteur/client et `uv.lock` sont fournis sous `vendor/openpi`, pas les dépendances ni les poids. L'environnement CARLA et l'environnement JAX sont distincts. Garder le même `HF_LEROBOT_HOME` et le même `--work` pour conversion/statistiques/apprentissage ; le lanceur fixe par défaut le premier à `runs/lerobot`. Ne convertir que l'entraînement :

   ```bash
   python scripts/visual_runtime.py setup
   python scripts/visual_runtime.py convert --episodes runs/carla-train/episodes
   python scripts/visual_runtime.py stats --work runs/pi05
   python scripts/visual_runtime.py train --work runs/pi05 --batch 2 --steps 4000
   ```

4. Choisir un checkpoint produit sous `runs/pi05/checkpoints/pi05_central_parking/parking_lora/<pas>` contenant paramètres et statistiques. Pour reprendre un entraînement, conserver nom d'expérience, chemins et configuration, et fournir `--resume`. Dans deux terminaux :

   ```bash
   python scripts/visual_runtime.py serve --checkpoint /chemin/absolu/du/checkpoint
   python scripts/visual_runtime.py offline --episodes runs/carla-validation/episodes
   ```

5. Une fois le modèle visuel validé, installer le client dans l'environnement CARLA, entraîner le résidu puis comparer sur de nouvelles graines :

   ```bash
   python -m pip install ./vendor/openpi/packages/openpi-client
   python -m parking.experiment train-rl --backend carla --policy pi05 --steps 30000 --seed 42 --out runs/carla-sac
   python -m parking.experiment evaluate --backend carla --policy pi05 --seed 2000000 --episodes 30 --compare-rl --out runs/carla-sac
   ```

## Ce qui reste à valider

Les résultats CPU historiques **20/20 imitation contre 0/20 SAC avec 20 collisions après 6 000 pas** sont conservés. Ils ne démontrent pas un défaut de SAC, ne mesurent pas π0.5 et n'ont pas été recalculés. Les checkpoints et tableaux de référence restent inchangés.

L'import/exécution du runtime Linux JAX/LeRobot, l'initialisation avec les poids réels, les gradients LoRA, la convergence, les dimensions/angles réels Tesla, les contacts asynchrones, le rendu des marquages et la réussite CARLA exigent des exécutions ultérieures. L'état de braquage CARLA reste une estimation de commande et ne modélise pas un capteur d'angle de roue. La comparaison appariée partage les poses initiales mais π0.5 reste stochastique : répéter plusieurs graines et conserver tous les échecs. L'absence de ces validations interdit d'attribuer un nouveau taux de réussite visuel à cette révision.
