# Source du moteur π0.5

Le dossier `openpi` contient le modèle JAX, les composants d’entraînement, le serveur, le client WebSocket et le verrou de dépendances de Physical Intelligence à la révision `215abfb217dbac7d5f1273282331b9b1866c0479`. Les deux scripts utilisés sont `train.py` et `compute_norm_stats.py`. Les exemples pour d’autres robots et les environnements de démonstration ALOHA et LIBERO sont hors du parcours CARLA. Le code spécifique au stationnement se trouve dans `parking/pi05_model.py`, `parking/visual_data.py` et `pi05_pipeline.py`. [Source officielle](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)

Les fichiers `openpi/LICENSE` et `openpi/LICENSE_GEMMA.txt` accompagnent la distribution. Le premier lancement du modèle requiert l’accès au checkpoint public et au tokenizer. Le banc cinématique peut être rejoué hors ligne après installation des dépendances.
