# Cinq phrases personnelles — inférence réellement exécutée

Run : `sst2-bert-full-replication-seed42-v2`. Nouveau run indépendant ; ne remplace pas le BERT historique.

Les sentiments attendus sont des interprétations humaines, sans labels officiels ni métrique de généralisation.

| Phrase | Interprétation humaine | Prédiction | P(négatif) | P(positif) |
|---|---|---|---:|---:|
| This film won me over with its warm characters and beautifully paced ending. | positif attendu | 1 | 0.000286 | 0.999714 |
| I found the story tedious, the acting wooden, and the ending deeply unsatisfying. | négatif attendu | 0 | 0.999392 | 0.000608 |
| The performances are excellent, although the uneven story left me frustrated. | mixte, tendance négative possible | 1 | 0.000708 | 0.999292 |
| I would not say this film is a waste of time. | négation indirecte, tendance positive possible | 0 | 0.992592 | 0.007408 |
| Wonderful, another predictable twist that I could see coming from the opening scene. | ironie possible, tendance négative attendue | 1 | 0.005069 | 0.994931 |

Négation indirecte, opinion mixte et ironie possible sont illustratives : une divergence ne démontre pas un mécanisme causal.
Les probabilités softmax ne garantissent pas une bonne calibration.
