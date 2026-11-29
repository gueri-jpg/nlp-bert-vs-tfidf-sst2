# Rapport ECC — BERT vs TF-IDF sur SST-2

Ce dossier reprend le projet ECC fourni par l'utilisateur : `rapportECC.cls` et les cinq logos sont conservés à l'identique. Le corps de `main.tex` consolide l'expérience historique, la validation croisée indépendante, les deux nouveaux runs Colab et les cinq phrases personnelles réelles. Les nouvelles figures proviennent des CSV vérifiés ; aucune expérience n'est relancée.

## Importer dans Overleaf

1. Compresser le contenu de ce dossier, ou utiliser l'archive locale finale `rapport_ECC_BERT_TFIDF_Overleaf_FINAL.zip`, puis importer ce ZIP comme nouveau projet Overleaf. L'archive initiale fournie par l'utilisateur reste une sauvegarde de l'ancien contenu.
2. Définir `main.tex` comme document principal. Utiliser **pdfLaTeX** ; `biblatex` est configuré avec le backend **BibTeX**, également pris en charge par Tectonic.
3. Les noms confirmés sont renseignés : Tiendrebeogo Baowendsom Arlette et RABO Gueriatou ; encadrant Serge-Désiré ZOLA. La date de remise est fixée au 29 novembre 2026.
4. Recompiler, parcourir toutes les pages et télécharger le PDF final.
5. Remplacer le rapport PDF du dossier de soumission par cette version, puis revalider le ZIP de soumission et publier la version PDF sur GitHub après autorisation.

## Points d'attention

- La conclusion obligatoire comporte sept lignes et figure dans une section distincte.
- La validation croisée à trois folds ne remplace pas la validation officielle à 872 exemples.
- Les cinq phrases personnelles ont été réellement évaluées avec `sst2-bert-full-replication-seed42-v2`, et non avec les poids historiques absents.
- Frozen BERT a été réellement exécuté : encodeur gelé mais dropout actif au train. La variante préparatoire eval n'a pas été exécutée.
- `max_df=1.0` est la valeur réellement codée par la baseline, et non `max_df=1` (entier), qui apparaît dans le PDF source et est incorrect sur le plan méthodologique.
- Le PDF officiel est compilé depuis ces sources avec Tectonic 0.17.0. Une recompilation Overleaf peut faire varier légèrement la pagination, sans changer les résultats.

## Fichiers

- `main.tex` — rapport scientifique complet, résumé et 16 sections
- `rapportECC.cls` — classe du template originale
- `bibtex.bib` — bibliographie pertinente pour le projet NLP
- `logos/` — logos du template original
- `figures/` — les sept figures initiales et trois figures de phase 4 issues des exports authentiques
