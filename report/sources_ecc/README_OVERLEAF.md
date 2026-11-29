# Rapport ECC — BERT vs TF-IDF sur SST-2

Ce dossier reprend le projet ECC fourni par l'utilisateur : `rapportECC.cls` et les cinq logos sont conservés à l'identique. Le corps de `main.tex` consolide l'expérience historique, la validation croisée indépendante, les deux nouveaux runs Colab et les cinq phrases personnelles réelles. Les nouvelles figures proviennent des CSV vérifiés ; aucune expérience n'est relancée.

## Importer dans Overleaf

1. Compresser le contenu de ce dossier, ou utiliser l'archive locale finale `rapport_ECC_BERT_TFIDF_Overleaf_FINAL.zip`, puis importer ce ZIP comme nouveau projet Overleaf. L'archive initiale fournie par l'utilisateur reste une sauvegarde de l'ancien contenu.
2. Définir `main.tex` comme document principal. Utiliser **pdfLaTeX** ; `biblatex` est configuré avec le backend **BibTeX**, également pris en charge par Tectonic.
3. Les trois élèves sont Tiendrebeogo Baowendsom Arlette, RABO Gueriatou et Serge-Désiré ZOLA. Le bloc des encadrants est retiré sur la couverture, sans modifier la classe ECC. La date de remise est fixée au 29 novembre 2026.
4. Recompiler, parcourir toutes les pages et télécharger le PDF final.
5. Remplacer le rapport PDF du dossier de soumission par cette version, puis revalider le ZIP de soumission et publier la version PDF sur GitHub après autorisation.

## Points d'attention

- La conclusion forme un paragraphe de synthèse dans une section distincte et conserve les mentions du MLM, de `[CLS]` et du fine-tuning.
- La validation croisée à trois folds ne remplace pas la validation officielle à 872 exemples.
- Les cinq phrases personnelles ont été réellement évaluées avec `sst2-bert-full-replication-seed42-v2`, et non avec les poids historiques absents.
- L'étude de l'encodeur gelé conserve un dropout actif pendant l'apprentissage ; elle ne décrit pas une extraction déterministe en mode évaluation.
- `max_df=1.0` est la valeur réellement codée par la baseline, et non `max_df=1` (entier), qui apparaît dans le PDF source et est incorrect sur le plan méthodologique.
- Le PDF officiel est compilé depuis ces sources avec Tectonic 0.17.0. Une recompilation Overleaf peut faire varier légèrement la pagination, sans changer les résultats.

## Fichiers

- `main.tex` — rapport scientifique complet, résumé et 16 sections
- `rapportECC.cls` — classe du template originale
- `bibtex.bib` — bibliographie pertinente pour le projet NLP
- `logos/` — logos du template original
- `figures/` — les sept figures initiales et trois figures de phase 4 issues des exports authentiques
