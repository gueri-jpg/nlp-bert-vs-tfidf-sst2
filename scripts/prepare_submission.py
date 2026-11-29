"""Assembler et vérifier les cinq livrables finaux, sans publication ni e-mail."""
from pathlib import Path
import argparse
import hashlib
import json
from shutil import copyfile
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'submission'
ZIP=ROOT/'submission_BERT_vs_TFIDF_SST2_FINAL.zip'
SOURCES={name:ROOT/'notebooks'/name for name in ['bert_vs_tfidf_sst2.ipynb','bonus_frozen_bert.ipynb','experiments_cross_validation.ipynb']}
SOURCES['rapport_final_BERT_vs_TFIDF_SST2.pdf']=ROOT/'report/rapport_final_BERT_vs_TFIDF_SST2.pdf'
NOTICE='''# Soumission — BERT vs TF-IDF sur SST-2

Auteures : Tiendrebeogo Baowendsom Arlette et RABO Gueriatou.
Encadrant : Serge-Désiré ZOLA. Module 7 — Transformers et BERT.

Dépôt : https://github.com/gueri-jpg/nlp-bert-vs-tfidf-sst2

## Ouvrir en priorité

1. **rapport_final_BERT_vs_TFIDF_SST2.pdf** : rapport officiel au format ECC,
   performances, dix erreurs historiques, validation croisée, réplication full,
   Frozen BERT et cinq phrases personnelles réellement testées.
2. **bert_vs_tfidf_sst2.ipynb** : expérience principale historique,
   TF-IDF et BERT full à deux époques ; sorties originales conservées.
3. **bonus_frozen_bert.ipynb** : expériences Colab complémentaires réellement
   exécutées, full reproduit, frozen et cinq prédictions personnelles du full.
4. **experiments_cross_validation.ipynb** : étude indépendante à trois folds
   groupés et quatre époques BERT, sur le train officiel uniquement.

Les modèles ont déjà été entraînés et les sorties scientifiques authentiques
sont enregistrées. Lire les notebooks sans exécuter de cellule ne nécessite
aucun GPU. Ne pas utiliser « Tout exécuter » pour consulter le rendu.

## Résultats et réserves

Sur les mêmes 872 exemples officiels : accuracy/F1 de 80,50/81,68 % pour TF-IDF,
92,55/92,74 % pour le full historique, 92,32/92,53 % pour le full reproduit,
80,39/81,51 % pour frozen. Le frozen exécuté avait son encodeur gelé mais son
dropout actif au train. Les learning rates diffèrent ; aucune causalité exclusive
du gel n'est démontrée. Les cinq annotations personnelles sont illustratives.

Le principal et la réplication sont distincts ; les nouvelles prédictions
personnelles ne proviennent pas du checkpoint historique absent. La validation
croisée n'est pas un test indépendant directement comparable au tableau officiel.

## Contenu du paquet

Les trois notebooks et le PDF sont des copies identiques aux fichiers définitifs
du dépôt, vérifiées par SHA-256. Ce dossier contient exactement ces quatre
livrables et la présente notice. Les sorties se lisent sans les exports sources.
Les liens relatifs et recalculs supposent l'arborescence complète du dépôt.

Aucun poids, checkpoint, cache ou notebook préparatoire n'est joint.
Les modèles volumineux restent sur Drive ; les CSV/JSON ne les remplacent pas.
Aucun e-mail n'est envoyé automatiquement par le projet.
'''


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true',help='Recopier les sources canoniques autorisées')
    args=parser.parse_args()
    expected=set(SOURCES)|{'README_SOUMISSION.md'}
    assert {p.name for p in (ROOT/'notebooks').glob('*.ipynb')}==set(SOURCES)-{'rapport_final_BERT_vs_TFIDF_SST2.pdf'}
    for source in SOURCES.values():assert source.is_file() and source.stat().st_size>0,source
    DEST.mkdir(parents=True,exist_ok=True)
    extra={p.name for p in DEST.iterdir()}-expected
    if extra:raise FileExistsError('Éléments supplémentaires à archiver avant assemblage : '+str(sorted(extra)))
    if args.refresh:
        for name,source in SOURCES.items():copyfile(source,DEST/name)
        (DEST/'README_SOUMISSION.md').write_text(NOTICE,encoding='utf-8',newline='\n')
        with ZipFile(ZIP,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name in sorted(expected):z.write(DEST/name,arcname='submission/'+name)
    assert {p.name for p in DEST.iterdir()}==expected
    for name,source in SOURCES.items():assert sha(source)==sha(DEST/name),name
    assert (DEST/'README_SOUMISSION.md').read_text(encoding='utf-8')==NOTICE
    with ZipFile(ZIP) as z:
        assert z.testzip() is None and set(z.namelist())=={'submission/'+name for name in expected}
        for name in expected:assert z.read('submission/'+name)==(DEST/name).read_bytes()
    print(json.dumps({'status':'passed','files':{name:{'bytes':(DEST/name).stat().st_size,'sha256':sha(DEST/name)} for name in sorted(expected)},
                      'zip':ZIP.name,'zip_bytes':ZIP.stat().st_size,'zip_sha256':sha(ZIP),'entries':len(expected),'email_sent':False},ensure_ascii=True))


if __name__=='__main__':main()
