"""Assembler et vérifier les quatre livrables finaux, sans publication ni e-mail."""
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



def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true',help='Recopier les sources canoniques autorisées')
    args=parser.parse_args()
    expected=set(SOURCES)
    assert {p.name for p in (ROOT/'notebooks').glob('*.ipynb')}==set(SOURCES)-{'rapport_final_BERT_vs_TFIDF_SST2.pdf'}
    for source in SOURCES.values():assert source.is_file() and source.stat().st_size>0,source
    DEST.mkdir(parents=True,exist_ok=True)
    extra={p.name for p in DEST.iterdir()}-expected
    if extra:raise FileExistsError('Éléments supplémentaires à archiver avant assemblage : '+str(sorted(extra)))
    if args.refresh:
        for name,source in SOURCES.items():copyfile(source,DEST/name)
        with ZipFile(ZIP,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name in sorted(expected):z.write(DEST/name,arcname='submission/'+name)
    assert {p.name for p in DEST.iterdir()}==expected
    for name,source in SOURCES.items():assert sha(source)==sha(DEST/name),name
    with ZipFile(ZIP) as z:
        assert z.testzip() is None and set(z.namelist())=={'submission/'+name for name in expected}
        for name in expected:assert z.read('submission/'+name)==(DEST/name).read_bytes()
    print(json.dumps({'status':'passed','files':{name:{'bytes':(DEST/name).stat().st_size,'sha256':sha(DEST/name)} for name in sorted(expected)},
                      'zip':ZIP.name,'zip_bytes':ZIP.stat().st_size,'zip_sha256':sha(ZIP),'entries':len(expected),'email_sent':False},ensure_ascii=True))


if __name__=='__main__':main()
