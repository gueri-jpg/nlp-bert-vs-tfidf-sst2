"""Compiler uniquement les sources ECC, puis installer leur PDF comme rapport officiel."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'report/sources_ecc'
BUILD=ROOT/'.cache/ecc_build'
OFFICIAL=ROOT/'report/rapport_final_BERT_vs_TFIDF_SST2.pdf'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',type=Path,help='Chemin de tectonic ou latexmk')
    args=parser.parse_args()
    compiler=str(args.compiler.resolve()) if args.compiler else shutil.which('tectonic') or shutil.which('latexmk')
    portable=ROOT/'.cache/final_delivery/tectonic/tectonic.exe'
    if not compiler and portable.is_file():compiler=str(portable)
    if not compiler:raise FileNotFoundError('Installer Tectonic/latexmk ou fournir --compiler ; aucune autre mise en page ne remplace ECC.')
    BUILD.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    env.setdefault('TECTONIC_CACHE_DIR',str(ROOT/'.cache/final_delivery/tectonic-cache'))
    if 'tectonic' in Path(compiler).stem.lower():
        command=[compiler,'--keep-logs','--keep-intermediates','--outdir',str(BUILD),'main.tex']
    else:
        command=[compiler,'-pdf','-interaction=nonstopmode','-halt-on-error','-outdir='+str(BUILD),'main.tex']
    subprocess.run(command,cwd=SOURCE,env=env,check=True)
    produced=BUILD/'main.pdf'
    if not produced.is_file() or produced.stat().st_size==0:raise FileNotFoundError('Aucun PDF compilé')
    shutil.copyfile(produced,OFFICIAL)
    print('Rapport officiel ECC :',OFFICIAL)


if __name__=='__main__':main()
