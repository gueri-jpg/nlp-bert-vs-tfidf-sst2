"""Assemble trois livrables locaux et leur ZIP ; aucun envoi ni publication."""
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
DESTINATION=ROOT/"submission"
ZIP_PATH=ROOT/"submission_BERT_vs_TFIDF_SST2.zip"
SOURCES={
    "bert_vs_tfidf_sst2.ipynb":ROOT/"notebooks/bert_vs_tfidf_sst2.ipynb",
    "rapport_ECC_BERT_TFIDF_apercu.pdf":ROOT/"report/rapport_final_BERT_vs_TFIDF_SST2.pdf",
    "experiments_cross_validation.ipynb":ROOT/"notebooks/experiments_cross_validation.ipynb",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    for source in SOURCES.values():
        if not source.is_file() or source.stat().st_size==0:
            raise FileNotFoundError(f"Livrable manquant : {source}")
    expected=set(SOURCES)
    DESTINATION.mkdir(parents=True,exist_ok=True)
    extra={p.name for p in DESTINATION.iterdir()}-expected
    if extra:
        raise FileExistsError(f"Fichiers supplémentaires à conserver et examiner avant assemblage : {sorted(extra)}")
    # Ne pas écraser une version modifiée manuellement dans submission/.
    for filename,source in SOURCES.items():
        destination=DESTINATION/filename
        if destination.exists() and digest(destination)!=digest(source):
            raise FileExistsError(f"Copie locale différente, conservée : {destination}")
    for filename,source in SOURCES.items():
        copyfile(source,DESTINATION/filename)
        if digest(source)!=digest(DESTINATION/filename):
            raise ValueError(f"Copie différente : {filename}")
    with ZipFile(ZIP_PATH,"w",compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for filename in sorted(expected):
            archive.write(DESTINATION/filename,arcname="submission/"+filename)
    with ZipFile(ZIP_PATH) as archive:
        if archive.testzip() is not None or set(archive.namelist())!={"submission/"+name for name in expected}:
            raise ValueError("Intégrité ou chemins internes du ZIP invalides")
        for name in expected:
            if archive.read("submission/"+name)!=(DESTINATION/name).read_bytes():
                raise ValueError("Fichier ZIP différent : "+name)
    print(json.dumps({"files":{name:(DESTINATION/name).stat().st_size for name in sorted(expected)},
        "zip":ZIP_PATH.name,"zip_bytes":ZIP_PATH.stat().st_size,
        "primary_attachments_bytes":sum((DESTINATION/name).stat().st_size for name in
            ("bert_vs_tfidf_sst2.ipynb","rapport_ECC_BERT_TFIDF_apercu.pdf")),
        "copies_identical":True,"zip_integrity":"passed","email_sent":False},ensure_ascii=False))


if __name__=="__main__":
    main()
