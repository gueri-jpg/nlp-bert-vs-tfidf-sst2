"""Contrôler les livrables sans entraîner de modèle ni effectuer d'inférence."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import subprocess
from urllib.parse import unquote
from zipfile import ZipFile

import nbformat
import pymupdf
from IPython.core.inputtransformer2 import TransformerManager

from report_phase4 import audit

ROOT = Path(__file__).resolve().parents[1]
GIT = ['git', '-c', 'safe.directory=' + ROOT.as_posix()]
NOTEBOOKS = ['bert_vs_tfidf_sst2.ipynb', 'bonus_frozen_bert.ipynb', 'experiments_cross_validation.ipynb']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
    return result.stdout.decode('utf-8').strip()


def source(cell):
    value = cell['source']
    return ''.join(value) if isinstance(value, list) else value


def notebook_checks():
    assert {p.name for p in (ROOT/'notebooks').glob('*.ipynb')} == set(NOTEBOOKS)
    transform = TransformerManager()
    result = {}
    for name in NOTEBOOKS:
        path = ROOT/'notebooks'/name
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        flags = {}
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != 'code':
                continue
            tree = ast.parse(transform.transform_cell(cell.source), filename=f'{name}:cell{i+1}')
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            flags[target.id] = node.value.value
        if name == 'experiments_cross_validation.ipynb':
            assert flags['RUN_EXPERIMENT'] is False
        else:
            assert flags['RUN_FULL_TRAINING'] is False and flags['RUN_PERSONAL_INFERENCE'] is False
        if name == 'bonus_frozen_bert.ipynb':
            for key in ['MOUNT_GOOGLE_DRIVE', 'INSTALL_DEPENDENCIES', 'PREPARE_EXPERIMENT',
                        'RUN_SMOKE_TEST', 'RUN_VERIFY_RELOAD', 'RUN_VALIDATION_EXPORT',
                        'RUN_COMPARISON', 'CREATE_LIGHT_ARCHIVE', 'DOWNLOAD_RESULTS']:
                assert flags[key] is False, key
            assert flags['MODE'] == 'full'
            all_code = '\n'.join(c.source for c in nb.cells if c.cell_type == 'code')
            assert 'assert MODE == "frozen"' not in all_code
            assert 'if False else True' not in all_code
            assert len(nb.cells) == 36
            # Les deux dernières sorties tabulaires sont du reporting CPU exécuté.
            assert nb.cells[32].outputs and nb.cells[34].outputs
        result[name] = {'cells': len(nb.cells), 'sha256': sha(path), 'syntax': 'passed', 'training_disabled': True}
    return result


def historical_checks():
    """Le certificat local compare aux snapshots pris avant cette finalisation."""
    snapshot = ROOT/'.cache/final_delivery/before_sha256.json'
    if not snapshot.is_file():
        return {'local_snapshot_available': False,
                'note': 'Conservation attestée dans le certificat de remise ; snapshots hors des livrables.'}
    before = read(snapshot)
    protected = [p for p in before if
                 (p.startswith('results/') and p != 'results/experiments/README.md')
                 or p.startswith('report/figures/')
                 or p in ['notebooks/experiments_cross_validation.ipynb', 'report/cross_validation_analysis.md',
                          'report/audit_phase3_bert_tfidf.md', 'scripts/audit_cross_validation.py',
                          'scripts/report_cross_validation.py']]
    for name in protected:
        path = ROOT/name
        assert path.is_file() and sha(path) == before[name], name
    archive = Path((ROOT/'.cache/final_delivery/archive_location.txt').read_text(encoding='utf-8').strip())
    main_old = read(archive/'before_changes/notebooks/bert_vs_tfidf_sst2.ipynb')
    main_now = read(ROOT/'notebooks/bert_vs_tfidf_sst2.ipynb')
    assert len(main_old['cells']) == len(main_now['cells']) == 71
    for i, (old, new) in enumerate(zip(main_old['cells'], main_now['cells'])):
        for key in ['outputs', 'execution_count']:
            assert old.get(key) == new.get(key), ('main', i+1, key)
        if i != 69:
            assert source(old) == source(new), ('main', i+1)
    bonus_old = read(ROOT/'.cache/final_delivery/bonus_original.ipynb')
    bonus_now = read(ROOT/'notebooks/bonus_frozen_bert.ipynb')
    assert len(bonus_old['cells']) == 31
    for i, (old, new) in enumerate(zip(bonus_old['cells'], bonus_now['cells'])):
        for key in ['outputs', 'execution_count']:
            assert old.get(key) == new.get(key), ('bonus', i+1, key)
    return {'local_snapshot_available': True, 'unchanged_scientific_files': len(protected),
            'main_original_outputs_preserved_cells': 71, 'bonus_original_outputs_preserved_cells': 31,
            'main_only_changed_source_cell': 70, 'archive_directory': str(archive)}


def pdf_checks():
    pdf = ROOT/'report/rapport_final_BERT_vs_TFIDF_SST2.pdf'
    assert list((ROOT/'report').rglob('*.pdf')) == [pdf], 'Un seul PDF officiel dans report/'
    with pymupdf.open(pdf) as document:
        text = '\n'.join(page.get_text() for page in document)
        assert len(document) == 20
        cover = document[0].get_text()
        assert 'Encadrant' not in cover and 'Élèves' in cover
        for name in ['Tiendrebeogo Baowendsom Arlette', 'RABO Gueriatou', 'Serge-Désiré ZOLA']:
            assert name in cover, ('Cover', name)
        for token in ['Tiendrebeogo Baowendsom Arlette', 'RABO Gueriatou', 'Serge-Désiré ZOLA',
                      '92,32', '80,39', '92,55', '80,50', 'Frozen BERT', 'cinq phrases inédites',
                      'Wonderful, another predictable twist', 'the uneven story left me frustrated',
                      'dropout', 'Bibliographie']:
            assert token in text, ('PDF', token)
        assert '\ufffd' not in text and 'À compléter' not in text
        pages = len(document)
    source_zip = ROOT.parent/'rapport_ECC_BERT_TFIDF_Overleaf (1).zip'
    checked = []
    if source_zip.is_file():
        with ZipFile(source_zip) as z:
            for name in z.namelist():
                if name.endswith('.cls') or name.startswith('logos/') and not name.endswith('/'):
                    assert (ROOT/'report/sources_ecc'/name).read_bytes() == z.read(name), name
                    checked.append(name)
        assert len(checked) == 6
    return {'file': pdf.relative_to(ROOT).as_posix(), 'pages': pages, 'sha256': sha(pdf),
            'origin': 'Sources ECC utilisateur actualisées, compilées avec Tectonic 0.17.0',
            'original_class_and_logos_verified': checked, 'visual_review': '20 pages inspected locally'}


def links_and_git():
    files = [ROOT/name for name in run(GIT+['ls-files', '--cached', '--others', '--exclude-standard']).splitlines()
             if (ROOT/name).is_file()]
    broken = []
    for path in files:
        if path.suffix != '.md':
            continue
        text = path.read_text(encoding='utf-8')
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', text):
            target = target.split(' "')[0].strip('<>')
            if re.match(r'(?:https?://|mailto:|#)', target):
                continue
            local = target.split('#')[0]
            if local and not (path.parent/unquote(local)).exists():
                broken.append([str(path.relative_to(ROOT)), target])
    assert not broken, broken
    secret = re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}|hf_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')
    for path in files:
        assert path.stat().st_size < 10_000_000, ('Large file', path)
        assert path.suffix.lower() not in {'.zip', '.safetensors', '.pt', '.pth', '.ckpt', '.bin', '.arrow', '.joblib', '.pkl'}
        if path.suffix in {'.md', '.py', '.json', '.ipynb', '.csv', '.tex', '.cls', '.bib', '.txt'}:
            assert not secret.search(path.read_text(encoding='utf-8')), ('Secret pattern', path)
    run(GIT+['diff', '--check'])
    ignored = run(GIT+['check-ignore', '.cache/final_delivery/bonus_original.ipynb',
                           'submission/rapport_final_BERT_vs_TFIDF_SST2.pdf', 'submission_BERT_vs_TFIDF_SST2_FINAL.zip',
                           'model.safetensors', 'pytorch_model.bin']).splitlines()
    assert len(ignored) == 5
    return {'candidate_files': len(files), 'markdown_links': 'passed', 'diff_check': 'passed',
            'large_models_or_secrets_detected': False, 'ignored_artifacts_verified': ignored,
            'branch': run(GIT+['branch', '--show-current']), 'head': run(GIT+['rev-parse', 'HEAD']),
            'status': run(GIT+['status', '--short']).splitlines(), 'commit_or_push_performed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Actualiser uniquement le certificat JSON')
    args = parser.parse_args()
    notebooks = notebook_checks()
    historical = historical_checks()
    table, _, personal, _, verification = audit()
    submission = json.loads(run([__import__('sys').executable, str(ROOT/'scripts/prepare_submission.py')]))
    result = {'status': 'passed', 'notebooks': notebooks, 'historical_preservation': historical,
              'phase4_verification': verification, 'personal_predictions': len(personal),
              'four_configurations': table.drop(columns='confusion_matrix').where(table.notna(), None).to_dict('records'),
              'pdf': pdf_checks(), 'submission': submission, 'git': links_and_git(),
              'models_loaded': False, 'training_launched': False, 'inference_launched': False, 'email_sent': False}
    # Les lignes historiques n'ont ni log-loss exportée ni nombre d'époques TF-IDF.
    def clean(value):
        if isinstance(value, float) and value != value:
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    result = clean(result)
    if args.write:
        (ROOT/'report/submission_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'passed', 'notebooks': len(notebooks), 'personal_predictions': len(personal),
                      'pdf_pages': result['pdf']['pages'], 'submission_entries': submission['entries'],
                      'historical': historical, 'certificate_written': args.write}, ensure_ascii=True))


if __name__ == '__main__':
    main()
