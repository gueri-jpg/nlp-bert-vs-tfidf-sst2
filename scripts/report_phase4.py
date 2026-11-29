"""Audit et reporting CPU des exports authentiques de phase 4. Aucun modèle chargé."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,log_loss

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/phase4'
FULL='sst2-bert-full-replication-seed42-v2'
FROZEN='sst2-bert-frozen-headlr1e-3-seed42-v1'
FIGURES=ROOT/'report/figures/phase4'


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def close(a,b,tol=1e-12):assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol),(a,b)


def metrics(frame):
    y=frame.true_label.to_numpy();p=frame.predicted_label.to_numpy()
    assert len(y)==872 and set(y)=={0,1} and set(p)<={0,1}
    result={k:float(fn(y,p)) for k,fn in [('accuracy',accuracy_score),('precision',precision_score),('recall',recall_score),('f1',f1_score)]}
    result.update(n_errors=int((y!=p).sum()),confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist())
    if 'probability_negative' in frame:
        probs=frame[['probability_negative','probability_positive']].to_numpy()
        assert np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all()
        assert np.allclose(probs.sum(axis=1),1,atol=1e-12)
        assert np.array_equal(p,probs.argmax(axis=1))
        assert np.allclose(frame.confidence,probs.max(axis=1),atol=1e-12)
        logits=frame[['logit_negative','logit_positive']].to_numpy();e=np.exp(logits-logits.max(axis=1,keepdims=True))
        assert np.allclose(probs,e/e.sum(axis=1,keepdims=True),atol=1e-12)
        result['log_loss']=float(log_loss(y,probs,labels=[0,1]))
    return result


def audit():
    access=read(BASE/'drive_access_manifest.json')
    for entry in access['files']:
        p=BASE/entry['path'];assert digest(p)==entry['sha256'] and p.stat().st_size==entry['bytes'],str(p)
    historical=pd.read_csv(ROOT/'results/phase3/bert_predictions.csv').sort_values('idx').reset_index(drop=True)
    tf=pd.read_csv(ROOT/'results/tfidf_predictions.csv').sort_values('idx').reset_index(drop=True)
    rows=[];frames={'TF-IDF historique':tf,'BERT full historique':historical};details={}
    for label,frame,path in [('TF-IDF historique',tf,ROOT/'results/tfidf_metrics.json'),('BERT full historique',historical,ROOT/'results/phase3/bert_metrics.json')]:
        calculated=metrics(frame);exported=read(path)
        for key in ['accuracy','precision','recall','f1','n_errors']:close(calculated[key],exported[key])
        rows.append({'configuration':label,'run_id':exported.get('run_id','tfidf_reference_ecb4c82'),
                     'trainable_parameters':109483778 if label.startswith('BERT') else None,
                     'epochs':2 if label.startswith('BERT') else None,**calculated})
    provenances={}
    for mode,run,label,count,lr in [('full',FULL,'BERT full reproduit',109483778,2e-5),('frozen',FROZEN,'Frozen BERT',1538,1e-3)]:
        root=BASE/run;p=read(root/'final_model/provenance.json');rm=read(root/'run_manifest.json')
        m=read(root/'results/metrics.json');state=read(root/'final_model/trainer_state.json');args=read(root/'final_model/training_arguments.json')
        assert p['run_id']==rm['run_id']==m['run_id']==run and p['mode']==m['mode']==mode
        assert p['protocol']==rm['protocol']
        assert p['initial_hashes']==rm['initial_hashes']
        assert p['epoch']==state['epoch']==2. and p['global_step']==state['global_step']==state['max_steps']==8420
        assert state['best_model_checkpoint'] is None and args['load_best_model_at_end'] is False
        plan=p['protocol']['plan']
        for key,expected in {'model_name':'bert-base-uncased','revision':'86b5e0934494bd15c9632b12f734a8a67f723594',
            'num_train_epochs':2,'seed':42,'data_seed':42,'max_length':64,'per_device_train_batch_size':16,
            'per_device_eval_batch_size':32,'gradient_accumulation_steps':1,'learning_rate':lr,'weight_decay':0.,
            'warmup_ratio':0.,'warmup_steps':0,'optim':'adamw_torch','lr_scheduler_type':'linear'}.items():assert plan[key]==expected,(mode,key)
        assert plan['frozen_encoder_dropout']=='train_mode_active_as_in_full'
        assert p['protocol']['n_train']==67349 and p['protocol']['n_validation']==872
        assert p['parameter_counts']['trainable']==m['parameter_counts']['trainable']==count
        if mode=='frozen':assert p['parameter_counts']['trainable_names']==['classifier.weight','classifier.bias']
        assert (p['initial_hashes']['bert.']==p['final_hashes']['bert.'])==(mode=='frozen')
        assert p['initial_hashes']['classifier.']!=p['final_hashes']['classifier.']
        for name in ['config.json','trainer_state.json','training_arguments.json']:
            assert digest(root/'final_model'/name)==p['files_sha256'][name],(run,name)
        frame=pd.read_csv(root/'results/validation_predictions.csv').sort_values('idx').reset_index(drop=True)
        assert frame.idx.is_unique and set(frame.run_id)=={run}
        for col in ['idx','sentence','true_label']:pd.testing.assert_series_equal(frame[col],historical[col])
        calculated=metrics(frame)
        for key in ['accuracy','precision','recall','f1','n_errors','log_loss']:close(calculated[key],m['metrics'][key])
        assert calculated['confusion_matrix']==m['metrics']['confusion_matrix']
        check=read(root/'results/validation_export_check.json');assert check['predictions_sha256']==digest(root/'results/validation_predictions.csv')
        history=pd.read_csv(root/'results/training_history.csv')
        epoch_details=[]
        for epoch in [1,2]:
            e=read(root/f'results/epoch_{epoch}_metrics.json')
            assert e['run_id']==run and e['epoch']==epoch and e['global_step']==4210*epoch
            evaluated=history.loc[history.eval_accuracy.notna() & history.epoch.eq(epoch)].iloc[-1]
            for key,value in e['metrics'].items():
                if key in evaluated and isinstance(value,(int,float)) and pd.notna(evaluated[key]):close(evaluated[key],value)
            if epoch==2:
                for key in ['accuracy','precision','recall','f1']:close(e['metrics']['eval_'+key],calculated[key])
            epoch_details.append(e)
        details[mode]={'run_id':run,'epochs':epoch_details,'final_metrics':calculated,'protocol':p['protocol'],
             'reload_logits_max_abs_error':p['reload_logits_max_abs_error'],'model_weights_sha256_declared':p['files_sha256']['model.safetensors'],
             'weights_downloaded_or_loaded_locally':False,'encoder_hash_unchanged':p['initial_hashes']['bert.']==p['final_hashes']['bert.'],
             'training_seconds_including_export':rm['attempts'][-1]['wall_seconds_including_export'],
             'epoch2_eval_vs_final_csv_logloss_gap':epoch_details[-1]['metrics']['eval_log_loss']-calculated['log_loss']}
        rows.append({'configuration':label,'run_id':run,'trainable_parameters':count,'epochs':2,**calculated})
        provenances[mode]=p;frames[label]=frame
    assert provenances['full']['initial_hashes']==provenances['frozen']['initial_hashes']
    assert provenances['full']['protocol']['versions']==provenances['frozen']['protocol']['versions']
    personal=pd.read_csv(BASE/FULL/'results/personal_predictions.csv')
    assert len(personal)==5 and set(personal.run_id)=={FULL} and set(personal.weights_sha256)=={provenances['full']['files_sha256']['model.safetensors']}
    assert list(personal.category)==['positive','negative','mixed','negation','irony']
    expected=["This film won me over with its warm characters and beautifully paced ending.",
        "I found the story tedious, the acting wooden, and the ending deeply unsatisfying.",
        "The performances are excellent, although the uneven story left me frustrated.",
        "I would not say this film is a waste of time.",
        "Wonderful, another predictable twist that I could see coming from the opening scene."]
    assert personal.sentence.tolist()==expected
    probs=personal[['probability_negative','probability_positive']].to_numpy()
    assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1,atol=1e-12)
    assert np.array_equal(personal.predicted_label,probs.argmax(axis=1))
    pairs=[]
    for a,b in itertools.combinations(frames,2):
        ca=frames[a].true_label.eq(frames[a].predicted_label);cb=frames[b].true_label.eq(frames[b].predicted_label)
        ab=int((ca&~cb).sum());ba=int((~ca&cb).sum());n=ab+ba
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(ab,ba)+1))/2**n) if n else 1.
        pairs.append({'model_a':a,'model_b':b,'both_correct':int((ca&cb).sum()),'both_wrong':int((~ca&~cb).sum()),
                      'only_a_correct':ab,'only_b_correct':ba,'accuracy_gap_b_minus_a_pp':float((cb.mean()-ca.mean())*100),
                      'mcnemar_exact_p_exploratory':p,'bonferroni_6_pairs_p':min(1.,6*p)})
    gap=(rows[2]['accuracy']-rows[3]['accuracy'])*100
    close(gap,11.926605504587156)
    verification={'status':'passed','source':'28 lightweight authenticated Drive HTTP downloads',
                  'drive_access_verified':True,'files_verified':len(access['files']),'n_validation':872,
                  'new_runs_epochs':2,'new_runs_steps':8420,'full_minus_frozen_accuracy_pp':gap,
                  'frozen_encoder_dropout_during_training':'active; eval-only correction was not used',
                  'personal_predictions':5,'personal_model':FULL,'no_models_loaded':True,
                  'no_training_or_inference':True,'details':details}
    return pd.DataFrame(rows),frames,personal,pd.DataFrame(pairs),verification


def generate():
    table,frames,personal,pairs,verification=audit()
    folder=BASE/'analysis';folder.mkdir(parents=True,exist_ok=True)
    table.drop(columns='confusion_matrix').to_csv(folder/'four_configurations.csv',index=False)
    pairs.to_csv(folder/'paired_comparisons.csv',index=False)
    confidence=[]
    for mode in ['full','frozen']:
        f=frames['BERT full reproduit' if mode=='full' else 'Frozen BERT'];wrong=f.true_label.ne(f.predicted_label)
        confidence.append({'mode':mode,'errors':int(wrong.sum()),'mean_confidence':float(f.confidence.mean()),
                           'mean_error_confidence':float(f.loc[wrong,'confidence'].mean()),
                           'errors_confidence_ge90':int((wrong&f.confidence.ge(.9)).sum()),
                           'errors_confidence_ge99':int((wrong&f.confidence.ge(.99)).sum())})
    pd.DataFrame(confidence).to_csv(folder/'confidence_summary.csv',index=False)
    write(folder/'verification.json',verification)
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/final_delivery/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    FIGURES.mkdir(parents=True,exist_ok=True)
    labels=['TF-IDF\nhistorique','BERT full\nhistorique','BERT full\nreproduit','Frozen BERT']
    fig,ax=plt.subplots(figsize=(10,4.5));x=np.arange(4);width=.34
    a=ax.bar(x-width/2,table.accuracy*100,width,label='Accuracy',color='#235f8a')
    b=ax.bar(x+width/2,table.f1*100,width,label='F1 positif',color='#3a9382')
    for bars in [a,b]:ax.bar_label(bars,labels=[f'{v.get_height():.2f}' for v in bars],padding=3,fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylim(0,103);ax.set_ylabel('Score (%)');ax.legend(loc='lower right');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(FIGURES/'four_configurations.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,mode in zip(axes,['BERT full reproduit','Frozen BERT']):
        f=frames[mode];ConfusionMatrixDisplay(confusion_matrix(f.true_label,f.predicted_label,labels=[0,1]),display_labels=['Négatif','Positif']).plot(ax=ax,colorbar=False,cmap='Blues')
        ax.set_title(mode)
    fig.tight_layout();fig.savefig(FIGURES/'new_runs_confusion_matrices.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for mode,run in [('full',FULL),('frozen',FROZEN)]:
        h=pd.read_csv(BASE/run/'results/training_history.csv')
        for key in ['loss','eval_loss']:
            z=h.dropna(subset=[key]);axes[0].plot(z.epoch,z[key],label=mode+' '+('train (fenêtres)' if key=='loss' else 'validation'),marker='o' if key=='eval_loss' else None)
        for key in ['eval_accuracy','eval_f1']:
            z=h.dropna(subset=[key]);axes[1].plot(z.epoch,z[key]*100,label=mode+' '+key.removeprefix('eval_'),marker='o')
    for ax in axes:ax.set_xlabel('Époque');ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[0].set_ylabel('Loss');axes[1].set_ylabel('Score (%)')
    fig.tight_layout();fig.savefig(FIGURES/'new_runs_training.png',dpi=180);plt.close(fig)
    print(json.dumps({'status':'passed','table':table.drop(columns='confusion_matrix').to_dict('records'),
                      'accuracy_gap_pp':verification['full_minus_frozen_accuracy_pp'],'confidence':confidence},ensure_ascii=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if args.check:
        table,_,personal,_,v=audit();print(json.dumps({'status':v['status'],'files_verified':v['files_verified'],'personal_predictions':len(personal),'models_loaded':False}))
    else:generate()
