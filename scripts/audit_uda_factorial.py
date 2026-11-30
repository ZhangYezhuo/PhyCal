"""Audit immutable inputs, independent model seeds and hidden-label invariance."""
from pathlib import Path
import hashlib
import tempfile
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from cpamc.utils import read_json,atomic_json,file_hash
from cpamc.unlabeled_cdf import mix_pairs,fit_pseudocal_temperature
from cpamc.uda_factorial import source_labels,predict_batch
from cpamc.array_utils import array_hash
from scripts.evaluate_uda_factorial import verify_predictions,contexts


def run():
    root=Path('artifacts/uda_calibration_v2');cfg=read_json(root/'protocol.json')['config']
    verify_predictions(root,cfg)
    for name,sha in read_json(root/'protocol.json')['implementation'].items():assert file_hash(Path(name))==sha
    waveforms={};A={};roles={};initial_hashes={};counter=0
    for dataset in cfg['datasets']:
        for source in ('low','high'):
            with np.load(root/dataset/'roles'/f'{source}.npz') as f:r={k:f[k] for k in f.files}
            roles[dataset,source]=r
            joined=np.concatenate(list(r.values()));assert len(joined)==len(np.unique(joined))
            with np.load(root/dataset/'adaptation'/f'{source}.npz') as f:aid=f['ids']
            A[dataset,source]=aid
            assert np.isin(aid,r['test']).all()
            iq=np.load(Path(cfg['prepared_root'])/dataset/'iq.npy',mmap_mode='r')
            for batch_seed in cfg['seeds']:
                with np.load(root/dataset/'batches'/source/f'{batch_seed}.npz') as f:ids,u,t=f['ids'],f['u'],f['t']
                assert not np.intersect1d(aid,ids).size and np.isin(ids,r['test']).all()
                assert len(u)==1024 and len(t)==3072 and not np.intersect1d(u,t).size
                waveforms[dataset,source,batch_seed]=hashlib.sha256(np.asarray(iq[ids]).tobytes()).hexdigest()
        for seed in (43,44):
            for source in ('low','high'):
                p=root/f'seed_{seed}'/dataset/'models'/source/'training.json'
                record=read_json(p)
                assert record['initialization']=='random_from_scratch' and record['target_inputs_or_labels_used'] is False
                assert record['train_ids_sha256']==array_hash(roles[dataset,source]['train'])
                assert record['validation_ids_sha256']==array_hash(roles[dataset,source]['validation'])
                initial_hashes[dataset,source,seed]=record['initial_state_sha256']
                assert file_hash(p.with_name('best.pt'))==record['best_sha256']
        for source in ('low','high'):assert initial_hashes[dataset,source,43]!=initial_hashes[dataset,source,44]
    for seed,dataset,source,target,variant,directory in contexts(root,cfg):
        meta=read_json(directory/'nuisance.json');seal=read_json(directory/'sealed.json')
        assert meta['target_labels_used'] is False and meta['model_state_unchanged']
        assert meta['domain_converged'] and meta['pseudocal']['converged']
        with np.load(directory/'nuisance.npz') as f:
            assert np.isin(f['mix_left_ids'],A[dataset,target]).all() and np.isin(f['mix_right_ids'],A[dataset,target]).all()
            np.testing.assert_array_equal(f['source_ids'],roles[dataset,source]['cp'])
        for batch_seed in cfg['seeds']:
            assert seal['input_waveform_hashes'][str(batch_seed)]==waveforms[dataset,target,batch_seed]
            with np.load(directory/'predictions'/f'{batch_seed}.npz') as f:
                with np.load(root/dataset/'batches'/target/f'{batch_seed}.npz') as old:
                    for key in ('ids','u','t'):np.testing.assert_array_equal(f[key],old[key])
            counter+=1
    # Refit temperature and replay the full calibrator after corrupting hidden metadata.
    replays=0
    with tempfile.TemporaryDirectory(prefix='uda_v2_hidden_') as temporary:
        for seed in cfg['training_seeds']:
            for dataset in cfg['datasets']:
                prepared=Path(cfg['prepared_root'])/dataset
                with np.load(prepared/'metadata.npz') as f:y=f['labels'];snr=f['snrs'].astype(np.int16)
                for source,target in [('low','high'),('high','low')]:
                    role=roles[dataset,source]
                    corrupted=y.copy();shifted=snr.copy();test=roles[dataset,target]['test']
                    corrupted[test]=(corrupted[test]+1)%11;shifted[test]=-999
                    source_ids=np.r_[role['train'],role['validation'],role['cp']]
                    np.testing.assert_array_equal(corrupted[source_ids],y[source_ids]);np.testing.assert_array_equal(shifted[source_ids],snr[source_ids])
                    directory=root/f'seed_{seed}'/dataset/source/'coral'/target
                    with np.load(read_json(directory/'evidence.json')['path']) as f:e={k:f[k] for k in ('ids','logits','embedding')}
                    od=root/f'seed_{seed}'/dataset/source/'original'/target
                    with np.load(read_json(od/'evidence.json')['path']) as f:original={k:f[k] for k in ('ids','logits','embedding')}
                    with np.load(directory/'nuisance.npz') as f:data={k:f[k] for k in f.files}
                    data['source_labels']=corrupted[data['source_ids']]
                    nuisance=read_json(directory/'nuisance.json')
                    fitted=fit_pseudocal_temperature(data['mixed_logits'],data['mixed_pseudo_labels'],cfg)
                    assert fitted==nuisance['pseudocal']
                    ai=np.searchsorted(e['ids'],A[dataset,target])
                    l,r,pl=mix_pairs(A[dataset,target],e['logits'][ai],nuisance['mix_seed'])
                    np.testing.assert_array_equal(data['mix_left_ids'],A[dataset,target][l]);np.testing.assert_array_equal(data['mixed_pseudo_labels'],pl)
                    with np.load(root/dataset/'batches'/target/'100.npz') as f:batch={k:f[k] for k in ('ids','u','t')}
                    batch.update(dataset=dataset,target=target)
                    vz=e['logits'][np.searchsorted(e['ids'],role['validation'])];vy=corrupted[role['validation']]
                    losses=[float((logsumexp(vz.astype(float)/t,axis=1)-vz[np.arange(len(vy)),vy]/t).mean()) for t in cfg['temperatures']]
                    st=cfg['temperatures'][int(np.argmin(losses))]
                    destination=Path(temporary)/f'{seed}_{dataset}_{source}/predictions/100.npz'
                    predict_batch(e,original,data,nuisance,batch,cfg,st,destination)
                    with np.load(directory/'predictions/100.npz') as a,np.load(destination) as b:
                        for key in a.files:np.testing.assert_array_equal(a[key],b[key])
                    ar=read_json(directory/'predictions/100.json');br=read_json(destination.with_suffix('.json'))
                    assert ar==br
                    replays+=1
    atomic_json(root/'validation.json',dict(prediction_batches_checked=counter,training_seeds=cfg['training_seeds'],
        independent_initializations_verified=True,source_labels_and_reference_roles_unchanged=True,
        A_U_T_disjoint=True,original_test_waveforms_unchanged=True,all_model_and_cache_hashes_verified=True,
        hidden_metadata_cross_domain_replays=replays,temperature_parameters_and_thresholds_identical=True,
        posterior_and_sets_bitwise_identical=True,original_files_mutated=False,
        replay_scope='CORAL, target batch100, all three training seeds, both datasets and both cross-domain directions; no network retraining in replay',
        audit_script_sha256=file_hash(Path(__file__))))
    print(f'PASS: {counter} immutable prediction batches; {replays} hidden-label/SNR temperature and calibration replays')


if __name__=='__main__':
    root=Path('artifacts/uda_calibration_v2');cfg=read_json(root/'protocol.json')['config']
    with threadpool_limits(limits=cfg['threads']):run()
