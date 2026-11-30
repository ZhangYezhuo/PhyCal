"""Numerical refinement of the fixed IW baseline; no target evaluation labels."""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from cpamc.uda_initial import weighted_source_thresholds
from cpamc.utils import read_json,atomic_json,atomic_npz,file_hash


def run():
    root=Path('artifacts/uda_calibration_v1');cfg=read_json(root/'protocol.json')['config']
    assert read_json(root/'state.json')['status']=='predictions_and_references_complete'
    out=root/'iw_numerical_refined';out.mkdir(exist_ok=True);seal={};diagnostics=[]
    for dataset in cfg['datasets']:
        for source in ('low','high'):
            with np.load(root/dataset/'roles'/f'{source}.npz') as f:cp=f['cp']
            # Only source-reference labels are passed to the baseline.
            with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:source_y=f['labels'][cp]
            for variant in ('original','continued','coral'):
                for target in ('low','high'):
                    directory=root/dataset/source/variant/target
                    with np.load(directory/'evidence.npz') as f:ids,z,h=f['ids'],f['logits'],f['embedding']
                    with np.load(root/dataset/'adaptation'/f'{target}.npz') as f:aid=f['ids']
                    fitids=np.array(read_json(directory/'inference.json')['iw_fit_ids'])
                    ix=lambda v:np.searchsorted(ids,v)
                    x=np.r_[h[ix(fitids)],h[ix(aid)]]
                    scaler=StandardScaler().fit(x)
                    classifier=LogisticRegression(C=cfg['iw_regularization'],solver='liblinear',max_iter=1000,
                        class_weight='balanced',random_state=cfg['seed'])
                    classifier.fit(scaler.transform(x),np.r_[np.zeros(len(fitids)),np.ones(len(aid))])
                    assert int(classifier.n_iter_.max())<1000,'IW numerical refinement did not converge'
                    def ratio(v):
                        p=classifier.predict_proba(scaler.transform(v))[:,1]
                        return np.clip(p/np.maximum(1-p,1e-12),1e-3,cfg['iw_max_weight'])
                    ws=ratio(h[ix(cp)])
                    scores=logsumexp(z.astype(float),axis=1,keepdims=True)-z
                    ss=scores[ix(cp),source_y]
                    diagnostics.append(dict(dataset=dataset,source=source,target=target,variant=variant,
                        solver='liblinear',iterations=int(classifier.n_iter_.max()),converged=True,
                        effective_source_size=float(ws.sum()**2/np.square(ws).sum()),
                        clipped_weight_fraction=float((ws>=cfg['iw_max_weight']).mean())))
                    for seed in cfg['seeds']:
                        with np.load(directory/'predictions'/f'{seed}.npz') as f:bid,t=f['ids'],f['t']
                        wt=ratio(h[ix(bid[t])]);masks=[];records=[]
                        for nominal in cfg['coverages']:
                            threshold=weighted_source_thresholds(ss,ws,wt,nominal)
                            masks.append(scores[ix(bid[t])]<=threshold[:,None])
                            records.append(dict(method='iw_source',nominal=nominal,budget=0))
                        path=out/dataset/source/variant/target/f'{seed}.npz'
                        atomic_npz(path,ids=bid[t],packed_sets=np.packbits(np.stack(masks),axis=2))
                        atomic_json(path.with_suffix('.json'),dict(records=records,T_labels_used=False))
                        for p in (path,path.with_suffix('.json')):seal[str(p.relative_to(out))]=file_hash(p)
    atomic_json(out/'seal.json',dict(hashes=seal,target_evaluation_labels_used=False,
        reason='Some lbfgs fits reached 300-iteration cap. Use a converged binary solver with the same fixed C, feature scaling, weight clipping, training IDs and test +infinity atom. No model/threshold choice based on T.',
        diagnostics=diagnostics,script_sha256=file_hash(Path(__file__))))
    print('IW refined: all 24 domain classifiers converged; all references sealed without T labels')


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
