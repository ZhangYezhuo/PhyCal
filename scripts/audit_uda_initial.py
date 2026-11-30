"""Verify frozen cohorts, source-only fitting and independently read raw MIGOU frames."""
from pathlib import Path
import hashlib
import pickle
import struct
import tempfile
import numpy as np
from scipy.special import logsumexp,softmax

from cpamc.utils import read_json,atomic_json,file_hash,fingerprint
from cpamc.uda_initial import calibrate


class Payload:
    def __init__(self,offset,size):self.offset,self.size=offset,size


class ArrayMetadata:
    def __setstate__(self,state):
        self.version,self.shape,self.dtype,self.fortran,self.payload=state


class MetadataUnpickler(pickle._Unpickler):
    """Protocol-3 NumPy metadata; seek over the large byte buffers, do not allocate them."""
    dispatch=pickle._Unpickler.dispatch.copy()
    def __init__(self,handle):
        self.handle=handle
        super().__init__(handle,encoding='latin1')
    def find_class(self,module,name):
        if name=='_reconstruct' and module in ('numpy.core.multiarray','numpy._core.multiarray'):
            return lambda *args:ArrayMetadata()
        return super().find_class(module,name)
    def load_binbytes(self):
        size=struct.unpack('<I',self.read(4))[0]
        if size==400000*2*128*4:
            value=Payload(self.handle.tell(),size);self.handle.seek(size,1)
        else:value=self.read(size)
        self.append(value)
    dispatch[pickle.BINBYTES[0]]=load_binbytes


def raw_migou_audit(root,cfg):
    prepared=Path(cfg['prepared_root'])/'migou_mod'
    manifest=read_json(prepared/'manifest.json')
    assert fingerprint(Path(cfg['migou_input']))==manifest['input_fingerprint']
    with np.load(prepared/'cached_ids.npz') as f:cached=f['ids']
    iq=np.load(prepared/'iq.npy',mmap_mode='r')
    h=hashlib.sha256()
    for block in manifest['blocks']:
        ids=cached[(cached>=block['offset'])&(cached<block['offset']+block['count'])]
        h.update(ids.tobytes());h.update(np.asarray(iq[ids]).tobytes())
    assert h.hexdigest()==manifest['cached_selected_payload_sha256']
    with open(cfg['migou_input'],'rb') as f:arrays=MetadataUnpickler(f).load()
    assert len(arrays)==22
    checked=0;buffers={}
    with open(cfg['migou_input'],'rb') as f:
        for block in manifest['blocks']:
            key=(block['modulation'],block['condition']);a=arrays[key]
            assert a.shape==(400000,2,128) and a.dtype==np.dtype('float32') and not a.fortran
            ids=cached[(cached>=block['offset'])&(cached<block['offset']+block['count'])]
            chosen=ids[np.linspace(0,len(ids)-1,min(32,len(ids)),dtype=int)]
            for identifier in chosen:
                row=int(identifier)-block['offset']
                f.seek(a.payload.offset+row*1024)
                raw=np.frombuffer(f.read(1024),dtype=np.float32).reshape(2,128)
                rms=np.sqrt(np.mean(np.sum(np.square(raw,dtype=np.float64),axis=0)))
                expected=np.asarray(raw/max(rms,1e-8),np.float32)
                np.testing.assert_array_equal(expected,iq[identifier]);checked+=1
            buffers[str(key)]=dict(offset=a.payload.offset,size=a.payload.size)
    atomic_json(root/'raw_migou_audit.json',dict(source_fingerprint=manifest['input_fingerprint'],
        intake_source_sha256=manifest['input_sha256'],all_cached_frames_hash_verified=len(cached),
        independently_read_original_frames=checked,original_pickle_payload_buffers=buffers,
        no_waveform_augmentation=True,global_ids_preserved=True,
        note='Cached payload hash covers all used frames; independent raw byte replay samples 32 per original block, not all original frames'))


def audit(root,cfg):
    for name,sha in read_json(root/'protocol.json')['implementation'].items():assert file_hash(Path(name))==sha
    for name,sha in read_json(root/'assignments_sealed.json')['hashes'].items():assert file_hash(root/name)==sha
    batches=0;models=0
    for dataset in cfg['datasets']:
        base=root/dataset
        prepared=Path(cfg['prepared_root'])/dataset
        manifest=read_json(prepared/'manifest.json')
        for name,expected in manifest['files'].items():assert fingerprint(prepared/name)==expected
        iq=np.load(prepared/'iq.npy',mmap_mode='r')
        for sealname in ('predictions_sealed.json','references_sealed.json'):
            for name,sha in read_json(base/sealname)['hashes'].items():assert file_hash(root/name)==sha
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:snrs=f['snrs']
        allroles={}
        for domain,bounds in cfg['dataset_domains'][dataset].items():
            with np.load(base/'roles'/f'{domain}.npz') as f:roles={k:f[k] for k in f.files}
            allroles[domain]=roles
            joined=np.concatenate(list(roles.values()));assert len(np.unique(joined))==len(joined)
            for role,ids in roles.items():assert ((snrs[ids]>=bounds[0])&(snrs[ids]<=bounds[1])).all()
            with np.load(base/'adaptation'/f'{domain}.npz') as f:adapt=f['ids']
            assert np.isin(adapt,roles['test']).all()
            for seed in cfg['seeds']:
                with np.load(base/'batches'/domain/f'{seed}.npz') as f:
                    ids,u,t=f['ids'],f['u'],f['t']
                    assert np.isin(ids,roles['test']).all() and not np.intersect1d(ids,adapt).size
                    assert not np.intersect1d(u,t).size and len(u)==1024 and len(t)==3072
                    assert len(np.unique(np.r_[u,t]))==len(ids)
                if dataset=='rml22':
                    with np.load(Path('artifacts/native_transfer_v1/rml22/batches')/domain/f'{seed}.npz') as old:
                        for k,a in [('ids',ids),('u',u),('t',t)]:np.testing.assert_array_equal(old[k],a)
                batches+=1
        for source in ('low','high'):
            initial=read_json(base/source/'initial.json')
            assert file_hash(Path(initial['path']))==initial['sha256']
            for variant in ('continued','coral'):
                targets=('low','high') if variant=='coral' else (None,)
                for target in targets:
                    p=base/source/variant
                    if target:p=p/target
                    record=read_json(p/'training.json')
                    assert record['target_labels_used'] is False and record['target_evaluation_inputs_used'] is False
                    assert record['initial_sha256']==initial['sha256']
                    assert file_hash(p/'best.pt')==record['best_sha256'];models+=1
            for target in ('low','high'):
                assigned=np.unique(np.concatenate([np.load(base/'batches'/target/f'{seed}.npz')['ids'] for seed in cfg['seeds']]))
                payload_hash=hashlib.sha256(np.asarray(iq[assigned]).tobytes()).hexdigest()
                for variant in ('original','continued','coral'):
                    directory=base/source/variant/target
                    p=Path(initial['path']) if variant=='original' else base/source/variant/'best.pt' if variant=='continued' else directory/'best.pt'
                    assert file_hash(p)==read_json(directory/'inference.json')['checkpoint_sha256']
                    assert payload_hash==read_json(directory/'inference.json')['original_input_payload_sha256']
                    with np.load(directory/'references/100.npz') as f:
                        refids=f['ids']
                    with np.load(base/'batches'/target/'100.npz') as f:np.testing.assert_array_equal(refids,f['ids'][f['t']])
    raw_migou_audit(root,cfg)
    atomic_json(root/'validation.json',dict(native_target_batches=batches,adaptation_and_continuation_models=models,
        original_target_only=True,A_U_T_disjoint=True,RML22_old_ids_unchanged=True,
        source_reference_disjoint_from_training=True,target_labels_not_used_for_model_selection=True,
        all_prediction_and_reference_seals_verified=True))
    print('PASS: original cohorts, disjoint A/U/T, source-only model selection, source references and original raw MIGOU replay')


def hidden_metadata_replay(root,cfg):
    """Perturb hidden target metadata; repeat 8 cross-domain calibration calls."""
    cases=0
    with tempfile.TemporaryDirectory(prefix='uda_hidden_metadata_') as temporary:
        for dataset in cfg['datasets']:
            prepared=Path(cfg['prepared_root'])/dataset;base=root/dataset
            c=len(read_json(base/'roles.json')['classes'])
            with np.load(prepared/'metadata.npz') as f:y=f['labels'];snr=f['snrs'].astype(np.int16)
            for source,target in [('low','high'),('high','low')]:
                with np.load(base/'roles'/f'{source}.npz') as f:cp=f['cp'];train=f['train'];val=f['validation']
                with np.load(base/'roles'/f'{target}.npz') as f:target_ids=f['test']
                changed_y=y.copy();changed_s=snr.copy()
                changed_y[target_ids]=(changed_y[target_ids]+1)%c;changed_s[target_ids]=-999
                source_ids=np.r_[cp,train,val]
                np.testing.assert_array_equal(changed_y[source_ids],y[source_ids])
                np.testing.assert_array_equal(changed_s[source_ids],snr[source_ids])
                with np.load(base/'batches'/target/'100.npz') as f:batch={k:f[k] for k in f.files}
                with np.load(base/'adaptation'/f'{target}.npz') as f:aid=f['ids']
                od=base/source/'original'/target
                with np.load(od/'evidence.npz') as f:oids,oz,oh=f['ids'],f['logits'],f['embedding']
                oi=lambda v:np.searchsorted(oids,v)
                for variant in ('original','coral'):
                    directory=base/source/variant/target
                    with np.load(directory/'evidence.npz') as f:ids,z,h=f['ids'],f['logits'],f['embedding']
                    info=read_json(directory/'inference.json');fitids=np.array(info['iw_fit_ids'])
                    ix=lambda v:np.searchsorted(ids,v)
                    destination=Path(temporary)/f'{dataset}_{source}_{variant}.npz'
                    calibrate(z[ix(batch['ids'])],h[ix(batch['ids'])],z[ix(cp)],h[ix(cp)],changed_y[cp],
                        z[ix(fitids)],h[ix(fitids)],z[ix(aid)],h[ix(aid)],oz[oi(aid)],oh[oi(aid)],oh[oi(batch['ids'])],
                        info['source_temperature'],batch,cfg,destination)
                    with np.load(directory/'predictions/100.npz') as a,np.load(destination) as b:
                        for name in a.files:np.testing.assert_array_equal(a[name],b[name])
                    cases+=1
    atomic_json(root/'hidden_metadata_replay.json',dict(cross_domain_cases=cases,
        changed_hidden_target_labels=True,changed_hidden_target_snrs=True,source_labels_and_conditions_unchanged=True,
        posterior_pseudolabels_and_prediction_sets_bitwise_identical=True,original_files_modified=False,
        scope='8 complete calls of the original calibration predictor from validated frozen evidence. Refined IW separately uses only source-reference modulation labels and observable domain membership. No network retraining in this replay.'))
    print('PASS: 8 calibration replays with altered hidden target labels/SNR; arrays bitwise identical')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    root=Path('artifacts/uda_calibration_v1');cfg=read_json(root/'protocol.json')['config']
    with threadpool_limits(limits=cfg['threads']):
        audit(root,cfg)
        hidden_metadata_replay(root,cfg)
