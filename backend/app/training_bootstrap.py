"""Load only validated, portable local artifacts; preserve existing user policies and private data."""
import hashlib,json,time,sqlite3,os
from pathlib import Path
from . import storage,providers


def initialize():
    if os.getenv("NEUROROUTE_DISABLE_BOOTSTRAP")=="1":return
    root=Path(__file__).parent/'artifacts'
    hybrid=root/'hybrid_routing_policy.json'
    if hybrid.exists():
        digest=hashlib.sha256(hybrid.read_bytes()).hexdigest()
        policy=json.loads(hybrid.read_text())
        if storage.config('hybrid_policy_bootstrap_sha')!=digest and policy.get('status')=='active' and policy.get('validated') and policy.get('heldout',{}).get('policy_not_worse') and policy.get('provider_mode')=='HYBRID_FREE':
            if not storage.config('router_policy_v3:live'):
                storage.set_config('router_policy_v3:live',policy)
                storage.set_config('router_policy_candidate_v3:live',policy)
            storage.set_config('hybrid_policy_bootstrap_sha',digest)
    policy_path=root/'local_routing_policy.json' 
    if policy_path.exists() and storage.config('local_policy_bootstrap_sha')!=hashlib.sha256(policy_path.read_bytes()).hexdigest():
        policy=json.loads(policy_path.read_text())
        if policy.get('status')=='active' and policy.get('validated') and policy.get('heldout',{}).get('policy_not_worse') and policy.get('provider_mode')=='LOCAL_ONLY':
            if not storage.config('router_policy_v3:live'):
                storage.set_config('router_policy_v3:live',policy)
                storage.set_config('router_policy_candidate_v3:live',policy)
            storage.set_config('local_policy_bootstrap_sha',hashlib.sha256(policy_path.read_bytes()).hexdigest())
    path=root/'answer_calibration_local.json'
    if path.exists() and storage.config('local_calibration_bootstrap_sha')!=hashlib.sha256(path.read_bytes()).hexdigest():
        calibration=json.loads(path.read_text())
        if calibration.get('status')=='active' and calibration.get('supported_intent_groups')==['deterministic'] and not storage.config('answer_calibration:LOCAL_ONLY'):
            storage.set_config('answer_calibration:LOCAL_ONLY',calibration)
            storage.set_config('local_calibration_bootstrap_sha',hashlib.sha256(path.read_bytes()).hexdigest())
    from . import answer_calibration
    hpath=root/'answer_calibration_hybrid_free.json'
    if hpath.exists() and storage.config('hybrid_calibration_bootstrap_sha')!=hashlib.sha256(hpath.read_bytes()).hexdigest():
        hcal=json.loads(hpath.read_text())
        gates=hcal.get('gates') or {}
        if hcal.get('status')=='active' and hcal.get('provider_mode')=='HYBRID_FREE' and hcal.get('feature_names')==answer_calibration.NAMES and gates and all(gates.values()) and not storage.config('answer_calibration:HYBRID_FREE'):
            storage.set_config('answer_calibration:HYBRID_FREE',hcal)
            storage.set_config('hybrid_calibration_bootstrap_sha',hashlib.sha256(hpath.read_bytes()).hexdigest())
    for modality in ('vision','audio'):
        mpath=root/f'answer_calibration_{modality}_hybrid_free.json'
        if mpath.exists() and storage.config(f'{modality}_calibration_bootstrap_sha')!=hashlib.sha256(mpath.read_bytes()).hexdigest():
            mcal=json.loads(mpath.read_text())
            mgates=mcal.get('gates') or {}
            if mcal.get('status')=='active' and mcal.get('feature_names')==answer_calibration.NAMES and mgates and all(mgates.values()) and not storage.config(f'answer_calibration:{modality}:HYBRID_FREE'):
                storage.set_config(f'answer_calibration:{modality}:HYBRID_FREE',mcal)
                storage.set_config(f'{modality}_calibration_bootstrap_sha',hashlib.sha256(mpath.read_bytes()).hexdigest())
    pending=storage.DATA/'hybrid_activation.json'
    if not pending.exists():return
    digest=hashlib.sha256(pending.read_bytes()).hexdigest()
    if storage.config('hybrid_activation_sha')==digest:return
    data=json.loads(pending.read_text())
    backup=storage.DATA/'backups'/('before-hybrid-'+str(int(time.time()))+'.db');backup.parent.mkdir(exist_ok=True)
    with storage.db() as source, sqlite3.connect(backup) as target:source.backup(target)
    states=storage.config('provider_state',{}) or {}
    for name,state in data.get('local_provider_state',{}).items():
        if name.startswith('ollama:'):states[name]=state
    storage.set_config('provider_state',states);providers.STATE.update(states)
    checks=storage.config('component_checks',{}) or {}
    for tier,models in data.get('local_component_checks',{}).items():
        if tier not in providers.TIERS:continue
        checks.setdefault(tier,{}).update({name:check for name,check in models.items() if name.startswith('ollama:')})
    storage.set_config('component_checks',checks)
    for row in data.get('training_observations',[]):
        if row.get('split')!='train':continue
        with storage.db() as connection:
            exists=connection.execute('SELECT 1 FROM observations_v2 WHERE trace_id=? AND source=?',(row['trace_id'],'hybrid-collection-v2')).fetchone()
        if exists:continue
        storage.observe(mode='live',trace_id=row['trace_id'],intent=row.get('intent'),intent_group=row['intent_group'],complexity=row['complexity'],category='collection',
            route=row['route'],route_family=row['route_family'],model=';'.join(row.get('models',[])) or None,profile='collection',outcome='success' if row['correct'] else 'incorrect',
            verified=int(bool(row.get('confidence'))),correct=row['correct'],latency_ms=row['latency_ms'],model_calls=row['model_calls'],tool_calls=row.get('tool_calls',0),tokens=row['tokens'],cost=row['cost'],source='hybrid-collection-v2')
    from . import custom_datasets
    for benchmark in data.get('benchmarks',[]):
        benchmark['owner']=custom_datasets.owner()
        benchmark['provenance']='Imported actual local validation; full initial failures retained separately'
        with storage.db() as connection:
            connection.execute('INSERT OR IGNORE INTO benchmarks VALUES(?,?,?)',(benchmark['id'],benchmark['mode'],json.dumps(benchmark)))
    storage.set_config('hybrid_activation_sha',digest)
