"""Read-only analysis of matched dynamic dialogue runs."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):return str(x).removesuffix('(query)').removeprefix('case:')
def ids(items):return {norm(x) for x in items}
def ratio(a,b):return a/b if b else None
def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def validate_user_reply_protocols(runs):
    # Missing protocol is the original three-value format, not the current default.
    protocols = {name: m.get('user_reply_protocol') or 'legacy_yes_no_unknown'
                 for name, m, _, _ in runs}
    if len(set(protocols.values())) > 1:
        details = '\n'.join(f'  {name}: {protocol}' for name, protocol in protocols.items())
        raise ValueError(
            'Unmatched user_reply_protocol; input runs use different user simulators:\n'
            + details + '\nSelect runs generated with the same reply protocol. '
            'Legacy Yes/No/Unknown results must be rerun for text replies in a new output directory; '
            'changing manifest labels or directory names does not convert recorded conversations.')
    for name, manifest, records, _ in runs:
        expected = manifest.get('user_reply_protocol')
        for episode_id, record in records.items():
            if record.get('user_reply_protocol') != expected:
                raise ValueError(f'user_reply_protocol differs between manifest and episode '
                                 f'{episode_id} in {name}')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'results')
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();runs=[];sources={}
    for folder in a.runs:
        pred=folder/'predictions.json';manifest=folder/'manifest.json';diag=folder/'diagnostics.json'
        d=load(pred);m=load(manifest);rs={k:v for k,v in d.items() if k!='summary'}
        if not rs:raise ValueError(f'Empty run: {folder}')
        if len(rs)!=m['limit']:raise ValueError(f'Incomplete run: {folder}')
        for f in (pred,manifest,diag):sources[str(f.resolve())]=digest(f)
        runs.append((folder.name,m,rs,load(diag)))
    validate_user_reply_protocols(runs)
    _,base,cohort,_=runs[0]
    for name,m,rs,_ in runs:
        for key in ['episodes_sha256','corpus_sha256','initialization_sha256','model','ksc_model','user_model','max_turns']:
            if m.get(key)!=base.get(key):raise ValueError(f'Unmatched {key}: {name}')
        if set(rs)!=set(cohort):raise ValueError('Episode cohorts differ')
        for key,r in rs.items():
            if any(r.get(k)!=cohort[key].get(k) for k in ['question','golden_id','golden_response']):raise ValueError('Episode identity mismatch')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    tables=[];curves=[];audit=[];horizon=base['max_turns']
    for name,m,rs,diagnostics in runs:
        method=m['agent'];n=len(rs);status=Counter(r['status'] for r in rs.values());replies=sum(sum(t.get('role')=='user' for t in r['history'])-1 for r in rs.values())
        tokens_in=tokens_out=calls=0;usage_complete=True
        for record in diagnostics.values():
            for t in record.get('trace',[]):
                if t['stage'] in {'user_simulator','retriever'}:continue
                calls+=1;usage=(t.get('metadata') or {}).get('usage') or {}
                if 'prompt_tokens' not in usage or 'completion_tokens' not in usage:usage_complete=False
                tokens_in+=usage.get('prompt_tokens',0);tokens_out+=usage.get('completion_tokens',0)
        tables.append(dict(run=name,method=method,n=n,joint_success=sum(r['evaluation']['correct'] for r in rs.values())/n,case_selection_accuracy=sum(r['evaluation']['id_correct'] for r in rs.values())/n,mean_clarification_replies=replies/n,assistant_calls_per_sample=calls/n,assistant_input_tokens_per_sample=tokens_in/n if usage_complete else None,assistant_output_tokens_per_sample=tokens_out/n if usage_complete else None,token_usage_complete=usage_complete,completed=status['completed'],max_turns=status['max_turns'],information_exhausted=status['information_exhausted'],errors=status['error']))
        trajectories=[]
        for key,r in rs.items():
            gold=norm(r['golden_id']);initial=ids(r['initial_retrieval']['case_ids']);ever=False;last_pool=initial;last_available=None;states=[];success_at=None;reply_count=0
            for t in r['turns']:
                if t.get('status')=='information_exhausted':continue
                pool=ids(t.get('retrieval',{}).get('case_ids',last_pool));ever|=gold in pool
                knowledge=t.get('ksc') or t.get('knowledge') or {}
                if 'available_cases' in knowledge:last_available=ids(knowledge['available_cases'])
                post=t.get('post_policy',{})
                if post.get('label')=='recommend' and r['evaluation']['correct']:success_at=reply_count
                states.append((pool.copy(),ever,None if last_available is None else last_available.copy()))
                audit.append(dict(run=name,episode_id=key,turn=t['turn'],current_hit=gold in pool,cumulative_hit=ever,available_count=len(last_available) if last_available is not None else None,golden_available=gold in last_available if last_available is not None else None))
                last_pool=pool
                if 'user_response'in t:reply_count+=1
            trajectories.append((gold,gold in initial,states,success_at))
        for t in range(1,horizon+1):
            current=cumulative=recovery=initial_misses=available_count=retained=eligible=observed=0;candidate_defined=True
            for gold,initial_hit,states,success_at in trajectories:
                initial_misses+=not initial_hit
                if not states:raise ValueError('No recorded state')
                pool,ever,available=states[min(t,len(states))-1];observed+=t<=len(states)
                current+=gold in pool;cumulative+=ever;recovery+=not initial_hit and ever
                if available is None:candidate_defined=False
                else:available_count+=len(available);eligible+=gold in pool;retained+=gold in available and gold in pool
            curves.append(dict(run=name,method=method,turn=t,n=n,observed=observed,current_hit=current/n,cumulative_hit=cumulative/n,initial_misses=initial_misses,recovered=recovery,recovery_rate=ratio(recovery,initial_misses),mean_candidates=available_count/n if candidate_defined else None,golden_retention=ratio(retained,eligible) if candidate_defined else None,retention_denominator=eligible if candidate_defined else None))
        for budget in range(horizon):
            count=sum(s is not None and s<=budget for _,_,_,s in trajectories)
            for row in curves:
                if row['run']==name and row['turn']==budget+1:row.update(clarification_budget=budget,observed_success_by_budget=count/n)
    headers=list(tables[0])
    markdown=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    markdown += ['| '+' | '.join(str(row[k]) if row[k] is not None else 'NA' for k in headers)+' |' for row in tables]
    (out/'main_results.md').write_text('\n'.join(markdown)+'\n')
    write_csv(out/'main_results.csv',tables);write_csv(out/'curves.csv',curves);write_csv(out/'episode_turns.csv',audit)
    if not a.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        def save(fig,name):
            fig.tight_layout()
            for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=200)
            plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4))
        for name,_,_,_ in runs:
            rows=[r for r in curves if r['run']==name];ax.step([r['clarification_budget'] for r in rows],[r['observed_success_by_budget'] for r in rows],where='post',label=rows[0]['method'])
        ax.set(xlabel='Observed clarification replies',ylabel='Cumulative joint success',ylim=(0,1));ax.legend();save(fig,'01_success_by_observed_replies')
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for name,_,_,_ in runs:
            rows=[r for r in curves if r['run']==name]
            for ax,key in zip(axes,['current_hit','cumulative_hit','recovery_rate']):ax.plot([r['turn'] for r in rows],[float('nan') if r[key] is None else r[key] for r in rows],label=rows[0]['method'])
        for ax,title in zip(axes,['Current coverage (GPS K=1; others K=5)','Cumulative coverage','Initial-miss recovery']):ax.set(title=title,xlabel='Assistant turn',ylim=(0,1));ax.legend()
        save(fig,'02_retrieval_coverage_recovery')
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for name,m,_,_ in runs:
            if m['agent'] not in {'kstate','contentonly'}:continue
            rows=[r for r in curves if r['run']==name]
            for ax,key in zip(axes,['mean_candidates','golden_retention']):ax.plot([r['turn'] for r in rows],[float('nan') if r[key] is None else r[key] for r in rows],label=m['agent'])
        axes[0].set(ylabel='Mean available candidates');axes[1].set(ylabel='Golden retention conditional on current hit',ylim=(0,1))
        for ax in axes:ax.set_xlabel('Assistant turn');ax.legend()
        save(fig,'03_candidate_contraction_retention')
    for path,sha in sources.items():
        if digest(Path(path))!=sha:raise RuntimeError('Input changed during analysis')
    (out/'analysis_manifest.json').write_text(json.dumps({'sources_sha256':sources,'script_sha256':digest(Path(__file__)),'carry_forward':'final observed pool and candidate set retained after stopping','success_curve':'observed trajectory, not rerun budget experiment','token_scope':'assistant only; initialization and simulator excluded; usage includes reasoning when provider includes it','currency_cost':'not estimated'},indent=2))
    print(out.resolve())
if __name__=='__main__':main()
