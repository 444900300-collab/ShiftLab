"""Post-review sensitivity check, outside ShiftLab. Python 3.10+ stdlib.
Run: python r2_calibrate.py TRANSFER_DIR NEW_OUTPUT_DIR
No project imports, downloads, new inference, or modifications to inputs.
"""
import csv, sys, json, hashlib, platform, math
from collections import defaultdict
from statistics import fmean as mean
from pathlib import Path
if not __debug__: raise SystemExit('Do not run with -O.')
base=Path(sys.argv[1]).resolve()
dest=Path(sys.argv[2]).resolve()
if dest==base or base in dest.parents: raise SystemExit('Choose a directory outside the transfer folder.')
dest.mkdir(exist_ok=False,parents=True)
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def write(name,fields,rows):
    with (dest/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        for r in rows:w.writerow([format(v,'.9f') if type(v)==float else v for v in r])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
print('Post-review, exploratory only. Python',platform.python_version(),flush=True)
man=base/'ShiftLab/shiftlab/manifest.json'
assert sha(man)=='e7f1bdb503a45863b5889328b969a7c5d84cc8ab85fb12272a42942061cf9d05'
m=json.loads(man.read_text(encoding='utf8'))
assert len(m['files'])==18
for n,d in m['files'].items():assert sha(base/'inputs'/n)==d['sha256']
digests={s.split('  ',1)[1]:s.split('  ',1)[0] for s in (base/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()}
for name in ('panels.csv','pair_policies.csv','bootstrap.csv','summary.csv'):
    assert sha(base/'results'/name)==digests['results/'+name]
assert sha(base/'results/panels.csv')==m['expected_sha256']
panels=read(base/'results/panels.csv')
p={(r['task'],r['target_pair'],int(r['budget_pct']),int(r['mask'])):r for r in panels}
assert len(p)==len(panels)==2268
assert all(int(r['eligible_old_correct'])*int(r['budget_pct'])//100==int(r['rerun_n']) for r in panels)
tasks={'MMLU-Pro':('mcq_n3000',3000),'GPQA':('gpqa',448),'GSM8K':('gsm8k',1319)}
targets=['qwen','llama','mistral','gemma12']
pool=['qwen2','llama','mistral','gemma12']
logs={(t,k):read(base/'inputs'/('results_'+k+'_'+s+'.csv')) for t,(s,n) in tasks.items() for k in set(targets+pool)}
tiers=['old_conf','six_uniform','six_lowconf','five_uniform','five_lowconf']
contrasts=['six_uniform_minus_old_conf','six_lowconf_minus_old_conf','six_minus_five_uniform',
           'six_minus_five_lowconf','interaction_lowconf_minus_uniform','six_lowconf_minus_six_uniform']
def dif(x):
    old,u,l,f,h=x
    return [u-old,l-old,u-f,l-h,(l-h)-(u-f),l-u]
def means(rows):return tuple(map(mean,zip(*rows)))
def group(indices,score):
    d=defaultdict(list)
    for j in indices:d[score[j]].append(j)
    return [d[z] for z in sorted(d)]
def fast_rank(groups):
    # Singleton groups with no confidence ties can use a prefix scan.
    if all(len(g)==1 for g in groups):return [g[0] for g in groups],None
    return None,groups
def hit(plan,w,y,b):
    singleton,groups=plan
    total=0
    if singleton is not None:
        for j in singleton:
            c=w[j]
            if c>=b:return total+y[j]*b
            if c: total+=y[j]*c;b-=c
    else:
        for g in groups:
            size=fail=0
            for j in g:
                size+=w[j];fail+=w[j]*y[j]
            if not size:continue
            if b<=size:return total+fail*b/size
            total+=fail;b-=size
    assert b==0
    return total
def check_slow(plan,w,y,b):
    # Compare the compressed estimator to an expanded, per-occurrence ranking.
    one,many=plan
    ranked=[]
    for rank,g in enumerate(many if many is not None else ([j] for j in one)):
        for j in g: ranked.extend([(rank,y[j])]*w[j])
    if not b:return 0.
    boundary=ranked[b-1][0]
    above=[e for r,e in ranked if r<boundary]
    edge=[e for r,e in ranked if r==boundary]
    return sum(above)+(b-len(above))*sum(edge)/len(edge)
def prepare(t,k):
    records=logs[t,k]
    ok=[j for j,r in enumerate(records) if r['old_correct']=='1']
    conf=[float(r['conf_old']) for r in records]
    refs=[(a,side) for a in pool if a!=('qwen2' if k=='qwen' else k) for side in ('old','new')]
    n=len(records)
    assert n==tasks[t][1]
    for a,_ in refs:
        assert [r['gold'] for r in logs[t,a]]==[r['gold'] for r in records]
    miss=[[int(r[side+'_correct']=='0') for r in logs[t,a]] for a,side in refs]
    risk=list(map(sum,zip(*miss)))
    order=[fast_rank(group(ok,conf))]
    masks=[]
    for off in [-1,*range(6)]:
        mask=63 if off<0 else 63-(1<<off)
        masks.append(mask)
        z=[-risk[i]+(miss[off][i] if off>=0 else 0) for i in range(n)]
        order.append(fast_rank(group(ok,z)))
        order.append(fast_rank(group(ok,list(zip(z,conf)))))
    # For the single-reference comparator select on other tasks only.
    accuracy=[mean([mean([int(r[side+'_correct']) for r in logs[ot,a]]) for ot in tasks if ot!=t]) for a,side in refs]
    best=max(range(6),key=lambda i:(accuracy[i],-i))
    # Only now read the new target outcomes.
    y=[int(r['old_correct']=='1' and r['new_correct']=='0') for r in records]
    return ok,y,[j for j in ok if y[j]],order,masks,refs,best
cases={(t,k):prepare(t,k) for t in tasks for k in targets}
def score(case,w,pct=10,check=False):
    ok,y,ev,order,masks,refs,best=case
    elig=sum(map(w.__getitem__,ok))
    total=sum(map(w.__getitem__,ev))
    assert total
    b=elig*pct//100
    vals=[hit(z,w,y,b)*100/total for z in order]
    if check:
        assert all(abs(a-check_slow(z,w,y,b)*100/total)<1e-10 for a,z in zip(vals,order))
    return [*vals[:3],mean(vals[3::2]),mean(vals[4::2])],vals,(elig,total,b)
cells=[]; main={}; removed=[]
for pct in (5,10,20):
    for (t,k),case in cases.items():
        x,v,(eligible,total,b)=score(case,[1]*tasks[t][1],pct,True)
        main[t,k,pct]=x
        for i,mask in enumerate(case[4]):
            r=p[t,k,pct,mask]
            assert all(int(r[col])==num for col,num in zip(('eligible_old_correct','regressions','rerun_n'),(eligible,total,b)))
            assert abs(v[1+2*i]-float(r['recall_random_tie_pct']))<5.1e-8
            assert abs(v[2+2*i]-float(r['recall_lowconf_tie_pct']))<5.1e-8
            if pct==10 and i:
                removed.append((t,k,'_'.join(case[5][i-1]),mask,x[1]-v[1+2*i],x[2]-v[2+2*i]))
        single=p[t,k,pct,1<<case[-1]]
        cells.append((t,k,pct,eligible,total,b,b*100/eligible,*x,*dif(x),single['reference_models'],float(single['recall_random_tie_pct']),float(single['recall_lowconf_tie_pct'])))
write('cells.csv',['task','target','budget_pct','eligible','regressions','slots','random_item_expected_pct',*tiers,*contrasts,'source_best_single','single_uniform','single_lowconf'],cells)
write('drop_one.csv',['task','target','removed_reference','remaining_mask','six_minus_five_uniform_pp','six_minus_five_lowconf_pp'],removed)
point=[]
for pct in (5,10,20):
    for t in [*tasks,'all']:
        sub=[r for r in cells if r[2]==pct and (t=='all' or r[0]==t)]
        x=means([r[7:12] for r in sub])
        budget=(sum(r[3] for r in sub),sum(r[4] for r in sub),sum(r[5] for r in sub))
        if pct==10 and t=='all':assert budget==(7901,1576,785)
        row=[pct,t,*budget,mean([r[6] for r in sub]),*x,*dif(x),mean(r[-2] for r in sub),mean(r[-1] for r in sub)]
        point.append(row)
        if pct==10 or t=='all': print('point',pct,t,*budget,[round(a,5) for a in row[5:]],flush=True)
write('means.csv',['budget_pct','task','sum_eligible','sum_regressions','sum_slots','random_item_expected_pct',*tiers,*contrasts,'single_uniform','single_lowconf'],point)
for i,c in enumerate(contrasts):
    ys=[dif(x)[i] for (t,k,pct),x in main.items() if pct==10]
    print(c, 'pos/neg/tie',sum(y>1e-9 for y in ys),sum(y<-1e-9 for y in ys),sum(abs(y)<=1e-9 for y in ys))
pair=read(base/'results/pair_policies.csv')
pairs={(r['task'],r['target_pair'],r['source_rule']):r for r in pair if r['budget_pct']=='10'}
f=['max_accuracy','min_error_phi','max_disagreement']
pv=[]
for t,k in cases:
    rx=[r for (ta,ka,b,mk),r in p.items() if (ta,ka,b)==(t,k,10) and r['num_models']=='2']
    mu=lambda rows:mean(float(r['recall_random_tie_pct']) for r in rows)
    q=[pairs[t,k,col] for col in f]
    pv.append([t,k,mu(rx),mu([r for r in rx if r['num_families']=='2']),*[float(v['recall_random_tie_pct']) for v in q],*[int(v['mask']) for v in q],q[0]['reference_models']])
write('policies.csv',['task','target','avg15','avg12_cross_family',*f,*[s+'_mask' for s in f],'max_accuracy_names'],pv)
for t in [*tasks,'all']:
    vals=means(r[2:7] for r in pv if t=='all' or r[0]==t)
    print('pairs',t, [round(a,6) for a in vals])
print('phi and disagreement identical',sum(r[-2]==r[-3] for r in pv),'both new',sum(r[-1].count('_new')==2 for r in pv),flush=True)
# A decision-focused check. Select one reference by maximum mean accuracy
# on both OTHER tasks (all rows, unrounded; equal task weights, first index
# on an exact tie). Re-select inside each paired resample. Never optimize
# recall on the evaluated task. This is a retrospective sensitivity check.
source={}
singleplans={}
for t in tasks:
    for ref in {(a,side) for a in pool for side in ('old','new')}:
        a,side=ref
        source[t,ref]=[j for j,r in enumerate(logs[t,a]) if r[side+'_correct']=='1']
    for k in targets:
        ok,_,_,_,_,refs,_=cases[t,k]
        oldconfidence=[float(r['conf_old']) for r in logs[t,k]]
        for ref in refs:
            a,side=ref
            singleplans[t,k,ref]=fast_rank(group(ok,[(int(r[side+'_correct']),oldconfidence[j]) for j,r in enumerate(logs[t,a])]))
def choose(wts,basevals,initial=False):
    meansrc={(t,ref):sum(map(wts[t].__getitem__,correct))/tasks[t][1] for (t,ref),correct in source.items()}
    diffs=[];omit=[];pooled=[0.,0.,0.,0.]
    for (t,k),(ok,y,ev,order,masks,refs,best) in cases.items():
        chosen=max(refs,key=lambda x:sum(meansrc[r,x] for r in tasks if r!=t))
        w=wts[t]
        b=sum(map(w.__getitem__,ok))//10
        total=sum(map(w.__getitem__,ev))
        old,six=basevals[t,k][0]*total/100,basevals[t,k][2]*total/100
        one=hit(singleplans[t,k,chosen],w,y,b)
        if initial:
            assert chosen==refs[best]
            assert abs(one*100/total-float(p[t,k,10,1<<best]['recall_lowconf_tie_pct']))<5.1e-8
        diffs.append((six-one)*100/total)
        if t!='GSM8K':omit.append((six-old)*100/total)
        for i,amount in enumerate([total,old,one,six]):pooled[i]+=amount
    n,a,b,c=pooled
    return (mean(diffs),mean(omit),100*(c-a)/n,100*(c-b)/n,c-a,c-b)
comparison=['macro_six_low_minus_selected_single_low_pp','macro_six_low_minus_conf_excluding_GSM8K_pp','pooled_six_low_minus_conf_pp','pooled_six_low_minus_selected_single_low_pp','total_extra_hits_six_low_minus_conf','total_extra_hits_six_low_minus_selected_single_low']
z0=choose({t:[1]*n for t,(_,n) in tasks.items()},{(t,k):main[t,k,10] for t,k in cases},True)
otherdraw=[]
checkrows=[]
for (t,k),(ok,y,ev,order,masks,refs,best) in cases.items():
    b=len(ok)//10
    def actual(plan):
        one,many=plan
        if one is not None:return set(one[:b])
        selected=[]
        for g in many:
            selected.extend(g)
            if len(selected)>=b:break
        assert len(selected)==b,'boundary ties: compare expected counts instead'
        return set(selected)
    ca,cs,c6=actual(order[0]),actual(singleplans[t,k,refs[best]]),actual(order[2])
    true=set(ev)
    checkrows.append((t,k,'_'.join(refs[best]),b,len(ca&true),len(cs&true),len(c6&true),len(cs&c6),len(cs&c6&true),len((cs-c6)&true),len((c6-cs)&true)))
write('selected_overlap.csv',['task','target','source_selected_single','budget','conf_hits','single_low_hits','six_low_hits','shared_shortlist','shared_hits','only_single_hits','only_six_hits'],checkrows)
print('observed from budget onwards:',list(map(sum,zip(*(r[3:] for r in checkrows)))))
history=read(base/'history/ShiftLab-Offline-Replay.csv')
for r in cells:
    prior=next(s for s in history if (s['dataset'],s['target_pair'],round(float(s['task_budget_fraction'])*100))==tuple(r[:3]))
    assert abs(float(prior['old_conf_recall_pct'])-r[7])<5.1e-6
print('Cross-check against prior history/ShiftLab-Offline-Replay.csv: all 36 old-confidence recalls match.')
if '--quick' in sys.argv:sys.exit()
# Reproduce the frozen sequence of 2,000 paired, within-task resamples.
state=20261216
draws={s:[] for s in [*tasks,'all']}
for trial in range(2000):
    wts={};basevals={}
    for t,(_,n) in tasks.items():
        w=[0]*n
        for _ in range(n):
            state=(1664525*state+1013904223)%(2**32)
            w[state*n//(2**32)]+=1
        wts[t]=w
        for k in targets:basevals[t,k]=score(cases[t,k],w,10,trial in (0,999,1999))[0]
        x=means(basevals[t,k] for k in targets)
        draws[t].append([*x,*dif(x)])
    otherdraw.append(choose(wts,basevals))
    draws['all'].append(means(draws[t][-1] for t in tasks))
    if (trial+1)%500==0:print('bootstrap',trial+1,flush=True)
archive={r['task']:r for r in read(base/'results/bootstrap.csv') if r['contrast']=='six_minus_five'}
intervals=[]
for t,vals in draws.items():
    point0=next(r[6:17] for r in point if r[0]==10 and r[1]==t)
    for col,a,z in zip(tiers+contrasts,point0,zip(*vals)):
        sort=sorted(z)
        line=[t,col,a,sort[49],sort[1949]]
        if col=='six_minus_five_uniform':
            assert all(abs(v-float(archive[t][j]))<5.1e-8 for v,j in zip(line[2:],['difference_pp','lower_pp','upper_pp']))
        if t=='all':print(t,col,*[round(a,7) for a in line[2:]])
        intervals.append(line)
write('paired_10.csv',['task','metric','estimate','p025_rank50','p975_rank1950'],intervals)
extra=[]
for name,point_value,series in zip(comparison,z0,zip(*otherdraw)):
    vals=sorted(series)
    numbers=[name,point_value,vals[49],vals[1949]]
    extra.append(numbers)
    print(name, *[round(x,6) for x in numbers[1:]])
write('sensitivity_10.csv',['contrast','estimate','p025_rank50','p975_rank1950'],extra)
print('PASS 18 inputs, 252 panel rows with both rankings across budgets, direct expanded draws and all 4 archived uniform six-minus-five intervals.')
