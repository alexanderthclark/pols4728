import json, math, random, sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit('Usage: python export_toy.py raw-forest.json toy-fit.json')
raw=json.loads(Path(sys.argv[1]).read_text())
n=len(raw['x1']); B=len(raw['trees']); x=list(zip(raw['x1'],raw['x2']))
assert all(m == 0 for m in raw['mhat']), 'This teaching export requires no outcome adjustment'
u=raw['Y']; v=[w-.5 for w in raw['W']]
max_difference_delta=0.0
target=[.72,.25]

def trace(t,q):
    node=t['root']; path=[node]
    while isinstance(t['nodes'][node],list):
        f,c,l,r=t['nodes'][node];node=l if q[f]<=c else r;path.append(node)
    return path

def weights(t,q):
    leaf=trace(t,q)[-1]; ids=t['nodes'][leaf]['ids'];out=[0.]*n
    assert ids
    for i in ids:out[i]=1/len(ids)
    return out

def local(a):
    global max_difference_delta
    weight_sum=sum(a)
    assert abs(weight_sum-1)<1e-10
    wbar=sum(ai*wi for ai,wi in zip(a,v));ybar=sum(ai*yi for ai,yi in zip(a,u))
    cov=sum(ai*(wi-wbar)*(yi-ybar) for ai,wi,yi in zip(a,v,u))
    var=sum(ai*(wi-wbar)**2 for ai,wi in zip(a,v))
    treated_weight=sum(ai for ai,wi in zip(a,raw['W']) if wi==1)
    control_weight=sum(ai for ai,wi in zip(a,raw['W']) if wi==0)
    assert treated_weight>0 and control_weight>0
    treated_mean=sum(ai*yi for ai,wi,yi in zip(a,raw['W'],u) if wi==1)/treated_weight
    control_mean=sum(ai*yi for ai,wi,yi in zip(a,raw['W'],u) if wi==0)/control_weight
    difference=treated_mean-control_mean
    max_difference_delta=max(max_difference_delta,abs(difference-cov/var))
    assert abs(difference-cov/var)<1e-10
    return dict(cov=cov,var=var,prediction=cov/var,intercept=ybar-cov/var*wbar,
                support=sum(ai>0 for ai in a),weightSum=weight_sum,meanW=wbar,meanY=ybar,
                treatedMean=treated_mean,controlMean=control_mean,
                treatedWeight=treated_weight,controlWeight=control_weight,difference=difference,
                treatedCount=sum(ai>0 and wi==1 for ai,wi in zip(a,raw['W'])),
                controlCount=sum(ai>0 and wi==0 for ai,wi in zip(a,raw['W'])))

# Check every nonempty leaf, not only the three displayed trees, against the
# unmodified native prediction strategy applied to that leaf's stored moments.
native_leaf_delta=0.0;native_leaf_count=0
for t in raw['trees']:
    for node in t['nodes']:
        if not isinstance(node,dict) or not node['ids']:continue
        treated=[raw['Y'][i] for i in node['ids'] if raw['W'][i]==1]
        control=[raw['Y'][i] for i in node['ids'] if raw['W'][i]==0]
        assert treated and control
        delta=abs(sum(treated)/len(treated)-sum(control)/len(control)-node['nativeEstimate'])
        native_leaf_delta=max(native_leaf_delta,delta);native_leaf_count+=1
        assert delta<1e-10

def root_candidates(t,split):
    N=len(split);mv=sum(v[i] for i in split)/N;mu=sum(u[i] for i in split)/N
    var=sum((v[i]-mv)**2 for i in split);slope=sum((v[i]-mv)*(u[i]-mu) for i in split)/var
    labels={i:(v[i]-mv)*(u[i]-mu-slope*(v[i]-mv)) for i in split}
    chosen=t['nodes'][t['root']];feature=chosen[0];ids=sorted(split,key=lambda i:x[i][feature]);ans=[]
    total=sum(labels.values());s=0;wl=0;wr=sum(raw['W'][i] for i in split);nleft=0
    for i in ids[:-1]:
        nleft+=1;s+=labels[i];wl+=raw['W'][i];nr=N-nleft
        nl0=nleft-wl;nr1=wr-wl;nr0=nr-nr1
        eligible=min(wl,nl0,nr1,nr0)>=75 and wl*nl0/nleft>=.05*var and nr1*nr0/nr>=.05*var
        if eligible:
            gain=(s*s/nleft+(total-s)**2/nr-total*total/N)/N
            mean_left=s/nleft;mean_right=(total-s)/nr;balance=nleft*nr/(N*N)
            assert math.isclose(gain,balance*(mean_left-mean_right)**2,rel_tol=1e-12,abs_tol=1e-14)
            ans.append(dict(feature=feature,cut=x[i][feature],gain=gain,eligible=True,
                            nLeft=nleft,nRight=nr,meanLeft=mean_left,meanRight=mean_right,balance=balance))
    chosen_entry=min(ans,key=lambda c:abs(c['cut']-chosen[1]));assert abs(chosen_entry['cut']-chosen[1])<1e-10
    assert chosen_entry['gain']>=max(c['gain'] for c in ans)-1e-10
    keep=set(round(j*(len(ans)-1)/30) for j in range(31));keep.add(ans.index(chosen_entry))
    return [ans[i] for i in sorted(keep)],chosen_entry,slope

display_trees=[]
for b,t in enumerate(raw['trees'][:3]):
    est=set(i for z in t['nodes'] if isinstance(z,dict) for i in z['ids']);split=set(t['sample'])-est
    assert len(split)==600 and len(est)==600 and not split&est
    nodes=[]
    def visit(k,rect,si,ei,depth):
        z=t['nodes'][k];leaf=isinstance(z,dict)
        node=dict(id=k,feature=None if leaf else z[0],cut=None if leaf else z[1],
                  left=None if leaf else z[2],right=None if leaf else z[3],rect=rect,
                  depth=depth,splitIds=sorted(si),estimationIds=sorted(ei),
                  splitCount=len(si),estimationCount=len(ei))
        if ei:
            a=[0.]*n
            for i in ei:a[i]=1/len(ei)
            summary=local(a)
            node['estimate']=summary['prediction']
            for key in ['treatedMean','controlMean','treatedCount','controlCount','treatedWeight','controlWeight','difference']:
                node[key]=summary[key]
        nodes.append(node)
        if not leaf:
            f,c,l,r=z;lo=list(rect);hi=list(rect)
            lo[1 if f==0 else 3]=c;hi[0 if f==0 else 2]=c
            sl={i for i in si if x[i][f]<=c};el={i for i in ei if x[i][f]<=c}
            visit(l,lo,sl,el,depth+1);visit(r,hi,si-sl,ei-el,depth+1)
    visit(t['root'],[0,1,0,1],split,est,0);nodes.sort(key=lambda a:a['id'])
    path=trace(t,target);rootCandidates,chosen,parent_effect=root_candidates(t,split)
    display_trees.append(dict(index=b,number=b+1,root=t['root'],nodes=nodes,path=path,
                              leafId=path[-1],leafIds=t['nodes'][path[-1]]['ids'],
                              weights=weights(t,target),splitCount=len(split),estimationCount=len(est),
                              drawnCount=len(t['sample']),rootCandidates=rootCandidates,rootGain=chosen['gain'],
                              rootParentEffect=parent_effect,
                              rootCandidateScope='Admissible cuts on the feature selected by this tree; the random feature subset is not exported.'))

first=display_trees[0];split=set(first['nodes'][0]['splitIds']);est=set(first['nodes'][0]['estimationIds'])
r=random.Random(4728)
display=sorted(r.sample(sorted(split),40)+r.sample(sorted(est),40)+r.sample(sorted(set(range(n))-split-est),80))
points=[dict(id=i,x1=x[i][0],x2=x[i][1],w=raw['W'][i],y=raw['Y'][i],
             role='split' if i in split else 'estimate' if i in est else 'unused') for i in display]
stages=[];sums=[0.]*n
for b,t in enumerate(raw['trees'],1):
    a=weights(t,target);sums=[a0+a1 for a0,a1 in zip(sums,a)]
    if b in [1,3,20,400]:
        avg=[s/b for s in sums];grid=[0.]*400
        for i,a in enumerate(avg):grid[min(19,int(x[i][0]*20))+20*min(19,int(x[i][1]*20))]+=a
        stages.append(dict(trees=b,weights=avg,grid=grid,gridSize=20,**local(avg)))
stage_errors=[abs(stage['prediction']-native['prediction']) for stage,native in zip(stages,raw['stagePredictions'])]
assert len(stage_errors)==4 and max(stage_errors)<1e-10
error=abs(stages[-1]['prediction']-raw['prediction'][0]);assert error<1e-10
curve=[];max_error=error
for k in range(41):
    q=[k/40,.25];sums=[0.]*n
    for t in raw['trees']:
        ids=t['nodes'][trace(t,q)[-1]]['ids'];contrib=1/(B*len(ids))
        for i in ids:sums[i]+=contrib
    estimate=local(sums)['prediction'];delta=abs(estimate-raw['prediction'][k+1]);max_error=max(max_error,delta)
    assert delta<1e-10
    curve.append(dict(x1=q[0],x2=q[1],truth=2-int(q[0]>=1/3)-int(q[0]>=2/3),prediction=estimate,se=raw['se'][k+1]))
result=dict(meta=dict(n=n,numTrees=B,seed=4728,grfVersion='2.5.0',engine='Unmodified GRF 2.5.0 C++ core',
                     minNodeSize=75,nuisanceTrees=0,sampleFraction=.5,honestyFraction=.5,
                     displayedPointCount=len(points),weightIndex='Original zero-based observation ID; weights[point.id]',
                     gridLayout='grid[ix + gridSize * iy], x1 horizontal, x2 vertical increasing upward',
                     treeSelection='First three trees in native forest order; no accuracy-based selection.',
                     outcome='Simulated intention-to-vote score',units='score points',
                     dgp='Y = 4 + X1 + W * tau(X1) + epsilon; tau = 2, 1, 0 at X1=1/3,2/3; 0 is left-wing and 1 is right-wing; epsilon uniform[-0.5,0.5].',
                     adjustment='No outcome adjustment (Y.hat = 0); known randomized treatment propensity 0.5. Constant treatment centering leaves slopes unchanged with an intercept.'),
            target=dict(x1=.72,x2=.25,truth=0,prediction=raw['prediction'][0],se=raw['se'][0]),
            points=points,trees=display_trees,weightStages=stages,curve=curve,
            verification=dict(maxPredictionDelta=max_error,queries=42,allWeightsSumToOne=True,
                              nativeLeafChecks=native_leaf_count,maxNativeLeafDelta=native_leaf_delta,
                              nativeStageChecks=4,maxNativeStageDelta=max(stage_errors),
                              maxDifferenceRegressionDelta=max_difference_delta))
Path(sys.argv[2]).write_text(json.dumps(result,separators=(',',':'))+'\n')
print(json.dumps(dict(n=n,trees=B,target=result['target'],firstTree=dict(nodes=len(first['nodes']),rootGain=first['rootGain'],leafN=len(first['leafIds'])),verification=result['verification'],stages=[{k:s[k] for k in ['trees','support','prediction']} for s in stages]),indent=2))
