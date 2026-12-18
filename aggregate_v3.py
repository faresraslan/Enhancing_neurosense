import glob, numpy as np, pandas as pd
from scipy import stats
old=pd.concat([pd.read_csv(f) for f in glob.glob('results_v2/eval_seed*.csv')])
new=pd.concat([pd.read_csv(f) for f in glob.glob('results_v3/eval_seed*.csv')])
old['method']=old.method.replace({'NS-oracle-fixed':'NS-oracle'})
df=pd.concat([old,new]); df.to_csv('results_v3/raw_all_methods.csv',index=False)
order=['NS-oracle','NS-noisyIDS','Ext-v1','Ext-v2','Ext-v3','MinHop','TrustGreedy','TrustGreedy+evidence']
K=['pdr','energy','delay_ms','exposure','affected','dr','fpr']
def ci(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    return stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
att=df[df.scenario!='none'].groupby(['method','seed'])[K].mean().reset_index()
print('seeds',df.seed.nunique(),'\n## pooled over 4 attack scenarios')
for m in order:
    v=att[att.method==m]; print(f"{m:21s}"+" ".join(f"{k}={v[k].mean():.3f}±{ci(v[k]):.3f}" for k in K))
print('\n## per scenario PDR / energy')
for sc in ['none','single','ddos','deception','mixed']:
    print(sc)
    for m in order:
        v=df[(df.scenario==sc)&(df.method==m)]; print(f"  {m:21s} pdr={v.pdr.mean():.3f}±{ci(v.pdr):.3f} energy={v.energy.mean():.3f} delay={v.delay_ms.mean():.1f} expo={v.exposure.mean():.3f} dr={v.dr.mean():.2f}")
print('\n## paired tests (pooled over attack scenarios, by seed)')
for a,b in [('Ext-v3','Ext-v1'),('Ext-v3','Ext-v2'),('Ext-v3','NS-noisyIDS'),('Ext-v3','NS-oracle'),('NS-noisyIDS','NS-oracle'),('Ext-v3','TrustGreedy+evidence')]:
    x=att[att.method==a].sort_values('seed'); y=att[att.method==b].sort_values('seed')
    print(a,'vs',b,' | '.join(f"{k}:{np.mean(x[k].values-y[k].values):+.4f}(p={stats.ttest_rel(x[k].values,y[k].values)[1]:.3f})" for k in ['pdr','energy','delay_ms','exposure','affected']))
print('\n## paired tests per scenario: PDR')
for a,b in [('Ext-v3','Ext-v1'),('Ext-v3','NS-noisyIDS'),('Ext-v3','NS-oracle')]:
    out=[]
    for sc in ['none','single','ddos','deception','mixed']:
        x=df[(df.scenario==sc)&(df.method==a)].sort_values('seed').pdr.values; y=df[(df.scenario==sc)&(df.method==b)].sort_values('seed').pdr.values
        out.append(f"{sc}:{np.mean(x-y):+.4f}(p={stats.ttest_rel(x,y)[1]:.2f})")
    print(a,'vs',b,' | '.join(out))
