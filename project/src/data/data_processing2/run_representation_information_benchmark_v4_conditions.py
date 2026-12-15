#!/usr/bin/env python3
"""Test A v4: within-population unseen-cell benchmark with operating conditions.

Runs three feature variants on identical cells/splits:
  condition_only          = [temperature, charge C-rate, discharge C-rate]
  physical_only           = 28D [14 EFC50, abs(EFC50-EFC0)]
  physical_plus_condition = 28D + the three operating-condition variables

Paper condition definition:
  temperature = raw feature column 56
  charge rate = mean of non-zero columns 58,60,62,64
  discharge rate = mean of non-zero columns 66,68,70,72

Our inference condition definition:
  temperature_C, charge_c_rate, discharge_c_rate

All condition variables are standardized inside each training fold together with the
physical inputs. Test A uses nested leave-one-cell-out CV within each population.
"""
from __future__ import annotations

import argparse, hashlib, itertools, json, platform, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.stats import pearsonr, spearmanr, ConstantInputWarning
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

PUBLIC = ["25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6"]
ALL_POPS = PUBLIC + ["POUCH"]
PAPER_STEMS = {"25R":"25r","HG2":"hg2","M1A":"m1a","MJ1":"mj1","VTC5A":"vtc5a","VTC6":"vtc6"}
OUR_POUCH = {"PA","PBC","PD"}
OUR_FEATURES = [
    "D_s_n [m2/s]_feature","D_s_p [m2/s]_feature",
    "k_n [(A/m2)(mol/m3)^(-1.5)]_feature","k_p [(A/m2)(mol/m3)^(-1.5)]_feature",
    "D_e_feature","sigma_e [S/m]_feature","R_f [ohm*m^2]_feature",
    "eps_s_n_feature","eps_s_p_feature","theta_h_n_feature","theta_l_n_feature",
    "theta_h_p_feature","theta_l_p_feature","theta_off_feature",
]
COND_COLS = ["cond_temperature_C","cond_charge_c_rate","cond_discharge_c_rate"]
PHYS_COLS = [f"x{i}" for i in range(28)]
VARIANTS = {
    "condition_only": COND_COLS,
    "physical_only": PHYS_COLS,
    "physical_plus_condition": PHYS_COLS + COND_COLS,
}
RIDGE_GRID = [{"alpha":a} for a in [1e-3,1e-2,1e-1,1.0,10.0,100.0]]
EN_GRID = [{"alpha":a,"l1_ratio":l} for a,l in itertools.product([1e-3,1e-2,1e-1,1.0],[0.1,0.5,0.9])]
SVR_GRID = [{"C":c,"gamma":g,"epsilon":e} for c,g,e in itertools.product([0.3,1.0,3.0,10.0],["scale",0.1,0.3],[0.05,0.2])]
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=ConstantInputWarning)


def stable_seed(base,*parts):
    h=hashlib.sha256("|".join(map(str,(base,)+parts)).encode()).digest()
    return int.from_bytes(h[:4],"little")

def env_info():
    return {"python":sys.version.split()[0],"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__}

def bval(x):
    if isinstance(x,(bool,np.bool_)): return bool(x)
    if pd.isna(x): return False
    return str(x).strip().lower() in {"true","1","yes","y","t"}

def safe_corr(fn,a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<2 or np.std(a)==0 or np.std(b)==0: return np.nan
    v=fn(a,b).statistic
    return float(v) if np.isfinite(v) else np.nan

def metrics(y,p,b=None):
    y=np.asarray(y,float); p=np.asarray(p,float); ae=np.abs(p-y); err=p-y
    out={"n":len(y),"mape":float(np.mean(ae/y)),"mdape":float(np.median(ae/y)),"mae":float(np.mean(ae)),"rmse":float(np.sqrt(np.mean(err**2))),"spearman":safe_corr(spearmanr,y,p),"pearson":safe_corr(pearsonr,y,p)}
    sst=float(np.sum((y-y.mean())**2)); out["r2"]=np.nan if sst==0 else float(1-np.sum(err**2)/sst)
    if b is not None:
        b=np.asarray(b,float); bae=np.abs(b-y); bmae=float(bae.mean()); bmape=float(np.mean(bae/y))
        out.update({"baseline_mae":bmae,"baseline_mape":bmape,"mae_ratio_to_baseline":np.nan if bmae==0 else out["mae"]/bmae,"mape_ratio_to_baseline":np.nan if bmape==0 else out["mape"]/bmape})
        out["mae_skill_vs_baseline"]=np.nan if bmae==0 else 1-out["mae"]/bmae
    return out

def nzmean(a):
    z=np.where(a!=0,a,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(z,axis=1)

def paper_conditions(a0):
    if a0.shape[1] < 73: raise RuntimeError(f"Paper array lacks condition metadata: {a0.shape}")
    return np.c_[a0[:,56], nzmean(a0[:,[58,60,62,64]]), nzmean(a0[:,[66,68,70,72]])]

def paper28(a0,a50):
    x0=a0[:,:14].astype(float); x50=a50[:,:14].astype(float)
    return np.c_[x50,np.abs(x50-x0)]

def load_paper_one(root,pop,lifetime_min):
    if pop in PUBLIC:
        stem=PAPER_STEMS[pop]; p0=root/f"data_{stem}_efc0.npy"; p50=root/f"data_{stem}_efc50.npy"
    else:
        p0=root/"test_data_efc0_37groups.npy"; p50=root/"test_data_efc50_37groups.npy"
    a0=np.asarray(np.load(p0),float); a50=np.asarray(np.load(p50),float)
    if a0.shape[0]!=a50.shape[0] or a0.shape[1]<75: raise RuntimeError(f"Bad paper arrays for {pop}: {a0.shape}, {a50.shape}")
    y=a0[:,74]; x=paper28(a0,a50); c=paper_conditions(a0)
    if pop=="POUCH" and a0.shape[1]>=77:
        ids=[f"paper_POUCH_g{int(g)}_c{int(ci)}_row{i}" for i,(g,ci) in enumerate(zip(a0[:,75],a0[:,76]))]
    else: ids=[f"paper_{pop}_{i}" for i in range(len(y))]
    finite_y=np.isfinite(y); life=finite_y&(y>=lifetime_min); finite_x=np.isfinite(x).all(1); finite_c=np.isfinite(c).all(1); keep=life&finite_x&finite_c
    rows=[]
    for i in np.where(keep)[0]:
        r={"representation":"Paper_SBI","population":pop,"cell_id":ids[i],"lifetime_efc":float(y[i])}
        r.update({f"x{j}":float(x[i,j]) for j in range(28)})
        r.update(dict(zip(COND_COLS,map(float,c[i])))); rows.append(r)
    audit={"cohort":"all_valid","representation":"Paper_SBI","population":pop,"n_raw_cells":len(y),"n_lifetime_ge_min":int(life.sum()),"n_complete_28d":int(finite_x.sum()),"n_complete_conditions":int(finite_c.sum()),"n_final_cells":int(keep.sum())}
    return pd.DataFrame(rows),audit

def load_paper(root,pops,lifetime_min):
    fs=[]; aa=[]
    for p in pops:
        f,a=load_paper_one(root,p,lifetime_min); fs.append(f); aa.append(a)
    return pd.concat(fs,ignore_index=True),pd.DataFrame(aa)

def map_pop(c):
    c=str(c)
    if c in PUBLIC:return c
    if c in OUR_POUCH:return "POUCH"
    return None

def load_ours(path,name,pops,lifetime_min):
    df=pd.read_csv(path); req=["cell_id","chemistry","curve_type","cycle_life_efc","temperature_C","charge_c_rate","discharge_c_rate"]+OUR_FEATURES
    miss=[c for c in req if c not in df.columns]
    if miss: raise RuntimeError(f"{name}: missing {miss}")
    df=df.copy(); df["population"]=df["chemistry"].map(map_pop); df=df[df.population.isin(pops)]
    rows=[]; audits=[]
    for pop in pops:
        cur=df[df.population==pop]; nraw=cur.cell_id.nunique(); nb=nu=nl=nx=nc=0
        for cid,g in cur.groupby("cell_id",sort=False):
            ct=g.curve_type.astype(str).str.lower(); g0=g[ct=="efc0"]; g50=g[ct=="efc50"]
            if len(g0)!=1 or len(g50)!=1: continue
            nb+=1; r0=g0.iloc[0]; r50=g50.iloc[0]
            if "cycle_life_censored" in g.columns and bval(r0["cycle_life_censored"]): continue
            nu+=1
            try:y=float(r0.cycle_life_efc)
            except:continue
            if not np.isfinite(y) or y<lifetime_min:continue
            nl+=1
            x0=r0[OUR_FEATURES].to_numpy(float); x50=r50[OUR_FEATURES].to_numpy(float); x=np.r_[x50,np.abs(x50-x0)]
            if not np.isfinite(x).all():continue
            nx+=1
            c=np.array([r0.temperature_C,r0.charge_c_rate,r0.discharge_c_rate],float)
            if not np.isfinite(c).all():continue
            nc+=1
            r={"representation":name,"population":pop,"cell_id":str(cid),"original_chemistry_label":str(r0.chemistry),"lifetime_efc":y}
            r.update({f"x{j}":float(x[j]) for j in range(28)}); r.update(dict(zip(COND_COLS,map(float,c)))); rows.append(r)
        audits.append({"cohort":"all_valid","representation":name,"population":pop,"n_raw_cells":nraw,"n_has_both_efcs":nb,"n_uncensored":nu,"n_lifetime_ge_min":nl,"n_complete_28d":nx,"n_complete_conditions":nc,"n_final_cells":nc})
    return pd.DataFrame(rows),pd.DataFrame(audits)

def paired(mlp,nsf):
    keys=["population","cell_id"]
    m=mlp[keys+["lifetime_efc"]].merge(nsf[keys+["lifetime_efc"]],on=keys,suffixes=("_m","_n"))
    ok=np.isclose(m.lifetime_efc_m,m.lifetime_efc_n,rtol=0,atol=1e-9); good=set(map(tuple,m.loc[ok,keys].itertuples(index=False,name=None)))
    def f(d): return d[[tuple(v) in good for v in d[keys].itertuples(index=False,name=None)]].copy().reset_index(drop=True)
    return f(mlp),f(nsf),int((~ok).sum())

def grid(model): return RIDGE_GRID if model=="Ridge" else EN_GRID if model=="ElasticNet" else SVR_GRID

def make_model(model,hp):
    if model=="Ridge": return Ridge(alpha=float(hp["alpha"]))
    if model=="ElasticNet": return ElasticNet(alpha=float(hp["alpha"]),l1_ratio=float(hp["l1_ratio"]),max_iter=100000,tol=1e-6,random_state=0)
    return SVR(kernel="rbf",C=float(hp["C"]),gamma=hp["gamma"],epsilon=float(hp["epsilon"]))

def tr_y(y,mode): return np.log(y) if mode=="log" else y

def inv_y(y,mode): return np.exp(y) if mode=="log" else y

def fitpred(Xtr,ytr,Xte,model,hp,target):
    xs=StandardScaler(); A=xs.fit_transform(Xtr); B=xs.transform(Xte)
    ym=tr_y(np.asarray(ytr,float),target); ys=StandardScaler(); z=ys.fit_transform(ym[:,None]).ravel()
    m=make_model(model,hp); m.fit(A,z); p=ys.inverse_transform(np.asarray(m.predict(B))[:,None]).ravel(); return np.maximum(inv_y(p,target),1e-9)

def tune(X,y,model,target,seed):
    n=len(y); k=min(5,n)
    if k<2:return grid(model)[0],np.nan
    splits=list(KFold(k,shuffle=True,random_state=seed).split(X)); best=None; bs=np.inf
    for hp in grid(model):
        p=np.empty(n); good=True
        for tr,va in splits:
            try:p[va]=fitpred(X[tr],y[tr],X[va],model,hp,target)
            except Exception:good=False;break
        if good and np.isfinite(p).all():
            s=float(np.mean(np.abs(p-y)))
            if s<bs:best=dict(hp);bs=s
    if best is None: raise RuntimeError(f"No HP for {model}")
    return best,bs

def nested(X,y,pop,model,target,base_seed):
    n=len(y); p=np.empty(n); b=np.empty(n); h=[]
    for oi,(tr,te) in enumerate(LeaveOneOut().split(X)):
        seed=stable_seed(base_seed,pop,model,target,"outer",oi); hp,imae=tune(X[tr],y[tr],model,target,seed)
        p[te]=fitpred(X[tr],y[tr],X[te],model,hp,target); b[te]=y[tr].mean()
        h.append({"outer_test_index":int(te[0]),"inner_split_seed":seed,"hyperparameters":json.dumps(hp,sort_keys=True),"inner_cv_mae":imae})
    return p,b,h

def fixed_loocv(X,y,model,hp,target):
    p=np.empty(len(y)); b=np.empty(len(y))
    for tr,te in LeaveOneOut().split(X): p[te]=fitpred(X[tr],y[tr],X[te],model,hp,target); b[te]=y[tr].mean()
    return p,b

def run_one(df,cohort,rep,pop,variant,model,target,nperm,seed,min_macro):
    cur=df[df.population==pop].sort_values("cell_id").reset_index(drop=True); cols=VARIANTS[variant]
    X=cur[cols].to_numpy(float); y=cur.lifetime_efc.to_numpy(float)
    npred,bpred,h=nested(X,y,pop,model,target,seed); nm=metrics(y,npred,bpred)
    fseed=stable_seed(seed,pop,model,target,"full"); hp,icv=tune(X,y,model,target,fseed); fp,fb=fixed_loocv(X,y,model,hp,target); fm=metrics(y,fp,fb)
    trainp=fitpred(X,y,X,model,hp,target); tm=metrics(y,trainp,np.full(len(y),y.mean()))
    rng=np.random.default_rng(stable_seed(seed,pop,model,target,variant,"perm")); pr=[]
    for j in range(nperm):
        yp=rng.permutation(y); pp,pb=fixed_loocv(X,yp,model,hp,target); mm=metrics(yp,pp,pb); pr.append({"permutation":j,"mae_ratio_to_baseline":mm["mae_ratio_to_baseline"],"mape":mm["mape"],"spearman":mm["spearman"]})
    pdf=pd.DataFrame(pr)
    pval=np.nan if not len(pdf) else (1+(pdf.mae_ratio_to_baseline<=fm["mae_ratio_to_baseline"]).sum())/(len(pdf)+1)
    summary={"cohort":cohort,"representation":rep,"population":pop,"feature_variant":variant,"n_input_features":len(cols),"model":model,"target_mode":target,"eligible_for_headline_macro":int(len(cur)>=min_macro),**{f"nested_{k}":v for k,v in nm.items()},**{f"fixed_{k}":v for k,v in fm.items()},**{f"train_fit_{k}":v for k,v in tm.items()},"fixed_hyperparameters":json.dumps(hp,sort_keys=True),"fixed_inner_cv_mae":icv,"perm_p_mae_ratio_lower_is_better":pval}
    preds=pd.DataFrame({"cohort":cohort,"representation":rep,"population":pop,"feature_variant":variant,"model":model,"target_mode":target,"cell_id":cur.cell_id,"true_lifetime_efc":y,"nested_prediction_efc":npred,"baseline_prediction_efc":bpred,"fixed_hp_loocv_prediction_efc":fp,"train_fit_prediction_efc":trainp})
    hpdf=pd.DataFrame(h); hpdf.insert(0,"target_mode",target); hpdf.insert(0,"model",model); hpdf.insert(0,"feature_variant",variant); hpdf.insert(0,"population",pop); hpdf.insert(0,"representation",rep); hpdf.insert(0,"cohort",cohort)
    if len(pdf):
        for k,v in reversed([("cohort",cohort),("representation",rep),("population",pop),("feature_variant",variant),("model",model),("target_mode",target)]): pdf.insert(0,k,v)
    return summary,preds,hpdf,pdf

def macro(summary):
    rows=[]; keys=["cohort","representation","feature_variant","model","target_mode"]
    for vals,g in summary.groupby(keys,sort=False):
        e=g[g.eligible_for_headline_macro==1]
        if not len(e):continue
        r=dict(zip(keys,vals)); r.update({"n_eligible_populations":len(e),"n_eligible_cells_total":int(e.nested_n.sum()),"macro_nested_mape":float(e.nested_mape.mean()),"macro_nested_mae_ratio_to_baseline":float(e.nested_mae_ratio_to_baseline.mean()),"macro_nested_spearman":float(e.nested_spearman.mean(skipna=True)),"populations_beating_mean_baseline":int((e.nested_mae_ratio_to_baseline<1).sum()),"populations_perm_p_le_0p05":int((e.perm_p_mae_ratio_lower_is_better<=.05).sum())}); rows.append(r)
    return pd.DataFrame(rows)

def parse():
    a=argparse.ArgumentParser(); a.add_argument("--paper-dir",type=Path,required=True); a.add_argument("--mlp",type=Path,required=True); a.add_argument("--nsf",type=Path,required=True); a.add_argument("--out-dir",type=Path,default=Path("representation_information_benchmark_v4_conditions")); a.add_argument("--populations",nargs="+",default=ALL_POPS,choices=ALL_POPS); a.add_argument("--variants",nargs="+",default=list(VARIANTS),choices=list(VARIANTS)); a.add_argument("--models",nargs="+",default=["Ridge","ElasticNet","RBF_SVR"],choices=["Ridge","ElasticNet","RBF_SVR"]); a.add_argument("--targets",nargs="+",default=["raw"],choices=["raw","log"]); a.add_argument("--lifetime-min",type=float,default=70); a.add_argument("--min-cells-linear",type=int,default=5); a.add_argument("--min-cells-svr",type=int,default=15); a.add_argument("--min-cells-macro",type=int,default=10); a.add_argument("--n-permutations",type=int,default=200); a.add_argument("--seed",type=int,default=0); return a.parse_args()

def main():
    a=parse(); a.out_dir.mkdir(parents=True,exist_ok=True); print("Environment",env_info())
    paper,pa=load_paper(a.paper_dir,a.populations,a.lifetime_min); mlp,ma=load_ours(a.mlp,"MLP3",a.populations,a.lifetime_min); nsf,na=load_ours(a.nsf,"NSF3",a.populations,a.lifetime_min); mp,npair,conf=paired(mlp,nsf)
    audit=pd.concat([pa,ma,na],ignore_index=True,sort=False); datasets=[("all_valid","Paper_SBI",paper),("all_valid","MLP3",mlp),("all_valid","NSF3",nsf),("paired_mlp_nsf","MLP3",mp),("paired_mlp_nsf","NSF3",npair)]
    S=[]; P=[]; H=[]; D=[]
    for cohort,rep,df in datasets:
        for pop in a.populations:
            n=int((df.population==pop).sum())
            for variant in a.variants:
                for target in a.targets:
                    for model in a.models:
                        minc=a.min_cells_svr if model=="RBF_SVR" else a.min_cells_linear
                        if n<minc: continue
                        print(f"RUN A {cohort} {rep} {pop} {variant} {model} n={n}",flush=True)
                        s,p,h,d=run_one(df,cohort,rep,pop,variant,model,target,a.n_permutations,a.seed,a.min_cells_macro); S.append(s); P.append(p); H.append(h); D.append(d)
                        print(f"  MAPE={100*s['nested_mape']:.2f}% MAE/base={s['nested_mae_ratio_to_baseline']:.3f}",flush=True)
    sdf=pd.DataFrame(S); pdf=pd.concat(P,ignore_index=True) if P else pd.DataFrame(); hdf=pd.concat(H,ignore_index=True) if H else pd.DataFrame(); ddf=pd.concat(D,ignore_index=True) if D else pd.DataFrame(); mdf=macro(sdf) if len(sdf) else pd.DataFrame()
    prefix="representation_benchmark_v4_conditions"; sdf.to_csv(a.out_dir/f"{prefix}_summary.csv",index=False); mdf.to_csv(a.out_dir/f"{prefix}_macro_summary.csv",index=False); pdf.to_csv(a.out_dir/f"{prefix}_predictions.csv",index=False); hdf.to_csv(a.out_dir/f"{prefix}_hyperparameters.csv",index=False); ddf.to_csv(a.out_dir/f"{prefix}_permutation_draws.csv",index=False); audit.to_csv(a.out_dir/f"{prefix}_data_audit.csv",index=False)
    meta={"test":"A","description":"Within-population LOOCV with condition-only, physical-only, and physical+condition inputs","feature_variants":{k:v for k,v in VARIANTS.items()},"paper_condition_definition":{"temperature":"column 56","charge":"mean non-zero columns 58,60,62,64","discharge":"mean non-zero columns 66,68,70,72","rounding":"none"},"our_condition_definition":["temperature_C","charge_c_rate","discharge_c_rate"],"identical_cells_across_variants":True,"identical_split_seed_independent_of_variant":True,"paired_lifetime_conflicts":conf,"settings":vars(a).copy()}; meta["settings"]={k:str(v) if isinstance(v,Path) else v for k,v in meta["settings"].items()}; (a.out_dir/f"{prefix}_run_summary.json").write_text(json.dumps(meta,indent=2))
    print("\nMACRO\n",mdf.to_string(index=False),flush=True)

if __name__=="__main__": main()
