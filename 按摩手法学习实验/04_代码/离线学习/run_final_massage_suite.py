#!/usr/bin/env python3
"""Close the offline massage experiments on the approved curated recordings."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import run_curated_forecast as curated
import run_cycle_alignment as cycle
import run_cycle_sync as sync
import run_load_normalization as norm
import run_multichannel_pilot as pilot
import run_unified_retune_v1 as legacy_suite
from recompute_unified_metrics import curve_metrics

ARCHIVE = pilot.OLD_BUNDLE / "reference"
GRID = np.linspace(0, 1, 201)
TRAINING_SCALE_N = 10.
METHODS = ("phase_mean", *legacy_suite.METHODS)
METRICS = ("rmse_N", "rmse_fraction", "central_r", "f1")
LEGACY_EXPECTED = {"gmr_bpnn_dmp":2.018, "gmr_kmp":2.007,
                   "fsr_dmp_two_module":1.845, "fsr_kmp_two_module":1.562}
RECOGNIZED = {
    "多手法离线基线_v1":"留一复现_汇总.csv",
    "多手法周期对齐_v1":"配对留一_汇总.csv",
    "多手法后续力预测_v1":"结果汇总.csv",
    "整理版全量预测_v1":"整理版_结果汇总.csv",
    "整理版周期同步_v1":"同步留一_汇总.csv",
    "基础力归一化_v1":"基础力归一化_留一汇总.csv",
}


@dataclass
class Fold:
    group: str
    domain: str
    held: str
    training: np.ndarray
    testing: list
    training_groups: tuple


def parameters():
    with (ARCHIVE/"selected_parameters.json").open(encoding="utf-8-sig") as f:
        return {key:row["parameters"] for key,row in json.load(f).items()}


def archived_replay():
    with np.load(ARCHIVE/"data/alignment_test.npz",allow_pickle=False) as data, \
         np.load(ARCHIVE/"models/frozen_predictions.npz",allow_pickle=False) as model:
        assert np.array_equal(data["t"],model["t"])
        rows=[]
        for method,expected in LEGACY_EXPECTED.items():
            scores=[curve_metrics(model[method],curve,data["t"])[0] for curve in data["aligned"]]
            values=[np.mean([s[k] for s in scores]) for k in ("rmse_N","central_r","f1")]
            assert abs(values[0]-expected)<.00051,(method,values)
            rows.append([method,len(scores),*values])
    return rows


def train_models(curves,params,include_dmp=True):
    guide=legacy_suite.previous
    models, wave, core=legacy_suite.models,legacy_suite.wave,pilot.model
    output={"phase_mean":(curves.mean(axis=0),True,True)}
    kmp=params["gmr_kmp"]
    scalar={k:guide.fit_reference(core,curves,GRID,k,2000)[:2]
            for k in {p["components"] for p in (kmp,params["gmr_bpnn_dmp"])}}
    mean,state=scalar[kmp["components"]]
    result,_=legacy_suite.legacy.fit_kmp(GRID,mean,np.asarray(state["gmr_variance"]),GRID,
                                         kmp["length_scale"],kmp["lambda"])
    output["gmr_kmp"]=(result,state["converged"],True)
    p=params["fsr_kmp_two_module"]
    k=p["components"]
    joint={j:guide.joint_reference(core,curves,GRID,j)[:4]
           for j in {k,params["fsr_dmp_two_module"]["components"]}}
    mean,cov,q,state=joint[k]
    initial,slope,_=wave.fit_derivative_kmp(GRID,mean,cov,q,p["length_scale"],
                                             p["lambda"],p["derivative_weight"])
    result,_,fit=legacy_suite.KernelOutputFitter(curves,GRID).fit(initial,slope,p["length_scale"],p["ridge"])
    output["fsr_kmp_two_module"]=(result,state["converged"],fit["success"])
    if include_dmp:
        b=params["gmr_bpnn_dmp"]
        mean,state=scalar[b["components"]]
        response,homogeneous=models.dmp_operators(GRID)
        seeds=(legacy_suite.legacy.SEED,legacy_suite.legacy.SEED+3)
        for seed in seeds:
            result,bp=models.fit_bpnn_dmp(mean,GRID,response,homogeneous,seed=seed,hidden=b["hidden"])
            if bp["chosen_success"]:
                break
        output["gmr_bpnn_dmp"]=(result,state["converged"],bp["chosen_success"])
        d=params["fsr_dmp_two_module"]
        mean,_,q,state=joint[d["components"]]
        for seed in seeds:
            try:
                initializer=legacy_suite.dmp.initialize(mean[:,0],mean[:,1]/q,GRID,hidden=d["hidden"],
                                                           seed=seed)
            except RuntimeError as err:
                if str(err)!="No converged BPNN forcing initializer":
                    raise
                continue
            result,_,bp=legacy_suite.fit_dmp_output(initializer,curves,GRID,d["ridge"])
            output["fsr_dmp_two_module"]=(result,state["converged"],bp["success"])
            if bp["success"]:
                break
        output.setdefault("fsr_dmp_two_module",(None,state["converged"],False))
    assert all(v[0] is None or v[0].shape==GRID.shape and np.isfinite(v[0]).all() for v in output.values())
    return output


def score_curve(pred_unit,target_N,base):
    pred=pred_unit/TRAINING_SCALE_N*base
    score=curve_metrics(pred,target_N,GRID)[0]
    return (score["rmse_N"],score["rmse_N"]/base,score["central_r"],score["f1"])


def fold_job(job):
    fold,params=job
    pred=train_models(fold.training,params)
    rows=[]
    for label,seg,target,base in fold.testing:
        for method,(fit,gmm_good,optim_good) in pred.items():
            rows.append([fold.group,fold.domain,fold.held,label,seg,method,base,
                         bool(gmm_good),bool(optim_good),*(score_curve(fit,target,base) if fit is not None else (np.nan,)*4)])
    return rows


def grouped_training(items, get):
    group={}
    for held, label, value in items:
        group.setdefault(held,{}).setdefault(label,[]).append(get(value))
    return np.stack([np.mean([np.mean(v,axis=0) for v in one.values()],axis=0)
                     for one in group.values()])


def action_base(a,group):
    return norm.baseline(a,group)[0]


def prepare_full(group,actions,bases):
    raw={}
    for a in actions:
        ref,_,_,_=pilot.full_reference([a])
        raw[a.label]=ref[:,0]
    observed=[(curated.RELATED.get(a.label,a.label),a.label,raw[a.label]) for a in actions]
    held_out=sorted({x[0] for x in observed})
    jobs=[]
    for h in held_out:
        train=[(g,label,v/bases[label]*TRAINING_SCALE_N) for g,label,v in observed if g!=h]
        test=[(label,0,v,bases[label]) for g,label,v in observed if g==h]
        jobs.append(Fold(group,"curated_whole",h,grouped_training(train,lambda v:v),test,
                         tuple(g for g in held_out if g!=h)))
    return jobs,observed


def make_curve(item,mapping):
    return np.interp(np.interp(GRID,sync.PHASE,mapping),sync.PHASE,item.values[:,0])


def prepare_cycles(group,items,bases):
    jobs=[]
    held_out=sorted({m.holdout for m in items})
    for held in held_out:
        tr=[m for m in items if m.holdout!=held]
        te=[m for m in items if m.holdout==held]
        info=norm.phase_fit(tr,group)
        train=[(m.holdout,m.label,make_curve(m,norm.phase_map(m,info))/bases[m.label]*TRAINING_SCALE_N)
               for m in tr]
        test=[(m.label,m.number,make_curve(m,norm.phase_map(m,info)),bases[m.label]) for m in te]
        jobs.append(Fold(group,"curated_cycle" if group!="S" else "curated_stroke",held,
                         grouped_training(train,lambda v:v),test,tuple(g for g in held_out if g!=held)))
    return jobs


def metric_stats(values):
    rows=np.asarray(values,dtype=float)
    results=[]
    for c in rows.T:
        c=c[np.isfinite(c)]
        results.extend([float(np.mean(c)) if len(c) else None,
                        float(np.std(c,ddof=1)) if len(c)>1 else None,len(c)])
    return results


def flatten_summary(rows):
    by_fold=defaultdict(lambda:defaultdict(list))
    for group,domain,held,label,number,method,_,gmm,opt,*stats in rows:
        by_fold[group,domain,method,held][label].append(stats)
    per_method=defaultdict(list)
    for (group,domain,method,held),actions in by_fold.items():
        widths=np.array([metric_stats(v)[::3] for v in actions.values()],dtype=float)
        # A peak metric can legitimately be undefined on eventless short segments.
        value=[np.mean(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan for col in widths.T]
        per_method[group,domain,method].append(value)
    return [[*key,len(values),*metric_stats(values)] for key,values in sorted(per_method.items())]


def known_covariate_amplitude(items):
    return norm.lateral_scales(items)


def cross_levels(group,items,bases):
    group_bases=defaultdict(dict)
    for m in items:
        group_bases[m.holdout][m.label]=bases[m.label]
    ranked=sorted(group_bases,key=lambda k:(np.median(list(group_bases[k].values())),k))
    parts=(ranked[:len(ranked)//2],ranked[len(ranked)//2:])
    details=[]
    for i,scenario in enumerate(("train_low_test_high","train_high_test_low")):
        train=[m for m in items if m.holdout in parts[i]]
        test=[m for m in items if m.holdout in parts[1-i]]
        phases=norm.phase_fit(train,group)
        mapping={(m.label,m.number):norm.phase_map(m,phases) for m in items}
        templates={k:sync.average(train,lambda m:cycle.interp(sync.PHASE,
                   norm.encode(m.values,bases[m.label],k),mapping[m.label,m.number])) for k in norm.METHODS}
        for m in test:
            inv=np.interp(sync.PHASE,mapping[m.label,m.number],sync.PHASE)
            for method,ref in templates.items():
                target=norm.decode(cycle.interp(sync.PHASE,ref,inv),bases[m.label],method)
                result=norm.error_stats(target,m.values,bases[m.label])
                details.append([group,scenario,m.holdout,m.label,m.number,method,
                                bases[m.label]," ".join(parts[i]),*result])
    return details


def all_measured(segment):
    t=segment.input_time
    a=max(0,int(np.searchsorted(t,segment.start,side="right"))-1)
    b=min(len(t)-1,int(np.searchsorted(t,segment.end,side="left")))
    return not segment.fitted[a:b+1].any()


def augmentation(group,items,bases):
    clean=[m for m in items if all_measured(m)]
    groups=sorted({m.holdout for m in clean})
    rows,folds=[],[]
    for held in groups:
        real_train=[m for m in clean if m.holdout!=held]
        augmented_train=[m for m in items if m.holdout!=held]
        test=[m for m in clean if m.holdout==held]
        info=norm.phase_fit(real_train,group)
        maps={(m.label,m.number):norm.phase_map(m,info) for m in items}
        methods={"measured_only":real_train,"curated_augmented":augmented_train}
        for method,train in methods.items():
            template=sync.average(train,lambda m:cycle.interp(
                sync.PHASE,norm.encode(m.values,bases[m.label],"relative_to_base"),maps[m.label,m.number]))
            folds.append([group,held,method,len(train),len(test),
                          " ".join(sorted({m.holdout for m in train}))])
            for m in test:
                inv=np.interp(sync.PHASE,maps[m.label,m.number],sync.PHASE)
                target=norm.decode(cycle.interp(sync.PHASE,template,inv),bases[m.label],"relative_to_base")
                score=sync.compute_scores(target,m.values)
                rows.append([group,held,m.label,m.number,method,*score])
    return rows,folds


def summary_repeated(rows, scenario):
    folds=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if scenario=="levels":
            group,load_split,held,label,_,method,_,_,*scores=row
            key=(group,load_split,method)
        else:
            group,held,label,_,method,*scores=row
            key=(group,method)
        folds[key,held][label].append(scores)
    by_method=defaultdict(list)
    for (key,_), actions in folds.items():
        by_method[key].append(np.mean([np.mean(v,axis=0) for v in actions.values()],axis=0))
    return [[*key,len(v),*metric_stats(v)] for key,v in sorted(by_method.items())]


def recorded_inputs(source):
    hashes={f"{g}_多通道动作.csv":sha256((source/f"{g}_多通道动作.csv").read_bytes()).hexdigest()
            for g in pilot.GROUPS}
    prior=[]
    for name,file in RECOGNIZED.items():
        run = pilot.ROOT / "03_实验" / "02_离线学习" / "复现证据" / name
        conf=json.loads((run/"config.json").read_text(encoding="utf-8"))
        found={Path(k).name:v for k,v in conf["inputs_sha256"].items()}
        assert found==hashes,(name,found)
        prior.append([name,file,sha256((run/file).read_bytes()).hexdigest()])
    return hashes,prior


def design(source):
    jobs,lvl,add,add_folds,counts=[],[],[],[],[]
    for group in pilot.GROUPS:
        path=source/f"{group}_多通道动作.csv"
        actions=pilot.read_actions(path)
        assert len(actions)==10
        bases={a.label:action_base(a,group) for a in actions}
        items,audit=sync.extract(group,path)
        assert set(bases)=={m.label for m in items}
        whole,_=prepare_full(group,actions,bases)
        jobs.extend(whole+prepare_cycles(group,items,bases))
        lvl.extend(cross_levels(group,items,bases))
        measured_bases={a.label:float(np.median(a.force[(a.phase=="loaded") & ~a.fitted[:,0],0]))
                        for a in actions}
        assert all(np.isfinite(v) and v>=2 for v in measured_bases.values())
        added,folds=augmentation(group,items,measured_bases)
        add.extend(added)
        add_folds.extend(folds)
        counts.append([group,len(actions),len({m.holdout for m in items}),len(items),
                       sum(all_measured(m) for m in items),min(bases.values()),max(bases.values())])
    return jobs,lvl,add,add_folds,counts


def metric_header(metrics):
    return [f"{m}_{f}" for m in metrics for f in ("mean","sd","finite_groups")]


def save_early(stage,source,computed):
    jobs,levels,added,add_folds,counts=computed
    write=lambda name,fields,rows:pilot.write_csv(stage/name,fields,rows)
    write("旧点筋_冻结结果重算.csv",["method","n_test","rmse_N","central_r","f1"],archived_replay())
    write("样本与周期数.csv",["group","curated_actions","holdout_groups","cycles_or_strokes","measured_cycles_or_strokes",
                             "min_base_N","max_base_N"],counts)
    write("跨基础力_逐周期.csv",["group","scenario","held_out_group","action","cycle","method","given_base_N",
                              "train_groups",*norm.METRICS],levels)
    write("跨基础力_汇总.csv",["group","scenario","method","n_groups",*metric_header(norm.METRICS)],
          summary_repeated(levels,"levels"))
    write("拟合补全消融_逐周期.csv",["group","held_out_group","action","cycle","method",*sync.METRICS],added)
    write("拟合补全消融_汇总.csv",["group","method","n_groups",*metric_header(sync.METRICS)],
          summary_repeated(added,"augment"))
    write("拟合补全消融_留出组.csv",["group","held_out_group","method","train_cycles_or_strokes","test_measured_cycles",
                                  "train_groups"],add_folds)
    write("四方法_留出组.csv",["group","domain","held_out_group","train_groups","targets"],
          ([j.group,j.domain,j.held," ".join(j.training_groups),len(j.testing)] for j in jobs))
    hashes,prior=recorded_inputs(source)
    write("已完成实验索引.csv",["run","summary_file","sha256"],prior)
    config={"scope":"offline only","primary_data":"curated processed 30 actions",
            "legacy_selection":"archived fixed parameters, no tuning on new data",
            "gmm_max_iter":2000,"seeds":[legacy_suite.legacy.SEED+i for i in range(6)],"training_optimizer_retry":"initial three legacy starts; if unsuccessful, additional three fixed starts",
            "training_force_unit_N":TRAINING_SCALE_N,"heldout_force_condition":"loaded median as known",
            "training_split":"leave related recording/template groups out; mean within training group",
            "metrics":"legacy RMSE/central_r/1 N peak-valley prominence after conversion to N",
            "normalization_transfer":"disjoint lower and higher baseline groups, both directions",
            "augmentation_ablation":"same measured test targets, same phase estimation fit only on measured training",
            "all_models":"phase mean plus archived four methods",
            "inputs_sha256":hashes,"parameters":parameters(),"known_dependencies":curated.RELATED,
            "software_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in [
                Path(__file__),Path(sync.__file__),Path(norm.__file__),Path(pilot.__file__),
                Path(legacy_suite.__file__),Path(legacy_suite.wave.__file__),Path(legacy_suite.models.__file__),
                Path(legacy_suite.dmp.__file__),Path(legacy_suite.two.__file__)]}}
    (stage/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def model_runs(stage,computed,workers):
    jobs=computed[0]
    params=parameters()
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,data in enumerate(pool.map(fold_job,[(job,params) for job in jobs],chunksize=1),1):
            rows.extend(data)
            if i%6==0:
                print(f"Compared four historical models on {i}/{len(jobs)} folds",flush=True)
    pilot.write_csv(stage/"四方法_逐条.csv",["group","domain","held_out_group","action","cycle","method",
                   "given_base_N","gmm_converged","optimizer_success",*METRICS],rows)
    summary=flatten_summary(rows)
    pilot.write_csv(stage/"四方法_汇总.csv",["group","domain","method","n_groups",*metric_header(METRICS)],summary)
    return summary,rows



def flat_contact_check(stage,jobs,rows):
    """Test whether axial in-cycle detail beats holding the supplied base steady."""
    detail=[row for row in rows if row[1]!="curated_whole" and row[5]=="phase_mean"]
    for fold in jobs:
        if fold.domain=="curated_whole":
            continue
        for action,number,target,base in fold.testing:
            score=score_curve(np.full(GRID.shape,TRAINING_SCALE_N),target,base)
            detail.append([fold.group,fold.domain,fold.held,action,number,"constant_base",base,True,True,*score])
    pilot.write_csv(stage/"恒定基础力_带压对照.csv",["group","domain","method","n_groups",*metric_header(METRICS)],
                    flatten_summary(detail))

def figure(stage,summary,lvl,aug):
    plt=pilot.model.plt
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        pilot.model.font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]="Heiti TC"
    fig,axes=plt.subplots(2,2,figsize=(11,7.6),layout="constrained")
    fig.suptitle("三种手法｜离线对照实验汇总",fontsize=17)
    labels=["相位平均","GMR–BPNN–DMP","GMR–KMP","FSR–DMP","FSR–KMP"]
    colors=["#7899AC","#666B8C","#275572","#9A7152","#C06735"]
    pos=np.arange(3)
    for panel,which,title in ((axes[0,0],"curated_whole","整段轴向 RMSE（N）"),
                              (axes[0,1],"cycle","周期或滑推段轴向 RMSE（N）")):
        for j,(method,label,color) in enumerate(zip(METHODS,labels,colors,strict=True)):
            data=[]
            for g in pilot.GROUPS:
                row=next(r for r in summary if r[0]==g and r[2]==method and
                         r[1]==(which if which=="curated_whole" else "curated_stroke" if g=="S" else "curated_cycle"))
                data.append(row[4])
            panel.bar(pos+(j-2)*.15,data,width=.14,color=color,label=label)
        panel.set_xticks(pos,pilot.GROUPS)
        panel.set_title(title,loc="left",fontsize=11)
    axes[0,0].legend(frameon=False,fontsize=7,ncol=2)
    ax=axes[1,0]
    level=summary_repeated(lvl,"levels")
    for j,(method,label,color) in enumerate(zip(norm.METHODS,("固定牛顿","基础力＋固定扰动","相对基础力"),
                                             colors[:3],strict=True)):
        means=[np.mean([r[13] for r in level if r[0]==g and r[2]==method]) for g in pilot.GROUPS]
        ax.bar(pos+(j-1)*.24,means,width=.22,color=color,label=label)
    ax.set_xticks(pos,pilot.GROUPS)
    ax.set_title("跨基础力双向迁移｜轴向 RMSE（N）",loc="left",fontsize=11)
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1,1]
    result=summary_repeated(aug,"augment")
    for i,(method,label,color) in enumerate(zip(("measured_only","curated_augmented"),("仅实测训练","加入补全训练"),
                                              colors[:2],strict=True)):
        found=[next(r[3] for r in result if r[0]==g and r[1]==method) for g in pilot.GROUPS]
        ax.bar(pos+(i-.5)*.24,found,width=.23,color=color,label=label)
    ax.set_xticks(pos,pilot.GROUPS)
    ax.set_title("共同实测测试段｜横向起伏 RMSE（N）",loc="left",fontsize=11)
    ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(stage/"实验总览.png",dpi=155,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=pilot.PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    out=args.output.resolve()
    source=args.input.resolve()
    assert not out.exists() and args.workers>0
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".final_massage_",dir=out.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        computed=design(source)
        save_early(stage,source,computed)
        summary,rows=model_runs(stage,computed,args.workers)
        flat_contact_check(stage,computed[0],rows)
        figure(stage,summary,computed[1],computed[2])
        stage.rename(out)
    print(out)


if __name__=="__main__":
    main()
