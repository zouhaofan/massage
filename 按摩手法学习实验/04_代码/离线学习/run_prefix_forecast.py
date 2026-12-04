#!/usr/bin/env python3
"""Compare motion references when only an initial measured contact prefix is available."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import run_cycle_alignment as cycle
import run_multichannel_pilot as pilot

SETTINGS = {
    "DF": {"prefix_s": 1.65, "horizons_s": [0.85, 1.70], "anchor": 1},
    "S": {"prefix_s": 0.90, "horizons_s": [1.00, 2.00], "anchor": None},
    "R": {"prefix_s": 3.00, "horizons_s": [1.05, 2.00], "anchor": 2},
    "future_start_offset_s": 0.05,
    "target_samples": 81,
    "recent_mean_s": 0.35,
    "recent_trend_s": 0.70,
    "trend_decay_s": 0.40,
    "adaptive_period_factor": [0.78, 1.22],
    "adaptive_period_grid": 55,
    "adaptive_prior_penalty": 0.04,
    "harmonic_ridge": [0., .035, .006, .006],
    "selection_metric": "mean grouped force-vector RMSE",
    "prefix_stress_offsets_s": {"DF": [-.15, 0., .15], "S": [-.15, 0., .15], "R": [-.25, 0., .25]},
}
STATIC = ("elapsed_mean", "recent_mean", "recent_trend")
PERIODIC = ("last_cycle", "fixed_harmonic", "adaptive_harmonic")
METRICS = (*pilot.METRICS, "force_vector_rmse_N")


@dataclass(frozen=True)
class Prefix:
    label: str
    recording: str
    t: np.ndarray
    measured: np.ndarray


@dataclass(frozen=True)
class Example:
    prefix: Prefix
    truth: np.ndarray


def measured(action):
    mask = (action.phase == "loaded") & ~action.fitted.any(axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    if not len(runs):
        return None
    a,b = max(runs,key=lambda x:action.time[x[1]-1]-action.time[x[0]])
    time = action.time[a:b]
    if len(time)<25 or np.max(np.diff(time))>.10:
        return None
    q=action.orientation[a:b]
    return time-time[0],action.force[a:b].copy(),q[0].inv()*q


def resample(time,force,q,query):
    return np.column_stack([cycle.interp(time,force,query),Slerp(time,q)(query).as_rotvec(degrees=True)])


def form_example(action, technique, settings, query):
    data = measured(action)
    if data is None:
        return None, "no_jointly_measured_contact", 0.
    time,force,q=data
    cut = settings["prefix_s"]
    before=time<=cut
    after=~before
    if before.sum()<25 or after.sum()<2 or time[-1]<query[-1] or time[after][0]>query[0]:
        return None, "measured_contact_too_short", float(time[-1])
    if technique=="S":
        # Re-align S using only the prefix. This cancels the previous whole-contact yaw alignment.
        axis=force[before,1:3].mean(axis=0)
        rotate=Rotation.from_rotvec([0,0,-np.pi/2-np.arctan2(axis[1],axis[0])])
        force[:,1:3]=rotate.apply(np.column_stack([force[:,1:3],np.zeros(len(force))]))[:,:2]
        force[:,3:6]=rotate.apply(force[:,3:6])
        q=rotate*q*rotate.inv()
    prefix=Prefix(action.label,action.recording,time[before],
                  np.column_stack([force[before],q[before].as_rotvec(degrees=True)]))
    truth=resample(time[after],force[after],q[after],query)
    return Example(prefix,truth),"included",float(time[-1])


def typical_periods(actions,technique):
    values={}
    if technique=="S":
        return values
    for a in actions:
        aligned=cycle.aligned_record(a)
        if aligned is None:
            continue
        cycle.detect(aligned,cycle.SETTINGS[technique])
        if len(aligned.cycles)>=2:
            periods=[aligned.grid[b]-aligned.grid[x] for x,b in aligned.cycles]
            values.setdefault(a.recording,[]).append(float(np.median(periods)))
    return {key:float(np.mean(one)) for key,one in values.items()}


def model_inputs(training_examples,training_periods):
    assert len(training_examples)>=2
    means=np.stack([np.mean([trial.truth for trial in cases],axis=0)
                    for cases in training_examples.values()])
    return means.mean(axis=0),(float(np.median(list(training_periods.values()))) if training_periods else None)


def recent(t,v,t_stop):
    recent = t>=t[-1]-SETTINGS["recent_mean_s"]
    center=v[recent].mean(axis=0)
    active=t>=t[-1]-SETTINGS["recent_trend_s"]
    x=t[active]
    design=np.column_stack([np.ones(len(x)),x-x[-1]])
    intercept,slope=np.linalg.lstsq(design,v[active],rcond=None)[0]
    duration=SETTINGS["trend_decay_s"]
    slow=intercept+duration*(1-np.exp(-(t_stop-t[-1])/duration))[:,None]*slope
    return np.broadcast_to(center,slow.shape).copy(),slow


def harmonic_design(t,period):
    w=2*np.pi*t/period
    return np.column_stack([np.ones(len(t)),t,np.sin(w),np.cos(w)])


def fit_harmonic(past,values,period,query):
    basis=harmonic_design(past,period)
    scale=max(.80,1.30*period)
    weights=np.exp(np.clip(past/scale,-5,0))
    ridge=np.diag(SETTINGS["harmonic_ridge"])
    lhs=(basis.T*weights)@basis/weights.sum()+ridge
    rhs=(basis.T*weights)@values/weights.sum()
    coeff=np.linalg.solve(lhs,rhs)
    forecast=harmonic_design(query,period)
    tau=SETTINGS["trend_decay_s"]
    forecast[:,1]=tau*(1-np.exp(-query/tau))
    return forecast@coeff


def adaptive_period(past,signal,prior):
    lo,hi=SETTINGS["adaptive_period_factor"]
    cut=past>=-2.50*prior
    x=past[cut]
    y=signal[cut]
    centered=max(1e-8,np.var(y))
    options=np.linspace(lo*prior,hi*prior,SETTINGS["adaptive_period_grid"])
    loss=[]
    for period in options:
        b=harmonic_design(x,period)
        coeff=np.linalg.lstsq(b,y,rcond=None)[0]
        penalty=SETTINGS["adaptive_prior_penalty"]*((period/prior-1)/.22)**2
        loss.append(np.mean((b@coeff-y)**2)/centered+penalty)
    return float(options[np.argmin(loss)])


def predict(trial, query, settings, average, period):
    # This function accepts only the prefix. Suffix measurements and sample count are unavailable.
    center,slow=recent(trial.t,trial.measured,query)
    results={"elapsed_mean":average,"recent_mean":center,"recent_trend":slow}
    if settings["anchor"] is None:
        return results,None
    if period is None:
        raise ValueError("No period from independent training recordings")
    past=trial.t-trial.t[-1]
    future=query-trial.t[-1]
    repeat=-period+np.mod(future,period)
    results["last_cycle"]=cycle.interp(past,trial.measured,repeat)
    results["fixed_harmonic"]=fit_harmonic(past,trial.measured,period,future)
    adapted=adaptive_period(past,trial.measured[:,settings["anchor"]],period)
    results["adaptive_harmonic"]=fit_harmonic(past,trial.measured,adapted,future)
    return results,adapted


def scores(pred,truth):
    axial,lateral,torque,attitude=pilot.score(pred,truth)
    return axial,lateral,torque,attitude,float(np.hypot(axial,lateral))


def evaluate_group(test, train, period_train, query, settings):
    average,period=model_inputs(train,period_train)
    score_rows=[]
    all_waves=[]
    for trial in test:
        predictions,adapted=predict(trial.prefix,query,settings,average,period)
        evaluated={key:scores(pred,trial.truth) for key,pred in predictions.items()}
        score_rows.append((trial.prefix.label,evaluated,adapted))
        all_waves.append((trial.prefix,trial.truth,predictions))
    mean={name:np.mean([one[1][name] for one in score_rows],axis=0) for name in score_rows[0][1]}
    return mean,score_rows,all_waves,period


def nested_choice(train,periods,query,settings):
    choices={}
    for validation in train:
        f= {key:val for key,val in train.items() if key!=validation}
        tp={key:p for key,p in periods.items() if key!=validation}
        r,_,_,_=evaluate_group(train[validation],f,tp,query,settings)
        for name,value in r.items():
            choices.setdefault(name,[]).append(value[-1])
    rank={name:float(np.mean(value)) for name,value in choices.items()}
    return min(rank,key=lambda name:(rank[name],name)),rank


def run(input_dir,out):
    summary,detail,folds,audit,example_traces=[],[],[],[],{}
    for technique in pilot.GROUPS:
        settings=SETTINGS[technique]
        actions=pilot.read_actions(input_dir/f"{technique}_多通道动作.csv")
        assert len(actions)==10
        periods=typical_periods(actions,technique)
        for index,horizon in enumerate(settings["horizons_s"]):
            trial_name="short" if index==0 else "long"
            query=settings["prefix_s"]+np.linspace(
                SETTINGS["future_start_offset_s"],horizon,SETTINGS["target_samples"])
            records={}
            for action in actions:
                example,status,duration=form_example(action,technique,settings,query)
                audit.append([technique,trial_name,action.label,action.recording,status,duration])
                if example is not None:
                    records.setdefault(action.recording,[]).append(example)
            if len(records)<5:
                raise ValueError(f"{technique}/{trial_name} has too few independent recordings")
            by_method={}
            for held,test in records.items():
                train={key:val for key,val in records.items() if key!=held}
                period_train={key:p for key,p in periods.items() if key!=held}
                # Restrict period training to the same eligible recording pool as other methods.
                period_train={key:p for key,p in period_train.items() if key in train}
                chosen,inner=nested_choice(train,period_train,query,settings)
                result,per_action,waves,period=evaluate_group(test,train,period_train,query,settings)
                folds.append([technique,trial_name,held," ".join(sorted(train)),chosen,period or "",
                              json.dumps(inner,sort_keys=True)])
                result=dict(result,nested_choice=result[chosen])
                for name,stats in result.items():
                    by_method.setdefault(name,[]).append(stats)
                for label,evaluated,adapted in per_action:
                    for name,stats in dict(evaluated,nested_choice=evaluated[chosen]).items():
                        detail.append([technique,trial_name,held,label,name,chosen if name=="nested_choice" else "",
                                      adapted or "",*stats])
                representative={"DF":"DF03","S":"S07","R":"R09"}[technique]
                for prefix,truth,pred in waves:
                    if index==0 and prefix.label==representative:
                        example_traces[technique]=(prefix,query,truth,pred,chosen)
            for name,results in by_method.items():
                r=np.asarray(results)
                assert np.isfinite(r).all()
                averages=r.mean(axis=0)
                spread=r.std(axis=0,ddof=1)
                summary.append([technique,trial_name,settings["prefix_s"],horizon,name,len(records),
                                sum(map(len,records.values())),
                                *[v for pair in zip(averages,spread,strict=True) for v in pair]])
    pilot.write_csv(out/"结果汇总.csv",["group","horizon","prefix_s","future_s","method",
              "independent_recordings","actions",*[f"{m}_{f}" for m in METRICS for f in ("mean","sd")]],summary)
    pilot.write_csv(out/"逐条预测误差.csv",["group","horizon","recording","action_id","method",
              "nested_selected_method","estimated_period_s",*METRICS],detail)
    pilot.write_csv(out/"纳入核对.csv",["group","horizon","action_id","recording","status","measured_s"],audit)
    pilot.write_csv(out/"留一划分与选法.csv",["group","horizon","held_out_recording","train_recordings",
              "selected_on_inner_folds","training_period_s","inner_force_rmse_N"],folds)
    figure(out,summary,example_traces)
    return summary



def cutoff_stress(input_dir,out):
    """Repeat the short-horizon comparison on actions eligible at every cutoff."""
    results=[]
    for group in pilot.GROUPS:
        settings=SETTINGS[group]
        actions=pilot.read_actions(input_dir/f"{group}_多通道动作.csv")
        all_periods=typical_periods(actions,group)
        cases=[]
        for offset in SETTINGS["prefix_stress_offsets_s"][group]:
            parameters=dict(settings,prefix_s=settings["prefix_s"]+offset)
            query=parameters["prefix_s"]+np.linspace(
                SETTINGS["future_start_offset_s"],settings["horizons_s"][0],SETTINGS["target_samples"])
            records={}
            for action in actions:
                example,_,_=form_example(action,group,parameters,query)
                if example is not None:
                    records[action.label]=example
            cases.append((offset,parameters,query,records))
        common=set.intersection(*(set(case[-1]) for case in cases))
        assert common
        for offset,parameters,query,records in cases:
            by_record={}
            for label,trial in records.items():
                if label in common:
                    by_record.setdefault(trial.prefix.recording,[]).append(trial)
            values={}
            for held,test in by_record.items():
                training={key:rows for key,rows in by_record.items() if key!=held}
                periods={key:value for key,value in all_periods.items() if key in training}
                estimates,_,_,_=evaluate_group(test,training,periods,query,parameters)
                for name,stats in estimates.items():
                    values.setdefault(name,[]).append(stats)
            for name,data in values.items():
                data=np.asarray(data)
                results.append([group,offset,parameters["prefix_s"],len(by_record),len(common),
                                " ".join(sorted(common)),name,
                                *[v for pair in zip(data.mean(axis=0),data.std(axis=0,ddof=1),strict=True) for v in pair]])
    pilot.write_csv(out/"前缀时刻敏感性.csv",["group","offset_s","prefix_s","independent_recordings",
            "actions","common_actions","method",*[f"{m}_{f}" for m in METRICS for f in ("mean","sd")]],results)

def figure(out,summary,examples):
    plt=pilot.model.plt
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        pilot.model.font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]="Heiti TC"
    fig,axes=plt.subplots(3,2,figsize=(11,9),layout="constrained")
    fig.suptitle("只看动作开头时，后续实测力能预测到什么程度",fontsize=16)
    names={
        "elapsed_mean":"示教均值","recent_mean":"近期均值","recent_trend":"近期趋势",
        "last_cycle":"重复上一周期","fixed_harmonic":"固定周期","adaptive_harmonic":"自适应周期",
        "nested_choice":"内层择优",
    }
    for i,group in enumerate(pilot.GROUPS):
        ax,bar=axes[i]
        prefix,q,truth,prev,chosen=examples[group]
        j={"DF":1,"S":0,"R":2}[group]
        ax.plot(prefix.t,prefix.measured[:,j],color="#8E989F",lw=1.35,label="可见前缀")
        ax.plot(q,truth[:,j],color="#242C34",lw=1.55,label="留出的实测")
        ax.plot(q,prev["elapsed_mean"][:,j],color="#4B6D87",ls="--",lw=1.25,label="示教均值")
        ax.plot(q,prev[chosen][:,j],color="#BB572B",lw=1.5,label=names[chosen])
        ax.axvline(SETTINGS[group]["prefix_s"],color="#959DA2",lw=.8,ls=":")
        ax.set_title(f"{prefix.label}｜{['轴向力','Fx','Fy'][j]}（N）",loc="left",fontsize=11)
        ax.set_xlabel("实测带压段内时间（秒）")
        ax.legend(frameon=False,fontsize=8,ncol=2)
        ordered=[r for r in summary if r[:2]==[group,"short"]]
        x=np.arange(len(ordered))
        means=[r[-2] for r in ordered]
        bar.bar(x,means,color=["#BC6942" if r[4]=="nested_choice" else "#64829A" for r in ordered])
        bar.set_xticks(x,[names[r[4]] for r in ordered],rotation=20,ha="right",fontsize=8)
        bar.set_title(f"{group}｜短时三轴力 RMSE（N）",loc="left",fontsize=11)
        for k,m in enumerate(means):
            bar.text(k,m+.025,f"{m:.2f}",ha="center",fontsize=8)
        bar.set_ylim(0,1.17*max(means))
        for panel in (ax,bar):
            panel.spines[["right","top"]].set_visible(False)
            panel.grid(axis="y",alpha=.16)
            panel.set_axisbelow(True)
    fig.savefig(out/"后续力预测对照.png",dpi=155,facecolor="white")
    plt.close(fig)


def config(input_dir,out):
    files=(Path(__file__),Path(cycle.__file__),Path(pilot.__file__))
    d={"settings":SETTINGS,"random_seed":None,
       "data":"only contiguous jointly measured contact, fitted values excluded",
       "split":"nested leave-one-recording-out, R06/R07 jointly held out",
       "truth":"raw suffix values interpolated after cut; forecasting functions take prefix only",
       "S_direction":"yaw alignment is recalculated from measured prefix only",
       "inputs_sha256":{f"{g}_多通道动作.csv":sha256((input_dir/f"{g}_多通道动作.csv").read_bytes()).hexdigest()
                                 for g in pilot.GROUPS},
       "software_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in files}}
    (out/"config.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"实验说明.txt").write_text(
        "只使用联合实测带压段。DF 看前1.65秒，S看前0.90秒，R看前3秒。"
        "各组固定两档预测时长。每个档位内，各方法预测完全相同的留出数据。"
        "较长档位排除实测不足的记录，所以两档之间的误差还受样本变化影响。\n"
        "拟合时只提供留出动作的截止前实测。整段归一化、后续峰点和后续真实时长都不作为预测输入。"
        "配对留出的两条同源 R06、R07 合计只占一份权重。S 的方向只用截止前数据估计。\n"
        "方法包括示教均值、近期均值、近期趋势、重复上一周期、固定周期谐波和自适应周期谐波。"
        "内层择优按训练记录内部的留一验证选择，使用三轴力向量RMSE。"
        "数据规模小，结果是当前实测记录的离线前缀预测对照。\n",
        encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=pilot.PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    opt=parser.parse_args()
    out=opt.output.resolve()
    source=opt.input.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".forecast_",dir=out.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        run(source,stage)
        cutoff_stress(source,stage)
        config(source,stage)
        stage.rename(out)
    print(out)


if __name__=="__main__":
    main()
