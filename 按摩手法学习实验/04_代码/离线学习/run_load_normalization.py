#!/usr/bin/env python3
"""Learn relative-force templates from curated actions and test force-scale transfer."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import run_cycle_sync as sync
import run_cycle_alignment as cycle
import run_multichannel_pilot as pilot

PREFIX_S = {"DF": .80, "S": .75, "R": 1.50}
BASE_MIN_N = 2.
METHODS = ("absolute_mean", "base_plus_delta_N", "relative_to_base")
CONDITIONS = ("given_base", "early_estimate")
CHANNELS = ("axial_ratio", "Fx_ratio", "Fy_ratio", "Mx_per_base_m", "My_per_base_m", "Mz_per_base_m",
            "rx_deg", "ry_deg", "rz_deg")
METRICS = ("axial_rmse_fraction","lateral_rmse_fraction","centered_lateral_rmse_fraction",
           "axial_rmse_N","lateral_rmse_N","centered_lateral_rmse_N")


def baseline(action,technique):
    ids=action.phase=="loaded"
    time=action.time[ids]
    load=action.force[ids,0]
    median=float(np.median(load))
    prefix=float(np.median(load[time-time[0]<=PREFIX_S[technique]]))
    if min(median,prefix)<BASE_MIN_N:
        raise ValueError(f"{action.label}: baseline is too small")
    return median,prefix


def encode(values,base,method):
    v=values.copy()
    if method=="absolute_mean":
        return v
    if method=="base_plus_delta_N":
        v[:,0]-=base
    else:
        v[:,:6]/=base
    return v


def decode(values,base,method):
    if method=="absolute_mean":
        return values
    v=values.copy()
    if method=="base_plus_delta_N":
        v[:,0]+=base
    else:
        v[:,:6]*=base
    return v


def phase_fit(items,group):
    if group=="S":
        return None
    _,trough,joint=sync.fit(items,group)
    return trough,joint,cycle.SETTINGS[group]["anchor"]


def phase_map(item,phase_info):
    if phase_info is None:
        return sync.PHASE
    return sync.warp(item,"bounded_joint",*phase_info)


def make_template(items,bases,method,maps):
    return sync.average(items,lambda item: cycle.interp(
        sync.PHASE,encode(item.values,bases[item.label][0],method),maps[item.label,item.number]))


def error_stats(predicted,observed,real_base):
    d=predicted[:,:3]-observed[:,:3]
    centered=d[:,1:3]-np.mean(d[:,1:3],axis=0)
    rmse=np.sqrt(np.mean(np.column_stack([d[:,0]**2,np.sum(d[:,1:3]**2,axis=1),
                                          np.sum(centered**2,axis=1)]),axis=0))
    return np.r_[rmse/real_base,rmse]


def score_group(group,items,bases):
    groups=sorted({m.holdout for m in items})
    results={(condition,method):[] for condition in CONDITIONS for method in METHODS}
    details,folds=[],[]
    for held in groups:
        training=[m for m in items if m.holdout!=held]
        testing=[m for m in items if m.holdout==held]
        phases=phase_fit(training,group)
        maps={(m.label,m.number):phase_map(m,phases) for m in items}
        templates={method:make_template(training,bases,method,maps) for method in METHODS}
        folds.append([group,held," ".join(sorted({m.holdout for m in training})),
                      len(testing)," ".join(sorted({m.label for m in testing}))])
        pending={k:{} for k in results}
        for item in testing:
            mapp=maps[item.label,item.number]
            relative_phase=np.interp(sync.PHASE,mapp,sync.PHASE)
            real_base,prefix=bases[item.label]
            for i,condition in enumerate(CONDITIONS):
                target_base=(real_base,prefix)[i]
                for method,template in templates.items():
                    predicted=decode(cycle.interp(sync.PHASE,template,relative_phase),target_base,method)
                    scores=error_stats(predicted,item.values,real_base)
                    assert np.isfinite(scores).all()
                    pending[condition,method].setdefault(item.label,[]).append(scores)
                    details.append([group,held,item.label,item.number,condition,method,target_base,*scores])
        for key,by_action in pending.items():
            results[key].append(np.mean([np.mean(rows,axis=0) for rows in by_action.values()],axis=0))
    summary=[]
    for (condition,method),values in results.items():
        v=np.asarray(values)
        means=v.mean(axis=0)
        sd=v.std(axis=0,ddof=1)
        summary.append([group,condition,method,len(groups),len(items),*[x for pair in zip(means,sd,strict=True) for x in pair]])
    return summary,details,folds



def lateral_shape(item):
    f=item.values[:,1:3]
    return f-f.mean(axis=0)


def lateral_scales(items):
    values={}
    for m in items:
        f=lateral_shape(m)
        values.setdefault(m.label,[]).append(np.sqrt(np.mean(np.sum(f*f,axis=1))))
    result={name:float(np.median(spans)) for name,spans in values.items()}
    if min(result.values()) < .15:
        raise ValueError("Insufficient horizontal motion to normalize")
    return result



def unit_swing(shape):
    centered=shape-shape.mean(axis=0)
    rms=np.sqrt(np.mean(np.sum(centered**2,axis=1)))
    if rms<1e-8:
        raise ValueError("Degenerate lateral template")
    return centered/rms

def compare_lateral(group,items,bases):
    amplitude=lateral_scales(items)
    denominators={
        "fixed_amplitude_N":{item.label:1. for item in items},
        "proportional_to_axial_base":{name:value[0] for name,value in bases.items()},
        "independent_lateral_amplitude":amplitude,
    }
    groups=sorted({m.holdout for m in items})
    scores={name:[] for name in denominators}
    for held in groups:
        train=[m for m in items if m.holdout!=held]
        test=[m for m in items if m.holdout==held]
        info=phase_fit(train,group)
        maps={(m.label,m.number):phase_map(m,info) for m in items}
        for name,scale in denominators.items():
            shape=sync.average(train,lambda m:cycle.interp(
                sync.PHASE,lateral_shape(m)/scale[m.label],maps[m.label,m.number]))
            if name=="independent_lateral_amplitude":
                shape=unit_swing(shape)
            grouped={}
            for m in test:
                t=np.interp(sync.PHASE,maps[m.label,m.number],sync.PHASE)
                pred=cycle.interp(sync.PHASE,shape,t)*scale[m.label]
                delta=pred-lateral_shape(m)
                delta-=delta.mean(axis=0)
                rmse=np.sqrt(np.mean(np.sum(delta**2,axis=1)))
                grouped.setdefault(m.label,[]).append(rmse)
            scores[name].append(np.mean([np.mean(rows) for rows in grouped.values()]))
    info=phase_fit(items,group)
    template=sync.average(items,lambda m:cycle.interp(
        sync.PHASE,lateral_shape(m)/amplitude[m.label],phase_map(m,info)))
    template=unit_swing(template)
    return [[group,method,len(groups),np.mean(values),np.std(values,ddof=1)]
            for method,values in scores.items()],template,amplitude

def run(source,out):
    summary,details,folds,base_rows,cyclic,whole=[],[],[],[],[],[]
    swing_scores,swing_shapes,swing_params=[],[],[]
    curves={}
    for group in pilot.GROUPS:
        path=source/f"{group}_多通道动作.csv"
        actions=pilot.read_actions(path)
        bases={a.label:baseline(a,group) for a in actions}
        items,audit=sync.extract(group,path)
        assert len(actions)==10 and {m.label for m in items}==set(bases)
        for group_id,action_id,held,n,status in audit:
            base_rows.append([group_id,action_id,held,*bases[action_id],n])
        stats,each,fold=score_group(group,items,bases)
        summary.extend(stats)
        details.extend(each)
        folds.extend(fold)
        if group!="S":
            comparison,swing,amplitudes=compare_lateral(group,items,bases)
            swing_scores.extend(comparison)
            swing_shapes.extend([group,u,*row] for u,row in zip(sync.PHASE,swing,strict=True))
            swing_params.extend([group,name,force] for name,force in amplitudes.items())
        phases=phase_fit(items,group)
        maps={(m.label,m.number):phase_map(m,phases) for m in items}
        template=make_template(items,bases,"relative_to_base",maps)
        curves[group]=template
        cyclic.extend([group,"stroke" if group=="S" else "cycle",p,*row]
                      for p,row in zip(sync.PHASE,template,strict=True))
        normalized=[replace(a,force=encode(a.force,bases[a.label][0],"relative_to_base")) for a in actions]
        ref=pilot.full_reference(normalized)
        whole.extend(pilot.phase_reference_rows(group,ref))
    write=lambda name,fields,rows:pilot.write_csv(out/name,fields,rows)
    write("动作基础力.csv",["group","action_id","holdout_group","loaded_median_N","early_median_N","cycles_or_strokes"],base_rows)
    write("基础力归一化_留一汇总.csv",["group","base_condition","method","holdout_groups","cycles_or_strokes",
                                    *[f"{k}_{stat}" for k in METRICS for stat in ("mean","sd")]],summary)
    write("基础力归一化_逐周期.csv",["group","holdout_group","action_id","cycle_index","base_condition",
                                   "method","used_base_N",*METRICS],details)
    write("基础力归一化_留出分组.csv",["group","held_out_group","training_groups","held_out_cycles_or_strokes",
                                     "held_out_actions"],folds)
    write("归一化周期模板.csv",["group","segment_kind","phase",*CHANNELS],cyclic)
    write("归一化整段参考.csv",["group","sample_index","phase","phase_progress","nominal_time_s",
                   *[f"{k}_mean" for k in CHANNELS],*[f"{k}_between_record_sd" for k in CHANNELS],
                   *[f"{k}_fraction_in_phase" for k in pilot.FLAGS]],whole)
    write("横向摆幅归一化_对照.csv",["group","method","holdout_groups",
          "centered_lateral_rmse_N_mean","centered_lateral_rmse_N_sd"],swing_scores)
    write("横向摆幅归一化_模板.csv",["group","phase","Fx_unit_swing","Fy_unit_swing"],swing_shapes)
    write("横向摆幅归一化_动作参数.csv",["group","action_id","lateral_rms_amplitude_N"],swing_params)
    figure(out,curves,swing_scores)
    return summary


def figure(out,curves,swing_scores):
    plt=pilot.model.plt
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        pilot.model.font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]="Heiti TC"
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout="constrained")
    fig.suptitle("给定基础力量后的相对动作模板",fontsize=17)
    for i,group in enumerate(pilot.GROUPS):
        ax=axes.flat[i]
        v=curves[group]
        ax.plot(sync.PHASE,v[:,0],lw=1.6,c="#243B51",label="轴向 / 基础力")
        ax.plot(sync.PHASE,v[:,1],lw=1.3,c="#157582",label="Fx / 基础力")
        ax.plot(sync.PHASE,v[:,2],lw=1.3,c="#B45E2B",label="Fy / 基础力")
        ax.axhline(1,lw=.7,c="#8C9AA5",ls="--")
        ax.axhline(0,lw=.6,c="#8C9AA5")
        ax.set_title(f"{group}｜{'单向滑推' if group=='S' else '单个周期'}",loc="left",fontsize=11)
        ax.set_xlabel("相位")
        ax.set_ylabel("相对力量")
        ax.grid(axis="y",alpha=.17)
        ax.spines[["right","top"]].set_visible(False)
        if i==0:
            ax.legend(frameon=False,fontsize=8)
    ax=axes.flat[-1]
    inds=np.arange(2)
    colors=["#7892A2","#C39063","#326581"]
    labels=["固定牛顿幅度","横向随基础力缩放","横向摆幅独立设定"]
    methods=("fixed_amplitude_N","proportional_to_axial_base","independent_lateral_amplitude")
    for i,(name,legend,col) in enumerate(zip(methods,labels,colors,strict=True)):
        selected=[r for r in swing_scores if r[1]==name]
        pos=inds+(i-1)*.23
        height=[r[3] for r in selected]
        ax.bar(pos,height,width=.21,label=legend,color=col)
        for x,y in zip(pos,height,strict=True):
            ax.text(x,y+.02,f"{y:.2f}",ha="center",fontsize=8)
    ax.set_xticks(inds,("DF","R"))
    ax.set_ylim(0,1.42*max(r[3] for r in swing_scores))
    ax.set_title("给定摆幅｜横向起伏 RMSE（N）",loc="left",fontsize=11)
    ax.legend(frameon=False,fontsize=8)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
    ax.set_axisbelow(True)
    fig.savefig(out/"相对力量模板和误差.png",dpi=155,facecolor="white")
    plt.close(fig)


def config(source,out):
    details={
        "base_given": "median of the whole held-out loaded section, used as known condition only",
        "base_early": "median of the early loaded prefix",
        "prefix_s": PREFIX_S, "minimum_contact_base_N":BASE_MIN_N, "methods":METHODS,
        "offline_phase_method": "fold-local bounded shared warp for DF/R, whole stroke for S",
        "fitted_input": "curated processed input; repaired samples retained",
        "inputs_sha256": {f"{g}_多通道动作.csv":sha256((source/f"{g}_多通道动作.csv").read_bytes()).hexdigest()
                           for g in pilot.GROUPS},
        "software_sha256": {p.name:sha256(p.read_bytes()).hexdigest() for p in
                            (Path(__file__),Path(sync.__file__),Path(pilot.__file__))},
    }
    (out/"config.json").write_text(json.dumps(details,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"说明.txt").write_text(
        "每条示教用其带压阶段的轴向力中位数 P0 归一化。轴向和横向力除以同一个 P0，"
        "力矩除以 P0 后单位为米，姿态角维持原单位。参考模板供指定基础力后恢复绝对力。"
        "基础力是当前轴向力读数的稳健统计，没有做接触力标定。\n"
        "绝对牛顿模板、基础力加固定牛顿扰动、全通道相对基础力三种方案共用同一离线相位和留出组。"
        "给定基础力条件将该段稳态轴向中位数作为外部已知条件。早段估计条件只用开头的样本。"
        "两种条件都使用留出动作的实测或整理后的波形计算离线相位，结果不用于声称实时预测。\n"
        "每种手法10条整理数据都纳入，拟合值参与。已知借用模板或同源的动作同折。"
        "是否按比例放大摆动力和力矩，最终需用同一手法在不同设定基础力的受控采集核对。\n",
        encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=pilot.PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    opt=parser.parse_args()
    source=opt.input.resolve()
    out=opt.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".load_norm_",dir=out.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        summary=run(source,stage)
        config(source,stage)
        stage.rename(out)
    for row in summary:
        print(row[:5],np.round(row[5::2],4))
    print(out)


if __name__=="__main__":
    main()
