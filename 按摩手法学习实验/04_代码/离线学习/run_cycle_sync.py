#!/usr/bin/env python3
"""Synchronize curated multichannel motions on one shared phase axis."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import run_curated_forecast as curated
import run_cycle_alignment as cycle
import run_multichannel_pilot as pilot

PHASE = np.linspace(0,1,81)
EXTRA = ("ax_g","ay_g","az_g","gx_rad_s","gy_rad_s","gz_rad_s")
METHODS = ("linear", "trough", "bounded_joint")
PHASE_LIMIT = .12
JOINT_KNOTS = np.array([0.,1/3,2/3,1.])
MOVES = np.arange(-3,4)*.04
METRICS = ("centered_lateral_rmse_N","axial_rmse_N","torque_rmse_Nm","orientation_rmse_deg")


@dataclass
class Motion:
    group: str
    label: str
    holdout: str
    number: int
    start: float
    end: float
    values: np.ndarray
    anchor: np.ndarray
    input_time: np.ndarray
    attitude: Rotation
    extra: np.ndarray
    fitted: np.ndarray


def extract(group, path):
    actions=pilot.read_actions(path)
    audit,segments=[],[]
    with path.open(encoding="utf-8-sig",newline="") as stream:
        extras={label:np.array([[float(r[k]) for k in EXTRA] for r in rows])
                for label,rows in groupby(csv.DictReader(stream),lambda r:r["action_id"])}
    for action in actions:
        adopted=curated.accept_fitted(action)
        record=cycle.aligned_record(adopted)
        assert record is not None,action.label
        loaded=action.phase=="loaded"
        ts=action.time[loaded]
        offset=ts[0]
        if group=="S":
            windows=[(0,len(record.grid)-1)]
            anchor=np.zeros(len(record.grid))
        else:
            cycle.detect(record,cycle.SETTINGS[group])
            windows=record.cycles
            idx=cycle.SETTINGS[group]["anchor"]
            anchor=(record.measured-record.trend)[:,idx]
        for number,(left,right) in enumerate(windows,1):
            t0,t1=record.grid[[left,right]]
            query=t0+PHASE*(t1-t0)
            q=action.orientation[loaded]
            qs=Slerp(ts-offset,q)(np.clip(query,0,ts[-1]-offset))
            rotvec=(qs[0].inv()*qs).as_rotvec(degrees=True)
            force=cycle.interp(record.grid,record.measured[:,:6],query)
            segments.append(Motion(group,action.label,adopted.recording,number,offset+t0,offset+t1,
                        np.column_stack([force,rotvec]),
                        np.interp(query,record.grid,anchor),
                        ts,q,extras[action.label][loaded],action.fitted[loaded]))
        audit.append([group,action.label,adopted.recording,len(windows),
                      "whole_stroke" if group=="S" else "included" if len(windows) else "no_complete_cycle"])
    return segments,audit


def average(items, get):
    by_record={}
    for m in items:
        by_record.setdefault(m.holdout,{}).setdefault(m.label,[]).append(get(m))
    return np.mean([np.mean([np.mean(v,axis=0) for v in group.values()],axis=0)
                    for group in by_record.values()],axis=0)


def phase_observation(m):
    valid=(PHASE>=.25)&(PHASE<=.75)
    return float(PHASE[np.flatnonzero(valid)[np.argmin(m.anchor[valid])]])


def normalize(signals):
    # The warp uses only force and keeps moment and orientation independent of the alignment criterion.
    centered=signals[:,:3]-signals[:,:3].mean(axis=0)
    return centered/np.maximum(np.sqrt(np.mean(centered**2,axis=0)),[.65,.45,.45])


def warp(m,method,ref_trough,joint_ref,anchor):
    if method=="linear":
        return PHASE
    if method=="trough":
        actual=phase_observation(m)
        moved=np.clip(actual,ref_trough-PHASE_LIMIT,ref_trough+PHASE_LIMIT)
        return np.interp(PHASE,[0,ref_trough,1],[0,moved,1])
    force=normalize(m.values)
    weights=np.array([.25,.45,.45])
    weights[anchor]=1.
    best=(np.inf,PHASE)
    for x,y in product(MOVES,MOVES):
        knots=JOINT_KNOTS+np.array([0,x,y,0])
        if np.min(np.diff(knots))<.13:
            continue
        mapped=np.interp(PHASE,JOINT_KNOTS,knots)
        candidate=cycle.interp(PHASE,force,mapped)
        loss=np.mean(np.sum((candidate-joint_ref)**2*weights,axis=1))+.025*((x/.12)**2+(y/.12)**2)
        if loss<best[0]:
            best=(loss,mapped)
    return best[1]


def fit(training,group):
    anchor=cycle.SETTINGS[group]["anchor"]
    by_group={}
    for m in training:
        by_group.setdefault(m.holdout,[]).append(phase_observation(m))
    ref_trough=float(np.median([np.median(obs) for obs in by_group.values()]))
    joint_ref=average(training,lambda item:normalize(item.values))
    refs={}
    for method in METHODS:
        refs[method]=average(training,lambda m:cycle.interp(
            PHASE,m.values,warp(m,method,ref_trough,joint_ref,anchor)))
    return refs,ref_trough,joint_ref


def compute_scores(pred,true):
    err=pred-true
    lat=err[:,1:3]-err[:,1:3].mean(axis=0)
    detail=pilot.score(pred,true)
    return np.sqrt(np.mean(np.sum(lat**2,axis=1))),detail[0],detail[2],detail[3]


def evaluate(cycles,group):
    groups=sorted({m.holdout for m in cycles})
    assert len(groups)>=3
    anchor=cycle.SETTINGS[group]["anchor"]
    results={name:[] for name in METHODS}
    details,folds=[],[]
    for held in groups:
        train=[m for m in cycles if m.holdout!=held]
        test=[m for m in cycles if m.holdout==held]
        refs,trough,joint=fit(train,group)
        folds.append([group,held," ".join(sorted({m.holdout for m in train})),len(test)])
        for method in METHODS:
            by_action={}
            for m in test:
                mapped=warp(m,method,trough,joint,anchor)
                assert np.all(np.diff(mapped)>0) and np.max(np.abs(mapped-PHASE))<=PHASE_LIMIT+1e-10
                pred=cycle.interp(PHASE,refs[method],np.interp(PHASE,mapped,PHASE))
                result=compute_scores(pred,m.values)
                by_action.setdefault(m.label,[]).append(result)
                details.append([group,held,m.label,m.number,method,*result])
            results[method].append(np.mean([np.mean(s,axis=0) for s in by_action.values()],axis=0))
    summary=[]
    for method,rows in results.items():
        rows=np.asarray(rows)
        stats=[v for ms in zip(rows.mean(axis=0),rows.std(axis=0,ddof=1),strict=True) for v in ms]
        summary.append([group,method,len(groups),len(cycles),*stats])
    # Select a compact phase map using grouped mean error. Moment and attitude may not materially degrade.
    baseline=np.mean(results["linear"],axis=0)
    qualified=["linear"]
    for name in ("trough","bounded_joint"):
        avg=np.mean(results[name],axis=0)
        if avg[2]<=baseline[2]*1.05 and avg[3]<=baseline[3]*1.05:
            qualified.append(name)
    best=min(qualified,key=lambda name:np.mean(results[name],axis=0)[0])
    return best,summary,details,folds


def export_motion(m,mapping,method):
    t=m.start+(m.end-m.start)*mapping
    q=Slerp(m.input_time,m.attitude)(np.clip(t,m.input_time[0],m.input_time[-1]))
    q=(q[0].inv()*q).as_quat(canonical=True)[:,[3,0,1,2]]
    extra=cycle.interp(m.input_time,m.extra,t)
    force=cycle.interp(PHASE,m.values[:,:6],mapping)
    right=np.minimum(np.searchsorted(m.input_time,t),len(m.input_time)-1)
    left=np.maximum(0,right-1)
    exact=np.isclose(m.input_time[right],t,atol=1e-10,rtol=0)
    fit=m.fitted[right] | (m.fitted[left] & ~exact[:,None])
    return [[m.group,m.label,m.number,u,ts,method,*f,*qv,*imu,*fv.astype(int)]
            for u,ts,f,qv,imu,fv in zip(PHASE,t,force,q,extra,fit,strict=True)]


def figure(out,groups,chosen,phase_maps):
    plt=pilot.model.plt
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        pilot.model.font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]="Heiti TC"
    labels={"linear":"峰到峰线性对齐","trough":"峰与谷对齐","bounded_joint":"多轴力共同对齐"}
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout="constrained")
    fig.suptitle("逐周期同步前后｜同一次变换用于全部通道",fontsize=17)
    for i,group in enumerate(("DF","R")):
        values=groups[group]
        j=cycle.SETTINGS[group]["anchor"]
        for col,ax in enumerate(axes[i]):
            series=[]
            for m in values:
                source_phase=PHASE if col==0 else phase_maps[group,m.label,m.number]
                trace=np.interp(source_phase,PHASE,m.values[:,j])
                trace=trace-trace.mean()
                series.append(trace)
                ax.plot(PHASE,trace,color="#8295A4",alpha=.22,lw=.75)
            ax.plot(PHASE,np.mean(series,axis=0),color="#235875" if not col else "#B55B2B",lw=2)
            ax.set_title(f"{group}｜{labels['linear' if not col else chosen[group]]}",loc="left",fontsize=11)
            ax.set_xlabel("周期相位")
            ax.set_ylabel("周期内去均值的横向力（N）")
            ax.grid(axis="y",alpha=.16)
            ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"周期同步对照.png",dpi=155,facecolor="white")
    plt.close(fig)


def run(source,out):
    groups={}
    audit,summary,details,folds,export,mappings,selected=[],[],[],[],[],[],{}
    phase_maps={}
    for group in pilot.GROUPS:
        motions,entries=extract(group,source/f"{group}_多通道动作.csv")
        assert motions,group
        groups[group]=motions
        audit.extend(entries)
        if group=="S":
            name="whole_stroke"
            anchor=ref=joint=None
        else:
            name,stats,scores,splits=evaluate(motions,group)
            summary.extend(stats)
            details.extend(scores)
            folds.extend(splits)
            anchor=cycle.SETTINGS[group]["anchor"]
            _,ref,joint=fit(motions,group)
        selected[group]=name
        for m in motions:
            local=PHASE if group=="S" else warp(m,name,ref,joint,anchor)
            phase_maps[group,m.label,m.number]=local
            export.extend(export_motion(m,local,name))
            mappings.extend([group,m.label,m.number,u,x] for u,x in zip(PHASE,local,strict=True))
    write=lambda name,fields,rows:pilot.write_csv(out/name,fields,rows)
    write("周期纳入.csv",["group","action_id","holdout_group","cycles_or_strokes","status"],audit)
    write("共同相位映射.csv",["group","action_id","cycle_index","target_phase","recorded_phase"],mappings)
    write("同步后多通道数据.csv",["group","action_id","cycle_index","phase","time_s_in_action","method",
                                *pilot.CHANNELS[:6],"qw","qx","qy","qz",*EXTRA,*pilot.FLAGS],export)
    write("同步留一_汇总.csv",["group","method","holdout_groups","cycles",
                              *[f"{k}_{stat}" for k in METRICS for stat in ("mean","sd")]],summary)
    write("同步留一_逐周期.csv",["group","holdout_group","action_id","cycle_index","method",*METRICS],details)
    write("同步留一_分组.csv",["group","held_out_group","training_groups","held_out_cycles"],folds)
    figure(out,groups,selected,phase_maps)
    config={"methods":METHODS,"phase_shift_limit":PHASE_LIMIT,"phase_samples":len(PHASE),
            "selected":selected,"related_actions":curated.RELATED,
            "inputs_sha256":{f"{g}_多通道动作.csv":sha256((source/f"{g}_多通道动作.csv").read_bytes()).hexdigest()
                            for g in pilot.GROUPS},
            "software_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in
                            (Path(__file__),Path(curated.__file__),Path(cycle.__file__),Path(pilot.__file__))}}
    (out/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"处理说明.txt").write_text(
        "输入为 processed 整理版。DF 用 Fx 的峰划周期，R 用 Fy 的峰划周期。S 用单向带压段。"
        "每个周期生成一个严格递增的相位映射。力、力矩、加速度和角速度共用映射，四元数使用球面插值。"
        "同一个周期里的通道保持原有相对时序。四元数相对于该周期起点。未估计或补偿传感器内部延迟。\n"
        "比较线性、加入谷点、基于三个力通道的受限共同对齐。最大相位调整12%。"
        "已知同源或借模板的动作在同折。评估的目标时间网格一致。"
        "测试周期自身的力信号只用来决定离线相位，力矩和姿态没有用于对齐。"
        "结果用于比较离线同步后的形状复现，不能解释为实时预测。\n"
        "选法是在当前数据中，以横向周期形状为主，并要求力矩和姿态平均误差较线性方法恶化不超过5%。"
        "同步版训练和评分含整理阶段的拟合点，导出仍保留每通道的拟合标记。"
        "拟合标记表示已有修复，另加的平滑或插值不是补采。\n",
        encoding="utf-8")
    print(selected,Counter(m.group for group in groups.values() for m in group))
    for row in summary:
        print(row[:4],np.round(row[4::2],4))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=pilot.PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    opt=parser.parse_args()
    dest=opt.output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".cycle_sync_",dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        run(opt.input.resolve(),stage)
        stage.rename(dest)


if __name__=="__main__":
    main()
