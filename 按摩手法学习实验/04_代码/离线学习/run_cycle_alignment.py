#!/usr/bin/env python3
"""Compare whole-action and cycle-wise alignment on the same held-out measurements."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import run_multichannel_pilot as pilot

SETTINGS = {
    "DF": {"anchor": 1, "anchor_name": "Fx", "sigma_s": .29, "period_s": [.43, 1.08]},
    "R": {"anchor": 2, "anchor_name": "Fy", "sigma_s": .52, "period_s": [.65, 2.40]},
    "minimum_cycles_per_action": 2,
    "minimum_peak_prominence_N": .65,
    "minimum_peak_to_trough_N": .90,
    "cycle_samples": 61,
    "whole_samples": 201,
}
METHODS = ("whole_all", "whole_curated", "cycle_only", "trend_plus_cycle", "trend_fixed_period")
METRICS = (
    "axial_rmse_N", "lateral_rmse_N", "torque_rmse_Nm", "orientation_rmse_deg",
    "anchor_axis_rmse_N", "other_xy_axis_rmse_N", "centered_lateral_rmse_N",
)


@dataclass
class Segment:
    action_id: str
    recording: str
    grid: np.ndarray
    measured: np.ndarray
    trend: np.ndarray | None = None
    cycles: tuple[tuple[int, int], ...] = ()


def interp(time, values, query):
    return np.column_stack([np.interp(query, time, x) for x in values.T])


def aligned_record(action):
    mask = (action.phase == "loaded") & ~action.fitted.any(axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    if not len(runs):
        return None
    left, right = max(runs, key=lambda x: action.time[x[1]-1]-action.time[x[0]])
    time = action.time[left:right]
    if len(time) < 25 or np.max(np.diff(time)) > .1:
        return None
    grid, force = pilot.pressure_filter(time, action.force[left:right])
    q = action.orientation[left:right]
    signals = pilot.interpolate(grid, force, time, q[0].inv()*q, grid)
    return Segment(action.label, action.recording, grid-grid[0], signals)


def detect(record, params):
    dt = np.median(np.diff(record.grid))
    trend = gaussian_filter1d(record.measured, params["sigma_s"]/dt, axis=0, mode="nearest")
    residual = record.measured[:,params["anchor"]]-trend[:,params["anchor"]]
    minima, maxima = params["period_s"]
    span = np.ptp(np.percentile(residual,[10,90]))
    peaks, _ = find_peaks(
        residual, distance=max(1, round(minima/dt)),
        prominence=max(SETTINGS["minimum_peak_prominence_N"], .12*span))
    cycles = []
    for a,b in zip(peaks, peaks[1:]):
        period = record.grid[b]-record.grid[a]
        swing = (residual[a]+residual[b])/2-np.min(residual[a:b+1])
        if minima*.97 <= period <= maxima and swing >= SETTINGS["minimum_peak_to_trough_N"]:
            cycles.append((a,b))
    record.trend = trend
    record.cycles = tuple(cycles)


def collect(records, field):
    grouped = {}
    for record in records:
        grouped.setdefault(record.recording, []).append(field(record))
    return np.stack([np.mean(traces, axis=0) for traces in grouped.values()])


def whole_curve(record, unit_grid, trend=False):
    data = record.trend if trend else record.measured
    return interp(record.grid, data, unit_grid*record.grid[-1])


def cycle_data(record, unit_grid, residual=False):
    values = record.measured-record.trend if residual else record.measured
    return np.stack([
        interp(record.grid, values, record.grid[a]+unit_grid*(record.grid[b]-record.grid[a]))
        for a,b in record.cycles
    ])


def templates(all_train, curated, whole_grid, cycle_grid):
    out = {
        "whole_all": collect(all_train, lambda r: whole_curve(r, whole_grid)).mean(axis=0),
        "whole_curated": collect(curated, lambda r: whole_curve(r, whole_grid)).mean(axis=0),
        "cycle_only": collect(curated, lambda r: cycle_data(r, cycle_grid).mean(axis=0)).mean(axis=0),
        "trend": collect(curated, lambda r: whole_curve(r, whole_grid, trend=True)).mean(axis=0),
        "residual": collect(curated, lambda r: cycle_data(r, cycle_grid, residual=True).mean(axis=0)).mean(axis=0),
    }
    per_record = collect(curated, lambda r: np.array(
        [np.median([r.grid[b]-r.grid[a] for a,b in r.cycles])]))
    out["typical_period"] = float(np.median(per_record))
    return out


def reconstruct(record, fitting, whole_grid, cycle_grid):
    cyclic_phases = np.array([
        record.grid[a]+cycle_grid*(record.grid[b]-record.grid[a]) for a,b in record.cycles
    ])
    elapsed = cyclic_phases.ravel()
    truth = interp(record.grid, record.measured, elapsed)
    whole_phase = elapsed/record.grid[-1]
    result = {
        name: interp(whole_grid, fitting[name], whole_phase) for name in ("whole_all", "whole_curated")
    }
    result["cycle_only"] = np.tile(fitting["cycle_only"], (len(record.cycles),1))
    trend = interp(whole_grid, fitting["trend"], whole_phase)
    result["trend_plus_cycle"] = trend+np.tile(fitting["residual"], (len(record.cycles),1))

    # Anchor once to the first detected test peak, then use a fixed period from training.
    # This still uses an observed start event, but does not insert subsequent test peaks.
    start = record.grid[record.cycles[0][0]]
    free_phase = np.mod((elapsed-start)/fitting["typical_period"],1.)
    periodic = fitting["residual"].copy()
    periodic[[0,-1]] = (periodic[0]+periodic[-1])/2
    result["trend_fixed_period"] = trend+interp(cycle_grid, periodic, free_phase)
    return elapsed,truth,result


def metrics(prediction, truth, anchor, count):
    residual = prediction-truth
    axes = prediction[:,1:3].reshape(-1,count,2)
    target = truth[:,1:3].reshape(-1,count,2)
    trend_free = (axes-axes.mean(axis=1,keepdims=True))-(target-target.mean(axis=1,keepdims=True))
    return (*pilot.score(prediction, truth),np.sqrt(np.mean(residual[:,anchor]**2)),
            np.sqrt(np.mean(residual[:,3-anchor]**2)),
            np.sqrt(np.mean(np.sum(trend_free**2,axis=-1))))


def audit_and_run(source, out):
    whole_grid = np.linspace(0,1,SETTINGS["whole_samples"])
    cycle_grid = np.linspace(0,1,SETTINGS["cycle_samples"])
    audit,folds,summary,detail,cycle_rows,prototype,examples = [],[],[],[],[],[],{}
    for technique in pilot.GROUPS:
        actions = pilot.read_actions(source/f"{technique}_多通道动作.csv")
        all_records = []
        params = SETTINGS.get(technique)
        for action in actions:
            rec = aligned_record(action)
            if rec is None:
                audit.append([technique,action.label,action.recording,"exclude_no_joint_measurement",
                              "",0,"","",""])
                continue
            if params is None:
                all_records.append(rec)
                xy=rec.measured[:,1:3]
                mean=xy.mean(axis=0)
                direction=np.rad2deg(np.arctan2(mean[1],mean[0]))
                forward = float(np.mean(xy@mean>0))
                audit.append([technique,action.label,action.recording,"keep_single_direction",
                              rec.grid[-1],0,"",direction,forward])
                continue
            detect(rec,params)
            all_records.append(rec)
            eligible = len(rec.cycles) >= SETTINGS["minimum_cycles_per_action"]
            duration = [rec.grid[b]-rec.grid[a] for a,b in rec.cycles]
            audit.append([technique,action.label,action.recording,"keep" if eligible else "exclude_too_few_cycles",
                          rec.grid[-1],len(rec.cycles),np.median(duration) if duration else "","",""])
            if eligible:
                for i,(a,b) in enumerate(rec.cycles,start=1):
                    curve = interp(rec.grid,rec.measured,rec.grid[a]+cycle_grid*(rec.grid[b]-rec.grid[a]))
                    cycle_rows.extend([technique,rec.action_id,rec.recording,i,u,rec.grid[a],rec.grid[b],*row]
                                      for u,row in zip(cycle_grid,curve,strict=True))
        if params is None:
            curve = collect(all_records, lambda r: whole_curve(r, whole_grid)).mean(axis=0)
            prototype.extend([technique,"measured_contact_mean",u,"",*row]
                             for u,row in zip(whole_grid,curve,strict=True))
            continue
        curated = [r for r in all_records if len(r.cycles)>=SETTINGS["minimum_cycles_per_action"]]
        groups = sorted({r.recording for r in curated})
        assert len(groups)>=3
        all_fit = templates(all_records,curated,whole_grid,cycle_grid)
        components = [("contact_trend",whole_grid,all_fit["trend"]),
                      ("cycle_residual",cycle_grid,all_fit["residual"]),
                      ("cycle_template",cycle_grid,all_fit["cycle_only"])]
        for label,grid,signals in components:
            prototype.extend([technique,label,u,all_fit["typical_period"],*row]
                             for u,row in zip(grid,signals,strict=True))
        per_method = {name:[] for name in METHODS}
        for held in groups:
            train_all = [r for r in all_records if r.recording != held]
            train_curated = [r for r in curated if r.recording != held]
            test = [r for r in curated if r.recording == held]
            fit = templates(train_all,train_curated,whole_grid,cycle_grid)
            folds.append([technique,held," ".join(sorted({r.recording for r in train_all})),
                          " ".join(sorted({r.recording for r in train_curated})),
                          " ".join(r.action_id for r in test),fit["typical_period"]])
            results_by_method = {name:[] for name in METHODS}
            for record in test:
                time,truth,predictions = reconstruct(record,fit,whole_grid,cycle_grid)
                if record.action_id == {"DF":"DF03","R":"R09"}[technique]:
                    examples[technique]=(record.action_id,time,truth,predictions,meta_cycles(record,cycle_grid))
                for name,pred in predictions.items():
                    result=metrics(pred,truth,params["anchor"],len(cycle_grid))
                    assert np.isfinite(result).all()
                    results_by_method[name].append(result)
                    detail.append([technique,held,record.action_id,name,len(record.cycles),*result])
            for name,results in results_by_method.items():
                per_method[name].append(np.mean(results,axis=0))
        for name,results in per_method.items():
            results=np.asarray(results)
            stats=[value for pair in zip(results.mean(axis=0),results.std(axis=0,ddof=1),strict=True) for value in pair]
            summary.append([technique,name,len(groups),len(curated),sum(len(r.cycles) for r in curated),*stats])
    write = lambda name, header, rows: pilot.write_csv(out/name,header,rows)
    write("动作筛选.csv",["group","action_id","recording_group","status","measured_s","complete_cycles",
                          "median_period_s","mean_direction_deg","same_half_plane_fraction"],audit)
    write("实测周期数据.csv",["group","action_id","recording_group","cycle_index","cycle_phase",
                              "start_s_from_contact","end_s_from_contact",*pilot.CHANNELS],cycle_rows)
    write("参考模板.csv",["group","component","phase","typical_period_s",*pilot.CHANNELS],prototype)
    write("配对留一_逐条.csv",["group","recording_group","action_id","method","cycles",*METRICS],detail)
    write("配对留一_汇总.csv",["group","method","independent_recordings","actions","cycles",
                               *[f"{name}_{stat}" for name in METRICS for stat in ("mean","sd")]],summary)
    write("配对留一_划分.csv",["group","held_out_recording","train_all","train_curated","held_out_actions",
                               "training_period_s"],folds)
    figure(out,examples,summary)
    return audit,summary,folds


def meta_cycles(record, phase):
    return tuple(slice(i*len(phase),(i+1)*len(phase)) for i in range(len(record.cycles)))


def figure(out,examples,summary):
    plt=pilot.model.plt
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        pilot.model.font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]="Heiti TC"
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout="constrained")
    fig.suptitle("整段与逐周期对齐的实测留一比较",fontsize=16)
    names=("整段（全训练）","整段（筛选后）","周期模板","趋势＋周期","固定周期")
    palette={"whole_curated":"#4E6880","trend_plus_cycle":"#BC5725"}
    for i,group in enumerate(("DF","R")):
        ident,t,truth,predictions,cycle_slices=examples[group]
        ax,bx=axes[i]
        axis=SETTINGS[group]["anchor"]
        for j,s in enumerate(cycle_slices):
            ax.plot(t[s],truth[s,axis],color="#20262C",lw=1.65,label="实测" if not j else None)
            for name,label in (("whole_curated","整段对齐"),("trend_plus_cycle","趋势＋逐周期")):
                ax.plot(t[s],predictions[name][s,axis],lw=1.3,color=palette[name],
                        ls="--" if name=="whole_curated" else "-",label=label if not j else None)
        ax.set_title(f"{ident} 留出记录｜{SETTINGS[group]['anchor_name']}（N）",loc="left",fontsize=11)
        ax.set_xlabel("实测带压段内时间（秒）")
        ax.legend(frameon=False,ncol=3,fontsize=8)
        ordered=[r for r in summary if r[0]==group]
        x=np.arange(len(names))
        bx.bar(x,[r[-2] for r in ordered],color=["#7A94AA","#617D94","#BD896B","#B75D31","#C5A487"])
        bx.set_xticks(x,names,rotation=16,ha="right",fontsize=8)
        bx.set_title(f"{group} 横向周期误差（N）",loc="left",fontsize=11)
        for j,r in enumerate(ordered):
            bx.text(j,r[-2]+.025,f"{r[-2]:.2f}",ha="center",fontsize=9)
        bx.set_ylim(0,1.22*max(r[-2] for r in ordered))
        for panel in (ax,bx):
            panel.spines[["top","right"]].set_visible(False)
            panel.grid(axis="y",alpha=.16)
            panel.set_axisbelow(True)
    fig.savefig(out/"整段与逐周期对齐对照.png",dpi=155,facecolor="white")
    plt.close(fig)


def write_metadata(out,source,summary):
    config = {
        "cycle_settings":SETTINGS,
        "measured_contact_preprocessing":{k:pilot.SETTINGS[k] for k in (
            "filter_hz","filter_order","filter_grid_hz","single_recording_groups")},
        "methods":METHODS,
        "splits":"leave-one-source-recording-out; training variants share the same held-out samples",
        "inputs_sha256":{f"{g}_多通道动作.csv":sha256((source/f"{g}_多通道动作.csv").read_bytes()).hexdigest()
                         for g in pilot.GROUPS},
        "software_sha256":{p.name:sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__),Path(pilot.__file__))},
    }
    (out/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"说明.txt").write_text(
        "DF 用 Fx 定位周期，R 用 Fy。连续两峰夹一个波谷作为完整周期。每条动作至少两个完整实测周期。"
        "S 是单向顺筋，核对方向并沿用实测带压段的整段基线。\n"
        "所有方法在相同留出记录和相同实测周期评分。整段全训练与筛选后整段对照用于检查筛选的影响。"
        "周期模板、趋势加周期对照用于检查周期归一化的影响。"
        "趋势完全由训练记录估计。逐周期版本使用测试记录的实测峰点定位相位，因此属于离线形状复现。"
        "固定周期版本只用测试首峰定位，之后按训练中位周期推进，测试窗口仍按实测周期选取。\n"
        "横向周期误差是在每周期去均值后计算的二维向量 RMSE。横向力 RMSE 保留每周期的平均偏载。"
        "姿态使用三维旋转角误差。先在动作内汇总周期，再对独立录制等权。\n"
        "参考模板用本轮全部合格的实测记录拟合，供后续原型使用。留一评分使用折内模板。\n"
        "S 的主方向在上游已对齐到负 Y。原始文件和 processed 未改动。拟合补全的样本没有进入本轮训练或评分。\n",
        encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=pilot.PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    arg=parser.parse_args()
    dest=arg.output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".cycle_",dir=dest.parent) as temp:
        stage=Path(temp)/"results"
        stage.mkdir()
        _,summary,_=audit_and_run(arg.input.resolve(),stage)
        write_metadata(stage,arg.input.resolve(),summary)
        stage.rename(dest)
    print(dest)


if __name__=="__main__":
    main()
