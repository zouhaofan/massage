#!/usr/bin/env python3
"""Evaluate all 30 curated actions with folds that keep known template relatives together."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import run_multichannel_pilot as pilot
import run_prefix_forecast as forecast

WINDOWS = {"DF": (1.00, .55), "S": (.90, 1.00), "R": (3.00, 1.05)}
RELATED = {
    "DF02": "DF02_DF04", "DF04": "DF02_DF04",
    "DF05": "DF05_DF07", "DF07": "DF05_DF07",
    "R01": "R01_R08", "R08": "R01_R08",
    "R02": "R02_R09", "R09": "R02_R09",
    "R03": "R03_R10", "R10": "R03_R10",
    "R06": "R06_R07", "R07": "R06_R07",
}
NAMES = {
    "elapsed_mean": "示教均值", "recent_mean": "近期均值", "recent_trend": "近期趋势",
    "last_cycle": "重复上一周期", "fixed_harmonic": "固定周期", "adaptive_harmonic": "自适应周期",
    "nested_choice": "内层择优",
}


@dataclass
class CuratedAction(pilot.Action):
    @property
    def recording(self):
        return RELATED.get(self.label,self.label)


def accept_fitted(action):
    return CuratedAction(action.label,action.time,action.phase,action.force,action.orientation,
                         np.zeros_like(action.fitted),action.weight)


def coverage(action, cutoff, query):
    in_contact = action.phase == "loaded"
    t = action.time[in_contact]
    t = t-t[0]
    flags = action.fitted[in_contact]
    right = np.searchsorted(t,query)
    left = np.maximum(0,right-1)
    exact = np.isclose(t[right],query,rtol=0,atol=1e-10)
    fitted = flags[right] | (flags[left] & ~exact[:,None])
    return flags[t<=cutoff].mean(axis=0),fitted.mean(axis=0)


def run(input_dir,out):
    summary,details,folds,audit,examples=[],[],[],[],{}
    for technique,(prefix,horizon) in WINDOWS.items():
        settings=dict(forecast.SETTINGS[technique],prefix_s=prefix)
        query=prefix+np.linspace(forecast.SETTINGS["future_start_offset_s"],horizon,
                                 forecast.SETTINGS["target_samples"])
        originals=pilot.read_actions(input_dir/f"{technique}_多通道动作.csv")
        assert len(originals)==10
        actions=[accept_fitted(a) for a in originals]
        periods=forecast.typical_periods(actions,technique)
        examples_by_recording={}
        force_mix=[]
        for original,action in zip(originals,actions,strict=True):
            example,status,duration=forecast.form_example(action,technique,settings,query)
            if example is None:
                raise ValueError(f"{action.label} did not cover the common window: {status}")
            past_mix,future_mix=coverage(original,prefix,query)
            force_mix.append(future_mix)
            examples_by_recording.setdefault(action.recording,[]).append(example)
            audit.append([technique,action.label,action.recording,duration,prefix,horizon,*past_mix,*future_mix])
        assert sum(len(items) for items in examples_by_recording.values())==10
        performance={}
        for held,test in examples_by_recording.items():
            train={key:rows for key,rows in examples_by_recording.items() if key!=held}
            period_train={key:v for key,v in periods.items() if key in train}
            chosen,validation=forecast.nested_choice(train,period_train,query,settings)
            result,records,waves,period=forecast.evaluate_group(test,train,period_train,query,settings)
            assert all(trial.prefix.recording==held for trial in test)
            folds.append([technique,held," ".join(r.prefix.label for r in test),
                          " ".join(sorted(train)),chosen,period or "",json.dumps(validation,sort_keys=True)])
            for name,stats in dict(result,nested_choice=result[chosen]).items():
                performance.setdefault(name,[]).append(stats)
            for label,metric,adapted in records:
                for name,stats in dict(metric,nested_choice=metric[chosen]).items():
                    details.append([technique,held,label,name,chosen if name=="nested_choice" else "",
                                    adapted or "",*stats])
            representative={"DF":"DF04","S":"S07","R":"R02"}[technique]
            for a,true,pred in waves:
                if a.label==representative:
                    examples[technique]=(a,query,true,pred,chosen)
        mean_mix=np.stack(force_mix).mean(axis=0)
        for method,stats in performance.items():
            stats=np.asarray(stats)
            values=[v for ms in zip(stats.mean(axis=0),stats.std(axis=0,ddof=1),strict=True) for v in ms]
            summary.append([technique,method,10,len(examples_by_recording),prefix,horizon,*values,*mean_mix])
    names=("axial","lateral_torque","imu")
    pilot.write_csv(out/"整理版_结果汇总.csv",
        ["group","method","actions","holdout_groups","prefix_s","future_s",
         *[f"{m}_{f}" for m in forecast.METRICS for f in ("mean","sd")],
         *[f"future_{n}_fitted_share_mean" for n in names]],summary)
    pilot.write_csv(out/"整理版_逐条误差.csv",
        ["group","held_out_group","action_id","method","selected_on_inner_folds",
         "estimated_period_s",*forecast.METRICS],details)
    pilot.write_csv(out/"整理版_留出分组.csv",
        ["group","held_out_group","held_out_actions","training_groups","selected_on_inner_folds",
         "training_period_s","inner_force_rmse_N"],folds)
    pilot.write_csv(out/"整理版_纳入与拟合占比.csv",
        ["group","action_id","holdout_group","contact_s","prefix_s","future_s",
         *[f"{zone}_{name}_fitted_share" for zone in ("prefix","future") for name in names]],audit)
    figure(out,summary,examples)
    return summary,folds


def figure(out,summary,examples):
    plt=pilot.model.plt
    path=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if path.exists():
        pilot.model.font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"]="Heiti TC"
    fig,axes=plt.subplots(3,2,figsize=(11,9),layout="constrained")
    fig.suptitle("整理版后续力预测｜每组纳入全部 10 条",fontsize=17)
    for i,group in enumerate(WINDOWS):
        ax,bar=axes[i]
        prefix,q,truth,prev,chosen=examples[group]
        j={"DF":1,"S":0,"R":2}[group]
        ax.plot(prefix.t,prefix.measured[:,j],color="#8E989F",lw=1.35,label="可见前缀")
        ax.plot(q,truth[:,j],color="#242C34",lw=1.55,label="整理版目标")
        ax.plot(q,prev["elapsed_mean"][:,j],color="#4B6D87",ls="--",lw=1.25,label="示教均值")
        ax.plot(q,prev[chosen][:,j],color="#BB572B",lw=1.5,label=NAMES[chosen])
        ax.axvline(WINDOWS[group][0],color="#959DA2",lw=.8,ls=":")
        ax.set_title(f"{prefix.label}｜{['轴向力','Fx','Fy'][j]}（N）",loc="left",fontsize=11)
        ax.set_xlabel("带压段内时间（秒）")
        ax.legend(frameon=False,fontsize=8,ncol=2)
        ordered=[r for r in summary if r[0]==group]
        x=np.arange(len(ordered))
        means=[r[14] for r in ordered]
        bar.bar(x,means,color=["#BC6942" if r[1]=="nested_choice" else "#64829A" for r in ordered])
        bar.set_xticks(x,[NAMES[r[1]] for r in ordered],rotation=20,ha="right",fontsize=8)
        bar.set_title(f"{group}｜三轴力 RMSE（N）",loc="left",fontsize=11)
        for k,m in enumerate(means):
            bar.text(k,m+.025,f"{m:.2f}",ha="center",fontsize=8)
        bar.set_ylim(0,1.17*max(means))
        for panel in (ax,bar):
            panel.spines[["right","top"]].set_visible(False)
            panel.grid(axis="y",alpha=.16)
            panel.set_axisbelow(True)
    fig.savefig(out/"整理版_预测对照.png",dpi=155,facecolor="white")
    plt.close(fig)


def config(source,out):
    hashes=lambda paths: {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    info={"curated_engineering_benchmark":True,"windows_s":WINDOWS,"source_dependencies":RELATED,
          "model_settings":forecast.SETTINGS,
          "inputs_sha256":hashes(source/f"{g}_多通道动作.csv" for g in WINDOWS),
          "software_sha256":hashes(Path(path) for path in
              (__file__,forecast.__file__,pilot.__file__,forecast.cycle.__file__))}
    (out/"config.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"说明.txt").write_text(
        "全部输入取自 processed 整理版，不读取原始数据。DF、S、R 各 10 条均参与评分。"
        "只使用整理后带压阶段，允许修复拟合点进入训练、前缀和评分。"
        "三个手法的预测窗口不同，DF 的截止时间和预测时长为所有 10 条覆盖的共同窗口。\n"
        "留出组把已知借用同一模板或同一次录制的动作放在一起，以减少近重复波形跨折。"
        "每折训练内部再留一选择方案，误差按留出组等权计算。"
        "这是整理版轨迹的工程回放误差，评分覆盖拟合值，无法用来判断真实采集误差。"
        "逐动作预测窗口拟合占比记录在纳入表。\n",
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
    with TemporaryDirectory(prefix=".curated_",dir=out.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        run(source,stage)
        config(source,stage)
        stage.rename(out)
    print(out)


if __name__=="__main__":
    main()
