#!/usr/bin/env python3
"""Build a phase reference and score offline reconstruction on measured contact data."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = ROOT / "01_数据" / "整理数据"
OLD_BUNDLE = ROOT / "03_实验" / "03_旧版点筋" / "massage_reproduction_bundle"
MODEL_DIR = OLD_BUNDLE / "code"
sys.path.insert(0, str(MODEL_DIR))
import train_formal_imitation as model

GROUPS = ("DF", "S", "R")
PHASES = ("loading", "loaded", "unloading")
CHANNELS = (
    "axial_load_N", "Fx_N", "Fy_N", "Mx_Nm", "My_Nm", "Mz_Nm",
    "rx_deg", "ry_deg", "rz_deg",
)
FLAGS = ("axial_fitted", "lateral_torque_fitted", "imu_fitted")
METRICS = ("axial_rmse_N", "lateral_rmse_N", "torque_rmse_Nm", "orientation_rmse_deg")
METHODS = ("phase_mean", "GMR", "GMR_DMP")
SETTINGS = {
    "filter_hz": 2.0,
    "filter_order": 4,
    "filter_grid_hz": 100.0,
    "reference_phase_samples": [40, 121, 40],
    "evaluation_samples": 201,
    "gmm_components": 5,
    "gmm_regularization": 1e-4,
    "gmm_max_iterations": 320,
    "dmp_bases": 35,
    "dmp_ridge": 1e-6,
    "single_recording_groups": {"R06": "R06_R07", "R07": "R06_R07"},
    "model": "deterministic phase-ordered GMM initialization, no parameter selection",
    "test_domain": "retrospectively phase-normalized measured contact observations",
    "nominal_reference": "engineering reference includes fitted data; separate from models assessed in held-out evaluation",
}


@dataclass
class Action:
    label: str
    time: np.ndarray
    phase: np.ndarray
    force: np.ndarray
    orientation: Rotation
    fitted: np.ndarray
    weight: float

    @property
    def recording(self):
        return SETTINGS["single_recording_groups"].get(self.label, self.label)


def read_actions(path: Path) -> list[Action]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        out = []
        for label, rows in groupby(csv.DictReader(stream), lambda row: row["action_id"]):
            rows = list(rows)
            time = np.array([float(row["time_s"]) for row in rows])
            phase = np.array([row["phase"] for row in rows])
            force = np.array([[float(row[k]) for k in CHANNELS[:6]] for row in rows])
            quat = np.array([[float(row[k]) for k in ("qx", "qy", "qz", "qw")] for row in rows])
            fitted = np.array([[int(row[k]) for k in FLAGS] for row in rows])
            weights = {float(row["analysis_weight"]) for row in rows}
            if (not np.isfinite(np.column_stack([time, force, quat])).all()
                    or np.max(np.abs(np.linalg.norm(quat, axis=1)-1)) > 1e-5
                    or np.min(np.diff(time)) <= 0 or set(phase) != set(PHASES)
                    or not np.isin(fitted, [0, 1]).all() or len(weights) != 1):
                raise ValueError(f"Invalid multichannel input: {label}")
            weight = weights.pop()
            if weight <= 0 or not np.isfinite(weight):
                raise ValueError(f"Invalid analytical weight: {label}")
            out.append(Action(label, time, phase, force, Rotation.from_quat(quat), fitted.astype(bool), weight))
    if not out or len({a.label for a in out}) != len(out):
        raise ValueError(f"No records or duplicate actions in {path}")
    return out


def pressure_filter(time, force):
    rate = SETTINGS["filter_grid_hz"]
    points = max(25, int(round(np.ptp(time)*rate))+1)
    grid = np.linspace(time[0], time[-1], points)
    uniform = np.column_stack([np.interp(grid, time, c) for c in force.T])
    sos = butter(SETTINGS["filter_order"], SETTINGS["filter_hz"],
                 fs=(points-1)/np.ptp(time), output="sos")
    return grid, sosfiltfilt(sos, uniform, axis=0)


def interpolate(grid, force, ts, q, target):
    force_at = np.column_stack([np.interp(target, grid, c) for c in force.T])
    pose_at = Slerp(ts, q)(target).as_rotvec(degrees=True)
    return np.column_stack([force_at,pose_at])


def full_reference(actions):
    normalized = []
    durations = []
    shares = []
    for action in actions:
        grid, smoothed = pressure_filter(action.time, action.force)
        panels, steps, phase_fitted = [], [], []
        for phase, count in zip(PHASES, SETTINGS["reference_phase_samples"], strict=True):
            use = action.phase == phase
            time = action.time[use]
            local = np.linspace(0, 1, count, endpoint=(phase == PHASES[-1]))
            target = time[0] + np.ptp(time) * local
            panels.append(interpolate(grid,smoothed,action.time,action.orientation,target))
            steps.append(np.ptp(time))
            phase_fitted.append(action.fitted[use].mean(axis=0))
        normalized.append(np.concatenate(panels))
        durations.append(steps)
        shares.append(phase_fitted)
    normalized = np.stack(normalized)
    weights = np.array([a.weight for a in actions])
    mean = np.average(normalized,axis=0,weights=weights)
    std = np.sqrt(np.average((normalized-mean)**2,axis=0,weights=weights))
    return mean,std,np.median(durations,axis=0),np.average(shares,axis=0,weights=weights)


def measured_contact(action):
    mask = (action.phase == "loaded") & ~action.fitted.any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    if not len(edges):
        return None
    left,right = max(edges,key=lambda pair:action.time[pair[1]-1]-action.time[pair[0]])
    time = action.time[left:right]
    if len(time)<25 or np.max(np.diff(time))>.10:
        return None
    # Filter this section only. Values from fitted neighbors never enter the filter.
    grid,smoothed = pressure_filter(time,action.force[left:right])
    q = action.orientation[left:right]
    query = np.linspace(time[0],time[-1],SETTINGS["evaluation_samples"])
    curve = interpolate(grid,smoothed,time,q[0].inv()*q,query)
    return curve,float(np.ptp(time))


def predict(curves, phase):
    group_means = np.stack([np.mean(traces,axis=0) for traces in curves.values()])
    mean = group_means.mean(axis=0)
    # Equal contribution from independent recording groups, including the two R fragments.
    pts = model.build_points(list(group_means))
    location = pts.mean(axis=0)
    scale = np.maximum(pts.std(axis=0),1e-6)
    gm = model.fit_gmm(
        (pts-location)/scale, SETTINGS["gmm_components"],
        regularization=SETTINGS["gmm_regularization"],max_iterations=SETTINGS["gmm_max_iterations"],
    )
    gmr, _ = model.gmr(gm,phase,location,scale)
    dmp = model.rollout_dmp(
        model.fit_dmp(gmr,basis_count=SETTINGS["dmp_bases"],ridge=SETTINGS["dmp_ridge"]),len(phase))
    return (mean,gmr,dmp),gm.iterations


def score(pred, truth):
    err = pred-truth
    orient = (Rotation.from_rotvec(pred[:,6:],degrees=True).inv()
              * Rotation.from_rotvec(truth[:,6:],degrees=True)).magnitude()
    return tuple(np.sqrt(np.mean(magnitudes**2)) for magnitudes in (
        err[:,0],np.linalg.norm(err[:,1:3],axis=1),
        np.linalg.norm(err[:,3:6],axis=1),np.rad2deg(orient)))


def phase_reference_rows(group, reference):
    mean,std,durations,shares=reference
    count=0
    elapsed=0.
    for index,(phase,num) in enumerate(zip(PHASES,SETTINGS["reference_phase_samples"],strict=True)):
        for phase_u in np.linspace(0,1,num,endpoint=(phase==PHASES[-1])):
            yield [group,count,phase,phase_u,elapsed+durations[index]*phase_u,
                   *mean[count],*std[count],*shares[index]]
            count+=1
        elapsed+=durations[index]


def write_csv(path,header,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run(input_dir, stage):
    reference,profiles,details,folds,summary,audit = {},{},[],[],[],[]
    phase=np.linspace(0,1,SETTINGS["evaluation_samples"])
    for group in GROUPS:
        actions=read_actions(input_dir/f"{group}_多通道动作.csv")
        reference[group]=full_reference(actions)
        observed={}
        for action in actions:
            sample=measured_contact(action)
            audit.append([group,action.label,action.recording,action.weight,
                          "included" if sample is not None else "excluded_no_jointly_measured_contact",
                          sample[1] if sample is not None else ""])
            if sample is not None:
                observed.setdefault(action.recording,[]).append((action.label,*sample))
        if len(observed)<3:
            raise ValueError(f"At least three measurement groups required: {group}")
        avg_per_method={key:[] for key in METHODS}
        profiles[group]=(
            phase,np.stack([np.mean([curve for _,curve,_ in items],axis=0) for items in observed.values()]))
        for held,test in observed.items():
            train={key:[curve for _,curve,_ in items] for key,items in observed.items() if key!=held}
            (mean,gmr,dmp),iterations=predict(train,phase)
            folds.append([group,held,len(train)," ".join(sorted(train)),iterations,
                          iterations>=SETTINGS["gmm_max_iterations"]])
            for key, pred in zip(METHODS,(mean,gmr,dmp),strict=True):
                assert np.isfinite(pred).all()
                current=[]
                for label,true,duration in test:
                    result=score(pred,true)
                    current.append(result)
                    details.append([group,held,label,key,duration,*result])
                avg_per_method[key].append(np.mean(current,axis=0))
        for method,group_errors in avg_per_method.items():
            values=np.asarray(group_errors)
            mean,std=values.mean(axis=0),values.std(axis=0,ddof=1)
            summary.append([group,method,len(values),sum(map(len,observed.values())),
                            *[v for pair in zip(mean,std,strict=True) for v in pair]])
    headers=["technique","sample_index","phase","phase_progress","nominal_time_s",
             *[f"{x}_mean" for x in CHANNELS],*[f"{x}_between_record_sd" for x in CHANNELS],
             *[f"{x}_fraction_in_phase" for x in FLAGS]]
    write_csv(stage/"完整动作参考曲线.csv",headers,
              (row for group in GROUPS for row in phase_reference_rows(group,reference[group])))
    write_csv(stage/"留一复现_逐条.csv",["technique","held_out_recording","action_id","method","measured_s",*METRICS],details)
    write_csv(stage/"留一复现_汇总.csv",["technique","method","independent_recordings","actions",
              *[f"{metric}_{stat}" for metric in METRICS for stat in ("mean","sd")]],summary)
    write_csv(stage/"纳入核对.csv",["technique","action_id","recording_group","weight","status","measured_contact_s"],audit)
    write_csv(stage/"交叉验证折.csv",["technique","held_out_recording","n_training_recordings",
              "training_recordings","gmm_iterations","gmm_hit_iteration_limit"],folds)
    write_figure(stage,reference,profiles)
    return reference,summary,folds


def write_figure(stage,reference,profiles):
    plt=model.plt
    model.configure_fonts()
    chinese = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if chinese.exists():
        model.font_manager.fontManager.addfont(chinese)
        plt.rcParams["font.family"] = "Heiti TC"
    fig,axes=plt.subplots(3,3,figsize=(11,8),layout="constrained")
    fig.suptitle("三种手法的参考曲线与实测带压段" if chinese.exists() else
                 "DF · S · R  |  Full references and measured contact audit",fontsize=15)
    for row,group in enumerate(GROUPS):
        mean,std,_,_=reference[group]
        phase,observed=profiles[group]
        position=np.linspace(0,1,len(mean))
        for j,(index,title) in enumerate(((0,"轴向力（N）" if chinese.exists() else "Axial load (N)"),(1,"Fx (N)"),(2,"Fy (N)"))):
            ax=axes[row,j]
            contact_ax=ax.inset_axes([.51,.55,.46,.39])
            ax.fill_between(position,mean[:,index]-std[:,index],mean[:,index]+std[:,index],
                            color="#3E7090",alpha=.16,linewidth=0)
            ax.plot(position,mean[:,index],color="#244B65",linewidth=1.65)
            for x in (40/200,161/200):
                ax.axvline(x,color="#8B949B",ls="--",lw=.8)
            for one in observed:
                contact_ax.plot(phase,one[:,index],color="#9E806B",alpha=.5,lw=.7)
            contact_ax.plot(phase,observed.mean(axis=0)[:,index],color="#A6562C",linewidth=1.25)
            contact_ax.set_xticks([])
            contact_ax.tick_params(labelsize=6,axis="y")
            prefix = "实测" if chinese.exists() else "Measured only"
            contact_ax.set_title(f"{prefix} · n={len(observed)}",fontsize=7)
            ax.set_title(f"{group}  {title}",loc="left",fontsize=10)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
            ax.set_xlim(0,1)
    fig.supxlabel("整段动作的归一化相位｜小窗仅显示实测带压段" if chinese.exists() else
                   "Normalized full-action phase · inset shows measured contact only")
    fig.savefig(stage/"三组参考曲线与实测带压段.png",dpi=155,facecolor="white")
    plt.close(fig)


def write_run_metadata(stage,input_dir,summary,folds):
    rel=lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    digest=lambda p: sha256(p.read_bytes()).hexdigest()
    d = dict(SETTINGS)
    d["inputs_sha256"]={rel(p):digest(p) for p in (input_dir/f"{g}_多通道动作.csv" for g in GROUPS)}
    d["software_sha256"]={rel(p):digest(p) for p in (Path(__file__).resolve(),MODEL_DIR/"train_formal_imitation.py")}
    d["environment"]={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__}
    d["random_seeds"]=[]
    (stage/"config.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    n=max(row[2] for row in summary)
    note=(
        "多手法离线基线\n\n"
        "完整参考曲线用于工程原型。按加力、带压、卸力三段分别归一化，再按录制权重平均。"
        "拟合值参与参考曲线，表内保留各阶段的拟合比例。相位标准差描述当前记录间的分散程度。\n"
        "误差评估只用轴向力、横向力、力矩和IMU均为实测的连续带压区段。"
        "每折留出一个独立原始录制。R06和R07同折，DF04和DF05无联合实测带压段。"
        "各折先算同一录制内各动作误差的均值，再对独立录制汇总。"
        "每种手法单独拟合。各模型和滤波参数固定，初始化为确定性设置。\n"
        "误差使用离线已知相位。顺筋沿用修复版逐条方向对齐，姿态相对于实测带压首帧。"
        "该误差适用于已知段的重建比较，不用于评价在线预测、毫米轨迹或人体效果。\n"
        "后续可用新采、独立且有空载标定的原始记录做外部测试。"
        "如要检验拟合数据增益，应先按录制划分，模板只从该折训练记录取样，并在同一实测测试集比较两种训练方案。\n"
        f"最大独立录制数 {n}。共 {len(folds)} 折，"
        f"GMM 到迭代上限 {sum(bool(f[-1]) for f in folds)} 折。\n"
    )
    (stage/"实验说明.txt").write_text(note,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=PROCESSED_DATA)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    dest=args.output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".pilot_",dir=dest.parent) as temp:
        stage=Path(temp)/"result"
        stage.mkdir()
        _,summary,folds=run(args.input.resolve(),stage)
        write_run_metadata(stage,args.input.resolve(),summary,folds)
        stage.rename(dest)
    print(dest)


if __name__=="__main__":
    main()
