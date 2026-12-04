#!/usr/bin/env python3
"""Generate simulation references and run a local compliant-contact comparison."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
EXPERIMENT_ROOT = HERE.parents[1]
TEMPLATES = EXPERIMENT_ROOT / "01_数据" / "动作模板"
DEFAULT_CONFIG = EXPERIMENT_ROOT / "02_场景" / "仿真配置.json"
STAGES = ("approach", "loading", "loaded", "unloading", "clear")
POSITION = ("x_m","y_m")
LATERAL = ("Fx_N","Fy_N")
MOMENT = ("Mx_Nm","My_Nm","Mz_Nm")
QUATERNION = ("qw","qx","qy","qz")
CASE_LIST = (
    ("DF_fixed","DF","fixed","nominal"),
    ("S_straight","S","single","nominal"),
    ("R_nominal_fixed","R","fixed","nominal"),
    ("R_nominal_adaptive","R","adaptive","nominal"),
    ("R_drift_fixed","R","fixed","drift"),
    ("R_drift_adaptive","R","adaptive","drift"),
)
TEMPLATE_FILES = ("归一化整段参考.csv","归一化周期模板.csv","横向摆幅归一化_模板.csv")


@dataclass(frozen=True)
class Case:
    name: str
    time: np.ndarray
    stage: np.ndarray
    observed_cue: np.ndarray
    ground_phase: np.ndarray
    command_phase: np.ndarray
    period_estimate: np.ndarray
    force: np.ndarray
    xy_target: np.ndarray
    xy_oracle: np.ndarray
    lateral_ref: np.ndarray
    moment_ref: np.ndarray
    relative_quaternion: np.ndarray


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path,columns,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def smoothstep(s):
    return s*s*(3-2*s)


def rms(a,axis=None):
    return float(np.sqrt(np.mean(a*a if axis is None else np.sum(a*a,axis=axis))))


def interp(table,phase):
    grid,data=table
    return np.column_stack([np.interp(phase,grid,col) for col in data.T])


def table(rows,fields,phase_key="phase"):
    phase=np.array([float(r[phase_key]) for r in rows])
    matrix=np.array([[float(r[k]) for k in fields] for r in rows])
    if len(phase)<5 or np.any(np.diff(phase)<=0) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid phase-table fields: {fields}")
    return phase,matrix


def close_loop(phase,signal,unit_lateral=False):
    # Remove the end-to-start drift so adjacent cycles do not command a step.
    closed=signal-phase[:,None]*(signal[-1]-signal[0])
    if unit_lateral:
        closed-=np.trapezoid(closed,phase,axis=0)
        power=np.trapezoid(np.sum(closed**2,axis=1),phase)
        closed/=np.sqrt(power)
    return closed


def ramp(rows,loading):
    p,values=table(rows,("axial_ratio_mean",),"phase_progress")
    trend=values[:,0]
    start,finish=trend[0],trend[-1]
    if abs(finish-start)<.15:
        raise ValueError("Force profile cannot define a reliable ramp shape")
    progress=np.clip((trend-start)/(finish-start),0.,1.)
    progress=np.maximum.accumulate(progress)
    progress[0],progress[-1]=0.,1.
    p=(p-p[0])/(p[-1]-p[0])
    result=PchipInterpolator(p,progress,extrapolate=False)
    def profile(x):
        values=np.clip(result(x),0.,1.)
        values[0],values[-1]=0.,1.
        return values if loading else 1-values

    return profile


def get_templates(path):
    whole,cycles,swing=(read_csv(path/name) for name in TEMPLATE_FILES)
    result={}
    for group in ("DF","S","R"):
        all_phases=[row for row in whole if row["group"]==group]
        a=[row for row in all_phases if row["phase"]=="loading"]
        b=[row for row in all_phases if row["phase"]=="unloading"]
        c=[row for row in cycles if row["group"]==group]
        fields=("axial_ratio","Fx_ratio","Fy_ratio","Mx_per_base_m","My_per_base_m","Mz_per_base_m",
                "rx_deg","ry_deg","rz_deg")
        u,signal=table(c,fields)
        shape=None
        if group!="S":
            uz,xy=table([r for r in swing if r["group"]==group],("Fx_unit_swing","Fy_unit_swing"))
            shape=uz,close_loop(uz,xy,unit_lateral=True)
            signal=close_loop(u,signal)
            # Rotvec is relative to the start pose. Hold its first value at identity.
            signal[:,6:]-=signal[0,6:]
        else:
            signal[:,6:]-=signal[0,6:]
        result[group]=(ramp(a,True),ramp(b,False),(u,signal),shape)
    return result


def make_stages(cfg,motion):
    dt=cfg["sample_time_s"]
    durations=[cfg["approach_s"],cfg["loading_s"],motion["loaded_s"],
               cfg["unloading_s"],cfg["clear_s"]]
    if dt<=0 or any(d<=dt for d in durations):
        raise ValueError("Time step and stage durations must be positive")
    counts=np.ceil(np.array(durations)/dt-1e-10).astype(int)
    stage=np.repeat(STAGES,counts)
    local=np.concatenate([np.arange(n)*dt for n in counts])
    onset=counts[:2].sum()
    last=onset+counts[2]
    return np.arange(len(stage))*dt,stage,local,onset,last


def phase_clocks(t,period,cfg,case):
    if period<=0:
        raise ValueError("A periodic hand skill requires a positive period")
    dt=t[1]-t[0]
    drift=cfg["drift_fraction_at_end"] if case=="drift" else 0.
    true_period=period*(1+drift*t/t[-1])
    true=np.r_[0.,np.cumsum(dt/true_period[:-1])]
    arrivals=np.zeros(len(t),dtype=int)
    now=np.floor(true).astype(int)
    for marker in np.flatnonzero(np.diff(now,prepend=0)>0):
        arrival=marker+int(round(cfg["cue_delay_s"]/dt))
        if arrival<len(arrivals):
            arrivals[arrival]=now[marker]
    adaptive=np.zeros(len(t))
    estimate=np.full(len(t),period)
    seen_t,seen_i=0.,0
    history=period
    for i in range(1,len(t)):
        if arrivals[i]:
            cue_time=max(0.,t[i]-cfg["assumed_delay_s"])
            count=arrivals[i]-seen_i
            if count>0 and cue_time>seen_t:
                measured=(cue_time-seen_t)/count
                measured=np.clip(measured,period*cfg["period_min_relative"],period*cfg["period_max_relative"])
                alpha=cfg["period_update_weight"]
                history=(1-alpha)*history+alpha*measured
                seen_t,seen_i=cue_time,arrivals[i]
        estimate[i]=history
        speed=1/history
        follow=seen_i+(t[i]-seen_t)/history
        cap=cfg["max_frequency_correction_fraction"]*speed
        correction=np.clip(cfg["phase_correction_rate_per_s"]*(follow-adaptive[i-1]-dt*speed),-cap,cap)
        adaptive[i]=adaptive[i-1]+dt*(speed+correction)
    return true,t/period,adaptive,estimate,arrivals


def planar_path(group,phase,size):
    if group=="R":
        return size*np.column_stack([np.cos(2*np.pi*phase),np.sin(2*np.pi*phase)])
    if group=="DF":
        return size*np.column_stack([np.sin(2*np.pi*phase),np.zeros(len(phase))])
    return np.column_stack([np.zeros(len(phase)),-size*smoothstep(phase)])


def generate(name,group,policy,scenario,cfg,templ):
    definition=cfg["motions"][group]
    base=definition["base_force_N"]
    if base<=0 or definition["path_size_m"]<=0 or definition["lateral_rms_N"]<0:
        raise ValueError(f"Invalid configured parameters for {group}")
    t,stage,local,onset,stop=make_stages(cfg,definition)
    dt=cfg["sample_time_s"]
    loading,unloading,cyclic,swing=templ
    contact_t=t[onset:stop]-t[onset]
    phase_true=np.zeros(len(t))
    phase_cmd=phase_true.copy()
    periods=np.full(len(t),np.nan)
    arrivals=np.zeros(len(t),dtype=int)
    if group=="S":
        truth=np.clip(contact_t/contact_t[-1],0.,1.)
        clock=truth
    else:
        truth,fixed,adaptive,estimate,cues=phase_clocks(
            contact_t,definition["nominal_period_s"],cfg["phase"],scenario)
        clock=adaptive if policy=="adaptive" else fixed
        periods[onset:stop]=estimate if policy=="adaptive" else definition["nominal_period_s"]
        arrivals[onset:stop]=cues
    phase_true[onset:stop]=truth
    phase_true[stop:]=truth[-1]
    phase_cmd[onset:stop]=clock
    phase_cmd[stop:]=clock[-1]
    wrapped=phase_cmd if group=="S" else phase_cmd%1
    shape=interp(cyclic,wrapped)
    # Force envelope matches the actual first and last base values of each contact interval.
    goal=np.zeros(len(t))
    section=stage=="loaded"
    nominal=base*np.maximum(shape[:,0],0) if group=="DF" else np.full(len(t),base)
    goal[section]=nominal[section]
    masks=(stage=="loading",stage=="unloading")
    ramps=(loading(np.linspace(0,1,masks[0].sum())),unloading(np.linspace(0,1,masks[1].sum())))
    goal[masks[0]]=goal[onset]*ramps[0]
    goal[masks[1]]=goal[stop-1]*ramps[1]
    envelope=np.zeros(len(t))
    envelope[section]=1
    for mask,curve in zip(masks,ramps,strict=True):
        envelope[mask]=curve
    if swing is None:
        xy_force=base*shape[:,1:3]
    else:
        xy_force=definition["lateral_rms_N"]*interp(swing,wrapped)
    moment=base*shape[:,3:6]
    pose=envelope[:,None]*shape[:,6:]
    if group=="S":
        # The relative stroke orientation returns smoothly to the approach pose during unload.
        pose[:onset]=0
    attitude=Rotation.from_rotvec(pose,degrees=True).as_quat(canonical=True)[:,[3,0,1,2]]
    result=Case(name,t,stage,arrivals,phase_true,phase_cmd,periods,goal,
                planar_path(group,phase_cmd,definition["path_size_m"]),
                planar_path(group,phase_true,definition["path_size_m"]),
                envelope[:,None]*xy_force,envelope[:,None]*moment,attitude)
    assert np.all(np.diff(result.time)>0) and np.isfinite(result.force).all()
    assert np.all(result.force>=0) and result.force[0]==result.force[-1]==0
    assert np.max(np.abs(np.linalg.norm(attitude,axis=1)-1))<1e-12
    return result


def surface(xy,cfg):
    scale=2*np.pi/cfg["surface_wavelength_m"]
    return cfg["surface_amplitude_m"]*np.sin(scale*xy[0])*np.cos(scale*xy[1])


def track(case,cfg):
    dt=case.time[1]-case.time[0]
    pos=case.xy_target[0].copy()
    down=-cfg["clearance_m"]-cfg["surface_amplitude_m"]
    out=[]
    prev_depth=down+surface(pos,cfg)
    alpha=-np.expm1(-dt/cfg["planar_response_s"])
    for i,stage in enumerate(case.stage):
        before=pos.copy()
        pos+=alpha*(case.xy_target[i]-pos)
        velocity=(pos-before)/dt
        depth=down+surface(pos,cfg)
        depth_rate=(depth-prev_depth)/dt
        k,c=cfg["stiffness_N_per_m"],cfg["damping_N_s_per_m"]
        normal=max(0.,k*depth+c*depth_rate) if depth>=0 else 0.
        speed=np.linalg.norm(velocity)
        fxy=(cfg["friction_coefficient"]*normal*np.tanh(speed/cfg["friction_transition_m_per_s"])
             *velocity/max(speed,1e-12))
        target=case.force[i]
        out.append([*pos,-down,normal,*fxy])
        limit=cfg["normal_velocity_limit_m_per_s"]
        if stage=="approach":
            # Stay clear of the actual simulated surface rather than assuming it is at z=0.
            near_surface=-surface(pos,cfg)-cfg["approach_clearance_m"]
            updated=down+np.clip(near_surface-down,-dt*limit,dt*limit)
        elif stage=="clear":
            updated=max(-cfg["clearance_m"]-cfg["surface_amplitude_m"],down-dt*limit)
        else:
            velocity_n=np.clip(cfg["normal_gain_m_per_N_s"]*(target-normal),-limit,limit)
            updated=np.clip(down+dt*velocity_n,-cfg["clearance_m"],cfg["max_downward_m"])
        prev_depth=depth
        down=updated
    return np.asarray(out)


def write_reference(out,case):
    cols=["time_s","stage","command_phase","simulated_reference_phase","period_estimate_s",
          "observed_phase_cue","P_target_N","x_target_m","y_target_m",
          *[f"{a}_diagnostic" for a in LATERAL],*[f"{a}_diagnostic" for a in MOMENT],*QUATERNION]
    def rows():
        for i in range(len(case.time)):
            yield [f"{case.time[i]:.6f}",case.stage[i],f"{case.command_phase[i]:.8f}",
                   f"{case.ground_phase[i]:.8f}",
                   f"{case.period_estimate[i]:.8f}" if np.isfinite(case.period_estimate[i]) else "",
                   case.observed_cue[i],f"{case.force[i]:.8f}",
                   *[f"{x:.8f}" for x in (*case.xy_target[i],*case.lateral_ref[i],
                                        *case.moment_ref[i],*case.relative_quaternion[i])]]
    write_csv(out/f"{case.name}_参考.csv",cols,rows())


def metrics(case,actual):
    use=case.stage=="loaded"
    normal=actual[:,3]
    error=case.command_phase[use]-case.ground_phase[use]
    turning=360*((error+.5)%1-.5)
    track_xy=actual[use,:2]
    tail=normal[case.stage=="clear"][-1]
    return [case.name,int(use.sum()),rms(normal[use]-case.force[use]),
            float(np.max(normal)),float(tail),rms(track_xy-case.xy_target[use],axis=1)*1000,
            rms(track_xy-case.xy_oracle[use],axis=1)*1000,
            rms(turning),float(360*error[-1]),
            rms(actual[use,4:6]-case.lateral_ref[use],axis=1),
            np.count_nonzero(case.observed_cue)]


def figure(out,cases,actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    path=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if path.exists():
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"]="Heiti TC"
    plt.rcParams["axes.unicode_minus"]=False
    fixed=cases["R_drift_fixed"]
    moving=cases["R_drift_adaptive"]
    fig,axes=plt.subplots(2,2,figsize=(10,6.7),layout="constrained")
    fig.suptitle("R 揉｜简化接触仿真中的固定周期与自适应周期",fontsize=16)
    plot_f,plot_p,plot_xy,plot_fx=axes.flat
    plot_f.plot(fixed.time,fixed.force,"--",lw=1.5,c="#33495B",label="法向参考")
    for item,label,color in ((fixed,"固定周期","#6D8294"),(moving,"自适应周期","#B65A2F")):
        data=actual[item.name]
        use=item.stage=="loaded"
        plot_f.plot(item.time,data[:,3],lw=1.25,c=color,label=label)
        plot_p.plot(item.time[use],360*(item.command_phase[use]-item.ground_phase[use]),
                    lw=1.5,c=color,label=label)
        plot_xy.plot(data[use,0]*1000,data[use,1]*1000,lw=1.2,c=color,label=label)
    plot_fx.plot(moving.time,moving.lateral_ref[:,1],"--",lw=1.4,c="#33495B",label="Fy 模板")
    plot_fx.plot(moving.time,actual[moving.name][:,5],lw=1.3,c="#B65A2F",label="Fy 仿真接触")
    plot_f.set_title("法向力跟踪（N）",loc="left")
    plot_p.set_title("相对于模拟参考的累计相位误差（°）",loc="left")
    plot_xy.set_title("末端平面轨迹（mm）",loc="left")
    plot_xy.set_aspect("equal")
    plot_fx.set_title("切向力诊断对照（N）",loc="left")
    for panel in (plot_f,plot_p,plot_fx):
        panel.set_xlabel("时间（秒）")
    for panel in axes.flat:
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",alpha=.16)
        panel.legend(frameon=False,fontsize=8)
    fig.savefig(out/"R揉_仿真对照.png",dpi=155,facecolor="white")
    plt.close(fig)


def run(out,source,cfg,config,reference_only):
    template=get_templates(source)
    cases={name:generate(name,group,policy,scenario,cfg,template[group])
           for name,group,policy,scenario in CASE_LIST}
    references=out/"参考指令"
    references.mkdir()
    for case in cases.values():
        write_reference(references,case)
    meta={"reference_only":reference_only,
          "input_config":cfg,
          "simulation_model":"one compliant normal contact + planar first-order tracking + regularized sliding friction",
          "command_frame":"local contact frame, x/y position in m, positive P presses into target, relative quaternion wxyz",
          "friction_sign":"force applied by tool to surface in local +x/+y convention",
          "phase_observation":"synthetic external clock pulse, received with configured delay",
          "input_template_sha256":{name:sha256((source/name).read_bytes()).hexdigest() for name in TEMPLATE_FILES},
          "config_source_sha256":sha256(config.read_bytes()).hexdigest(),
          "runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"运行信息.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if reference_only:
        return
    actual={name:track(ref,cfg["contact"]) for name,ref in cases.items()}
    for name in actual:
        assert actual[name].shape==(len(cases[name].time),6) and np.isfinite(actual[name]).all()
        assert np.all(actual[name][:,3]>=0)
    write_csv(out/"仿真时序.csv",
              ["case","time_s","stage","x_actual_m","y_actual_m","z_actual_m","P_actual_N","Fx_applied_N","Fy_applied_N"],
              ([name,f"{t:.6f}",phase,*values] for name,ref in cases.items()
               for t,phase,values in zip(ref.time,ref.stage,actual[name],strict=True)))
    write_csv(out/"仿真指标.csv",
              ["case","loaded_samples","normal_rmse_N","peak_normal_N","final_normal_N",
               "commanded_path_tracking_rmse_mm","timed_oracle_path_rmse_mm","wrapped_phase_rmse_deg",
               "final_unwrapped_phase_error_deg","tangential_template_rmse_N","received_phase_pulses"],
              (metrics(ref,actual[name]) for name,ref in cases.items()))
    figure(out,cases,actual)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--templates",type=Path,default=TEMPLATES)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--references-only",action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix=".contact_sim_",dir=out.parent) as temp:
        stage=Path(temp)/"run"
        stage.mkdir()
        run(stage,args.templates.resolve(),cfg,args.config.resolve(),args.references_only)
        stage.rename(out)
    print(out)


if __name__=="__main__":
    main()
