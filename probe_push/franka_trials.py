"""Closed-loop perception and contact trials. All lengths and times in SI."""
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .contact_id import estimate
from .franka_scene import HZ, DT, HOME, K, T
from .franka_policy import CALIBRATION, PROBE, BUDGET, GOAL, Response, cases, identify, score


def glide(bench, start, end, duration, recorder, phase):
    steps = round(HZ*duration)
    contact = []
    for p in np.r_[np.linspace(0.,1.,steps+1)[1:], np.ones(36)]:
        f = bench.step(start + (end-start) * (3-2*p)*p*p)
        contact.append(f)
        if recorder:
            recorder.sample(phase, f)
    return np.array(contact)


def stroke(bench, origin, speed, directory, capture=True, probe=True, recorder=None):
    if directory is not None:
        directory.mkdir(exist_ok=True, parents=True)
    # The impact point is defined by two known half-widths. Approach ends 48 mm short.
    y = origin["y"]
    impact = origin["x"] - .050 - .012
    start = np.array([impact-.048, y, HOME[2]])
    approach = glide(bench, bench.tcp(), start, .40, recorder, "approach" if probe else "reposition")
    span = .078
    duration = round(HZ * np.pi * span / (2*speed))
    obs, forces, states = [], [], []
    seen_contact = False
    last = duration+round(.58*HZ)
    for k in range(last+1):
        if k:
            u = min(1.,k/duration)
            target = start + [span*.5*(1-np.cos(np.pi*u)),0.,0.]
            force = bench.step(target)
            forces.append(force)
            if recorder:
                recorder.sample("probe" if probe else "push", force)
        state = bench.truth()
        states.append([*state, *bench.block.get_velocities()[0], *bench.tcp(),
                       *bench.arm.get_dof_positions()[0,bench.order]])
        if capture and (k == last or k % (4 if probe else 24) == 0):
            det,rgb,depth = bench.observe()
            obs.append([k/HZ, *([np.nan]*4 if det is None else [det[s] for s in ("x","y","z","quality")])])
            if (k==0 or (not seen_contact and len(forces) and np.max(np.abs(forces))>.1)
                    or k == last):
                if len(forces) and np.max(np.abs(forces))>.1:
                    seen_contact = True
                Image.fromarray(rgb).save(directory / f"rgb_{k:03d}.png")
                np.savez_compressed(directory / f"frame_{k:03d}.npz",rgb=rgb,depth=depth,K=K,T=T)
    states,forces,obs = map(np.asarray, (states, forces, obs))
    if directory is None:
        return states, forces, obs
    np.savez_compressed(directory/"trace.npz",state=states, forces=forces, vision=obs,
                        approach=approach, speed=speed)
    print("stroke",speed,"dx",states[-1,:3]-states[0,:3],"peak",states[:,7].max(),
          "contact",forces.sum(0)/HZ,"observed",np.isfinite(obs[:,1]).sum() if obs.size else 0, flush=True)
    if obs.size:
        idx = np.rint(obs[:,0]*HZ).astype(int)
        print("max X error mm",np.nanmax(abs(1000*(obs[:,1]-states[idx,0]))),flush=True)
    return states, forces, obs


def trial(bench, out, params, speed):
    bench.reset(*params)
    origin = bench.observe(6)[0]
    print("origin",origin,flush=True)
    states, f, obs = stroke(bench,origin,speed,out/"probe")
    fit = estimate(obs[:,0],obs[:,1],np.maximum(f[:,0],0)*DT)
    print("ID",fit,flush=True)


def calibrate(bench, out):
    rng = np.random.default_rng(713)
    rows = []
    for env in range(24):
        x,y,m,mu = rng.uniform([.465,-.066,.145,.115],[.585,.066,.36,.315])
        for speed in (.4, .5, .62, .74, .86, 1.0, 1.15):
            bench.reset(x,y,m,mu)
            s,f,_ = stroke(bench,dict(x=x,y=y), speed, None, False)
            rows.append([x,y,m,mu,speed,s[-1,0]-s[0,0],s[:,7].max(),f[:,0].sum()/HZ,
                         np.linalg.norm(s[-1,7:10]),s[-1,1]-s[0,1]])
        print("CAL",env,round(m,3),round(mu,3),np.round(np.array(rows[-7:])[:,5],3),flush=True)
        np.savetxt(out/"calibration.csv",rows,delimiter=",",comments="",
                   header="x,y,mass,mu,speed,dx,peak_vx,impulse,final_speed,dy")


def episode(bench, directory, params, policy, model, recorder):
    directory.mkdir()
    bench.reset(*params)
    initial = bench.truth()[:2].astype(float).tolist()
    origin = bench.observe(6)[0]
    target = origin["x"] + GOAL if origin else None
    if recorder:
        recorder.target = target
        recorder.sample("locate", initial=True)
    fit, reason = None, ""
    actions, impulses = [], []
    obs = origin
    speed = PROBE
    s = None
    for i in range(BUDGET+1):
        if obs is None:
            reason = "lost slider"
            break
        if speed is None:
            break
        s, f, vision = stroke(bench, obs, speed, directory/f"stroke{i}", probe=i==0, recorder=recorder)
        actions.append(speed)
        impulses.append(float(np.maximum(f[:,0],0).sum()*DT))
        if impulses[-1] <= .001:
            reason = "missed contact"
            break
        if i == 0 and policy == "adaptive":
            try:
                fit = identify(vision, f)
            except ValueError as exc:
                reason = str(exc)
                break
            if recorder:
                recorder.fit = fit
                recorder.sample("identify", initial=True)
        obs = (dict(x=float(vision[-1,1]), y=float(vision[-1,2]))
               if np.isfinite(vision[-1,1:3]).all() else None)
        if obs is None:
            reason = "lost slider"
            break
        belief = (fit["mass_kg"],fit["mu"]) if fit else model.prior
        speed = model.choose(obs, target, belief, BUDGET-i)
    if recorder:
        recorder.sample("score", initial=True)
        recorder.close()
    end = bench.truth()[:2].astype(float).tolist()
    velocities = s[:,7:10] if s is not None else np.zeros((1,3))
    result = dict(policy=policy, params=list(params), initial=initial, end=end, target=target,
                  origin=origin, fit=fit, actions=actions, impulses=impulses, reason=reason,
                  **score(initial, end, velocities, impulses, reason))
    (directory/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("RESULT", directory.name, result["success"], reason, "err", np.round(result["error_mm"],2),
          "actions", np.round(actions,3), "fit", fit,flush=True)


def run(bench, out, job, calibration=None):
    if job == "calibrate":
        return calibrate(bench, out)
    sweep = (calibration or CALIBRATION).read_bytes().replace(b"\r\n", b"\n")
    (out/"calibration.csv").write_bytes(sweep)
    model = Response(out/"calibration.csv")
    plans = cases(job)
    fingerprint = hashlib.sha256(sweep).hexdigest()
    (out/"plan.json").write_text(json.dumps(dict(job=job, cases=plans, calibration=fingerprint, renders=bench.renders,
        hz=HZ, goal_m=GOAL, probe=PROBE, budget=BUDGET), indent=2)+"\n")
    recorder = None
    if job == "demo":
        from .franka_demo import DemoRecorder
        recorder = DemoRecorder(bench, out)
    for i, params in enumerate(plans):
        policies = ["adaptive"] if recorder else ["prior","adaptive"][::1 if i%2==0 else -1]
        for policy in policies:
            episode(bench, out/f"{i:02d}_{policy}", params, policy, model, recorder)
