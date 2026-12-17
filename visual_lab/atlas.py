"""RTX image formation for the calibrated visual dynamics dataset."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor

from .spec import SHAPES, COLORS

GRID, W, H = 8, 256, 144
PITCH = .6/W
WIDTH, HEIGHT = W*GRID,H*GRID
TICKS=np.r_[0,1,2,3,np.arange(6,121,3)]
OFFSETS=np.array([((i%GRID-3.5)*W*PITCH,(3.5-i//GRID)*H*PITCH) for i in range(64)])
K=np.array([[WIDTH,0,(WIDTH-1)/2],[0,WIDTH,(HEIGHT-1)/2],[0,0,1.]],float)
T=np.diag([1.,-1.,-1.,1.])
T[2,3]=.12+WIDTH*PITCH


def studio(stage):
    mats = []
    for i,color in enumerate([*COLORS,(.065,.095,.12)]):
        mat=UsdShade.Material.Define(stage,f"/World/Looks/Paint{i}")
        sh=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild("Shader"))
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,color)))
        sh.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.75)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),"surface")
        mats.append(mat)
    table=UsdGeom.Cube.Define(stage,"/World/Table")
    table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set(Gf.Vec3d(0,0,.08))
    table.AddScaleOp().Set(Gf.Vec3f(6,4,.04))
    UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(mats[-1])
    ops=[]
    for i in range(GRID**2):
        for j,(kind,hx,hy) in enumerate(SHAPES):
            path=f"/World/Body_{i}_{j}"
            if kind:
                g=UsdGeom.Cube.Define(stage,path)
                g.CreateSizeAttr(1.)
            else:
                g=UsdGeom.Cylinder.Define(stage,path)
                g.CreateRadiusAttr(float(hx))
                g.CreateHeightAttr(.02)
                g.CreateAxisAttr("Z")
            ops.append((g.AddTranslateOp(),g.AddRotateZOp()))
            if kind:
                g.AddScaleOp().Set(Gf.Vec3f(float(2*hx),float(2*hy),.02))
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[j])
    UsdLux.DomeLight.Define(stage,"/World/Dome").CreateIntensityAttr(680.)
    key=UsdLux.DistantLight.Define(stage,"/World/Key")
    key.CreateIntensityAttr(930.)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-18,30,0))
    cam=UsdGeom.Camera.Define(stage,"/World/Top")
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(20.*HEIGHT/WIDTH)
    cam.CreateFocalLengthAttr(20.)
    cam.CreateClippingRangeAttr((.01,10.))
    cam.AddTranslateOp().Set(Gf.Vec3d(0,0,float(T[2,3])))
    return ops


def pose(ops,states):
    xy=states[:,:,:2]+OFFSETS[:,None,:]
    with Sdf.ChangeBlock():
        for (translate,turn),(x,y),angle in zip(ops,xy.reshape(-1,2),states[:,:,4].ravel()):
            translate.Set(Gf.Vec3d(float(x),float(y),.11))
            turn.Set(float(np.degrees(angle)))


def render(data,out,smoke,passes):
    world=World(stage_units_in_meters=1.,device="cpu",backend="numpy")
    ops=studio(omni.usd.get_context().get_stage())
    world.reset()
    camera=CameraSensor("/World/Top",resolution=(HEIGHT,WIDTH),
                        annotators=["rgb","distance_to_image_plane"])
    for _ in range(16):
        world.render()
    np.savez(out/"calibration.npz",K=K,T=T,offsets=OFFSETS,ticks=TICKS,
             size=[W,H],passes=passes)
    splits=[("train",128),("val",64),("test",128)]
    if not smoke and (data/"confirm.npz").exists():
        splits=[("confirm",128)]
    for name,count in ([("smoke",64)] if smoke else splits):
        if smoke:
            state=np.zeros((64,2,4,6))
            state[:,:,:,0]=[-.15,-.05,.05,.15]
            state[:,1,:,1]=.045
            state[:,:,:,4]=np.linspace(0,np.pi,64)[:,None,None]
        else:
            with np.load(data/f"{name}.npz") as source:
                state=source["state"][:count]
            if len(state)!=count:
                raise ValueError(f"Need {count} scenes in {name}")
            (out/f"{name}.sha256").write_text(hashlib.sha256((data/f"{name}.npz").read_bytes()).hexdigest())
        for base in range(0,count,64):
            dest=out/f"{name}_{base:03d}"
            dest.mkdir()
            for t in ([0,1] if smoke else TICKS):
                pose(ops,state[base:base+64,t])
                for _ in range(passes+int(t==0)*2):
                    world.render()
                rgb=camera.get_data("rgb")[0].numpy()[:,:,:3].copy()
                z=camera.get_data("distance_to_image_plane")[0].numpy().reshape(HEIGHT,WIDTH)
                zmm=np.where(np.isfinite(z),np.rint(1000*z),0).clip(0,65535).astype(np.uint16)
                Image.fromarray(rgb).save(dest/f"rgb_{t:03d}.png",compress_level=2)
                Image.fromarray(zmm).save(dest/f"depth_{t:03d}.png",compress_level=2)
                if t%15==0 or smoke:
                    print(name,base,t,"top pixels",int((zmm==4800).sum()),flush=True)
