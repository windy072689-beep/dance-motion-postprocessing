from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import base64
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "raw_videos" / "dance_jh.mp4"
NPZ = ROOT / "data" / "raw_keypoints" / "dance_jh.npz"
RAW_NPY = ROOT / "data" / "processed" / "dance_jh_raw.npy"
TARGET_NPY = ROOT / "data" / "processed" / "dance_jh_target.npy"
REFINED_NPY = ROOT / "data" / "processed" / "dance_jh_hips_full.npy"
REFINED_V2_NPY = ROOT / "data" / "processed" / "dance_jh_refined_v2.npy"
CONNECTIONS = [(11,12),(12,14),(14,16),(11,13),(13,15),(11,23),(12,24),(23,24),
               (23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32)]
BG, BONE, JOINT = "#f4f6f8", "#ef9b20", "#168aad"

def load_data():
    data = np.load(NPZ, allow_pickle=True)["data"]
    order = np.lexsort((data[:,1].astype(int), data[:,0].astype(int)))
    data = data[order]
    frames, starts = np.unique(data[:,0].astype(int), return_index=True)
    ends = np.r_[starts[1:], len(data)]
    poses = []
    for a,b in zip(starts, ends):
        rows = data[a:b]
        rows = rows[np.argsort(rows[:,1].astype(int))]
        if len(rows) != 33 or not np.array_equal(rows[:,1].astype(int), np.arange(33)):
            raise ValueError(f"프레임 {int(rows[0,0])}: 관절 0..32가 모두 있지 않습니다.")
        poses.append(rows[:,2:5].astype(np.float64))
    npz_raw = np.stack(poses)
    if RAW_NPY.exists():
        raw = np.load(RAW_NPY)
        if raw.shape != npz_raw.shape or not np.allclose(raw, npz_raw, atol=1e-7):
            print("raw.npy가 NPZ와 달라 NPZ에서 재구성한 좌표를 사용합니다.")
            raw = npz_raw
    else:
        print("raw.npy가 없어 NPZ에서 재구성한 좌표를 사용합니다.")
        raw = npz_raw
    basic = raw.copy()
    basic[:,:,1] = np.maximum(raw[:,:,1] - np.minimum(raw[:,31,1],raw[:,32,1])[:,None], 0)
    target_kind = "확인 불가"
    if TARGET_NPY.exists():
        target = np.load(TARGET_NPY)
        if target.shape == basic.shape and np.allclose(target,basic,atol=1e-7):
            target_kind = "교수님 기본 보정"
            basic = target
    old_refined = None
    if REFINED_NPY.exists():
        candidate = np.load(REFINED_NPY)
        if candidate.shape == basic.shape and np.isfinite(candidate).all():
            old_refined = candidate
    refined_v2 = None
    if REFINED_V2_NPY.exists():
        candidate = np.load(REFINED_V2_NPY)
        if candidate.shape == basic.shape and np.isfinite(candidate).all():
            refined_v2 = candidate
    return frames, [raw,basic,old_refined,refined_v2], target_kind

def span(a):
    lo, hi = float(np.min(a)), float(np.max(a))
    pad = max((hi-lo)*.06, .04)
    return lo-pad, hi+pad

class App:
    def __init__(self, png=None):
        self.frames, self.arrays, self.target_kind = load_data()
        _,basic,old_refined,refined_v2 = self.arrays
        self.available_modes = ["교수님 기본 보정"]
        if old_refined is not None: self.available_modes.append("기존 추가 보정")
        if refined_v2 is not None: self.available_modes.append("수정 후")
        self.mode = "수정 후" if refined_v2 is not None else ("기존 추가 보정" if old_refined is not None else "교수님 기본 보정")
        selected = {"교수님 기본 보정":basic,"기존 추가 보정":old_refined,"수정 후":refined_v2}[self.mode]
        self.set_sequences(selected)
        self.fps_cap = cv2.VideoCapture(str(VIDEO))
        self.last_video_frame = -1
        self.last_bgr = None
        self.photo_key = None
        if not self.fps_cap.isOpened(): raise RuntimeError(f"영상 열기 실패: {VIDEO}")
        self.fps = self.fps_cap.get(cv2.CAP_PROP_FPS)
        self.video_n = int(self.fps_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps <= 0: raise RuntimeError("MP4 FPS를 읽을 수 없습니다.")
        if np.any(self.frames >= self.video_n): raise ValueError("NPZ 프레임 번호가 MP4 길이를 벗어납니다.")
        allp = np.concatenate([a for a in self.arrays[1:] if a is not None], axis=0)
        self.xlim, self.zlim = span(allp[:,:,0]), span(allp[:,:,2])
        yvalues = np.r_[allp[:,:,1].ravel(), 0.0]
        self.ylim = span(yvalues)
        self.idx, self.playing = 0, False
        self.pose_items=[]
        self.layout_key=None
        self.root = tk.Tk()
        self.root.title("Dance video and 3D pose comparison")
        self.root.configure(bg=BG)
        self.root.geometry("1400x850")
        self.root.state("zoomed")
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.on_resize)
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=12, pady=7)
        self.play_btn = tk.Button(bar, text="재생", width=9, command=self.toggle)
        self.play_btn.pack(side="left", padx=3)
        tk.Button(bar,text="이전 자세",command=lambda:self.step(-1)).pack(side="left", padx=3)
        tk.Button(bar,text="다음 자세",command=lambda:self.step(1)).pack(side="left", padx=3)
        self.scale = tk.Scale(bar,from_=0,to=len(self.frames)-1,orient="horizontal",
                              showvalue=False,length=600,command=self.on_scale)
        self.scale.pack(side="left", padx=12)
        self.info = tk.Label(bar,text="",bg=BG,font=("Malgun Gothic",11))
        self.info.pack(side="left", padx=10)
        tk.Label(bar,text="비교 결과",bg=BG).pack(side="left",padx=(8,0))
        self.mode_var=tk.StringVar(value=self.mode)
        self.mode_menu=tk.OptionMenu(bar,self.mode_var,*self.available_modes,command=self.select_mode)
        self.mode_menu.pack(side="left",padx=3)
        tk.Button(bar,text="현재 비교 화면 PNG 저장",command=self.save_png).pack(side="left",padx=5)
        self.photo = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.update()
        self.root.after(500, self.toggle)
        print(f"poses={len(self.frames)}, video={self.fps:g} FPS / {self.video_n} frames, target={self.target_kind}")
        if png: self.save_png(Path(png))

    def pose_point(self, ax, ay, aw, ah, pts, view):
        horiz = pts[:,2] if view=="side" else pts[:,0]
        vert = pts[:,1]
        xl, yl = (self.zlim if view=="side" else self.xlim),self.ylim
        # Equal scale and fixed shared bounds; center unused area without per-frame fitting.
        scale = min((aw-35)/(xl[1]-xl[0]), (ah-50)/(yl[1]-yl[0]))
        cx, cy = ax+aw/2, ay+ah/2
        mx, my = (xl[0]+xl[1])/2, (yl[0]+yl[1])/2
        return cx+(horiz-mx)*scale, cy-(vert-my)*scale

    def build_layout(self,cw,ch):
        c=self.canvas; c.delete("all")
        self.pose_items=[]
        leftw=cw*0.30; rightx=leftw+cw*0.025
        rightw=cw-rightx-cw*0.012; gap=cw*0.012; pw=(rightw-gap)/2
        topy=ch*0.105; ph=ch*0.78
        c.create_text(cw*0.012,ch*0.035,anchor="nw",text="촬영 원본 영상",font=("Malgun Gothic",15,"bold"))
        self.video_item=c.create_image(leftw/2,ch*0.51,image=self.photo)
        for k,title in enumerate(["교수님 기본 보정",self.mode]):
            x=rightx+k*(pw+gap)
            c.create_text(x+pw/2,ch*0.035,text=title,font=("Malgun Gothic",12,"bold"))
            y=topy; view="front"
            c.create_rectangle(x,y,x+pw,y+ph,fill="white",outline="#cbd2d9")
            c.create_text(x+pw/2,y+14,text="정면",font=("Malgun Gothic",11,"bold"))
            _,yg=self.pose_point(x,y,pw,ph,np.array([[0.,0.,0.]]),view)
            c.create_line(x+12,float(yg[0]),x+pw-12,float(yg[0]),fill="#999",width=1)
            lines=[c.create_line(0,0,0,0,fill=BONE,width=3) for _ in CONNECTIONS]
            points=[c.create_oval(0,0,0,0,fill=JOINT,outline="") for _ in range(33)]
            self.pose_items.append((x,y,pw,ph,view,lines,points))
        self.status_item=c.create_text(cw*0.012,ch*0.955,anchor="nw",text="",font=("Malgun Gothic",12,"bold"))
        self.video_center=(leftw/2,ch*0.51)
        self.layout_key=(cw,ch)

    def render_poses(self,pose_i):
        for col,seq in enumerate(self.seq):
            pts=seq[pose_i]
            x,y,w,h,view,lines,points=self.pose_items[col]
            px,py=self.pose_point(x,y,w,h,pts,view)
            for line,(a,b) in zip(lines,CONNECTIONS):
                self.canvas.coords(line,px[a],py[a],px[b],py[b])
            for j,point in enumerate(points):
                r=3
                self.canvas.coords(point,px[j]-r,py[j]-r,px[j]+r,py[j]+r)

    def update(self):
        i=self.idx; frame=int(self.frames[i])
        if frame == self.last_video_frame:
            bgr=self.last_bgr
        else:
            if frame != self.last_video_frame + 1:
                self.fps_cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,bgr=self.fps_cap.read()
            if not ok: raise RuntimeError(f"영상 프레임 {frame} 디코딩 실패")
            self.last_video_frame=frame
            self.last_bgr=bgr
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2]
        maxw=max(240,int(self.canvas.winfo_width()*0.28))
        maxh=max(360,int(self.canvas.winfo_height()*0.82))
        scale=min(maxw/w,maxh/h); nw,nh=round(w*scale),round(h*scale)
        resized=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA)
        key=(frame,nw,nh)
        if key != self.photo_key:
            ok, png=cv2.imencode(".png",cv2.cvtColor(resized,cv2.COLOR_RGB2BGR))
            if not ok: raise RuntimeError("영상 프레임 PNG 변환 실패")
            self.photo=tk.PhotoImage(data=base64.b64encode(png).decode("ascii"), format="PNG")
            self.photo_key=key
        c=self.canvas
        cw=max(c.winfo_width(),900); ch=max(c.winfo_height(),600)
        if self.layout_key != (cw,ch):
            self.build_layout(cw,ch)
        self.canvas.itemconfig(self.video_item,image=self.photo)
        self.render_poses(i)
        sec=frame/self.fps
        self.canvas.itemconfig(self.status_item,text=f"자세 {i+1}/{len(self.frames)}   |   원본 프레임 {frame}   |   {sec:.3f}초")
        self.info.config(text=f"자세 {i+1}/{len(self.frames)}   |   원본 프레임 {frame}   |   {sec:.3f}초")
        self.scale.set(i)

    def on_resize(self, _event=None):
        if hasattr(self, "idx") and hasattr(self, "photo"):
            self.update()

    def on_scale(self,value):
        if hasattr(self,"idx"):
            self.idx=int(float(value)); self.update()
    def step(self,n):
        self.idx=(self.idx+n)%len(self.frames); self.update()
    def tick(self):
        if self.playing:
            self.step(1); self.root.after(max(1,round(1000/self.fps)),self.tick)
    def toggle(self):
        self.playing=not self.playing
        self.play_btn.config(text="일시정지" if self.playing else "재생")
        if self.playing:self.tick()
    def set_sequences(self, selected):
        basic = self.arrays[1]
        self.seq = [basic, selected]
    def select_mode(self,mode):
        self.mode=mode
        choices={"교수님 기본 보정":self.arrays[1],
                 "기존 추가 보정":self.arrays[2],
                 "수정 후":self.arrays[3]}
        selected=choices[mode]
        if selected is None:
            self.mode=self.mode_var.get()
            return
        self.set_sequences(selected)
        self.layout_key=None
        self.update()
    def save_png(self,path=None):
        if path is None:
            path=filedialog.asksaveasfilename(parent=self.root,initialdir=str(ROOT/"data"/"processed"),
                initialfile=f"dance_jh_comparison_pose_{self.idx+1:03d}.png",
                defaultextension=".png",filetypes=[("PNG image","*.png")])
            if not path:return
        self.root.update_idletasks()
        # Capture the canvas only: controls are excluded. Native Windows capture preserves Hangul labels.
        try:
            user32=ctypes.windll.user32; gdi=ctypes.windll.gdi32
            x,y=self.canvas.winfo_rootx(),self.canvas.winfo_rooty()
            w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
            # Win32 handles are pointer-sized on 64-bit Python.
            user32.GetDC.restype = ctypes.c_void_p
            gdi.CreateCompatibleDC.restype = ctypes.c_void_p
            gdi.CreateCompatibleBitmap.restype = ctypes.c_void_p
            gdi.SelectObject.restype = ctypes.c_void_p
            screen=user32.GetDC(0); mem=gdi.CreateCompatibleDC(screen)
            bmp=gdi.CreateCompatibleBitmap(screen,w,h); old=gdi.SelectObject(mem,bmp)
            gdi.BitBlt(mem,0,0,w,h,screen,x,y,0x00CC0020)
            class BIH(ctypes.Structure):
                _fields_=[("size",wintypes.DWORD),("width",wintypes.LONG),("height",wintypes.LONG),
                          ("planes",wintypes.WORD),("bitcount",wintypes.WORD),("compression",wintypes.DWORD),
                          ("sizeimage",wintypes.DWORD),("xppm",wintypes.LONG),("yppm",wintypes.LONG),
                          ("used",wintypes.DWORD),("important",wintypes.DWORD)]
            class BI(ctypes.Structure): _fields_=[("header",BIH),("colors",wintypes.DWORD*3)]
            bi=BI(); bi.header=BIH(ctypes.sizeof(BIH),w,h,1,32,0,w*h*4,0,0,0,0)
            buf=(ctypes.c_ubyte*(w*h*4))()
            gdi.GetDIBits(mem,bmp,0,h,ctypes.byref(buf),ctypes.byref(bi),0)
            arr=np.frombuffer(buf,dtype=np.uint8).reshape(h,w,4)[::-1,:,:3].copy()
            gdi.SelectObject(mem,old); gdi.DeleteObject(bmp); gdi.DeleteDC(mem); user32.ReleaseDC(0,screen)
            ok,encoded=cv2.imencode(".png",arr)
            if not ok: raise RuntimeError("PNG 인코딩 실패")
            Path(path).write_bytes(encoded.tobytes())
            print(f"Saved PNG: {path}")
        except Exception as exc:
            messagebox.showerror("PNG 저장 실패",str(exc),parent=self.root)

    def close(self):
        self.fps_cap.release(); self.root.destroy()
    def run(self): self.root.mainloop()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--png",help="초기 비교 화면 PNG를 저장할 경로")
    args=p.parse_args()
    App(args.png).run()

if __name__=="__main__": main()