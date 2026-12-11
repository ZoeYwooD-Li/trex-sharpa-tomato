"""Drop-in Dataset using T-Rex's UNMODIFIED collate_fn.

Copy this and sharpa_core.py to qwen_vla/ in the official repository.
The prepared directory is an adapter manifest, not a fabricated LeRobot v3 dataset.
"""
from __future__ import annotations
import bisect, copy
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from qwen_vla.lerobot_dataset import TRexLeRobotDataset
from utils.lerobot_common import (KEY_HEAD,KEY_WRIST_R,KEY_WRIST_L,KEY_STATE,
                                 KEY_ACTION,KEY_ACTION_ABS,KEY_TACF6,DEFORM_KEYS)
try:
    from .sharpa_core import read_json, dense_column, action_chunk, DEFORM_SOURCE
except ImportError:
    from sharpa_core import read_json, dense_column, action_chunk, DEFORM_SOURCE

class SharpaDataset(TRexLeRobotDataset):
    def __init__(self, config, processor, accelerator):
        self.config=config; self.processor=processor; self.accelerator=accelerator
        self.root=Path(config.lerobot_root)
        self.manifest=read_json(self.root/'manifest.json')
        self.all_episodes=self.manifest['episodes']
        self.stats_data=read_json(self.root/'stats_data.json')
        self.fps=30; self.action_dim=62
        if config.action_dim!=62 or config.action_chunk!=16:
            raise ValueError('Midtrain-compatible Sharpa adapter requires action_dim=62/action_chunk=16')
        if bool(getattr(config,'use_robot_state',0)):
            raise ValueError('This adapter launch uses use_robot_state=0; tracking-error noise has not been calibrated')
        self.image_size=tuple(config.image_size) if getattr(config,'image_size',None) else None
        self.use_flare=bool(getattr(config,'use_flare',0))
        self.n_flare_steps=int(getattr(config,'n_flare_steps',0)) if self.use_flare else 0
        self.flare_stride=int(getattr(config,'flare_frame_stride',1))
        for name in ('use_tactile_vec','use_tactile_deform','use_tactile_vqvae','use_robot_state'):
            setattr(self,name,bool(getattr(config,name,0)))
        self.vqvae_window=int(getattr(config,'vqvae_window',16))
        self.rgb_aug_strength=float(getattr(config,'rgb_aug_strength',0.0))
        if not 0.0 <= self.rgb_aug_strength <= 0.5:
            raise ValueError(f'rgb_aug_strength must be in [0.0, 0.5], got {self.rgb_aug_strength}')
        self.val_windows_per_episode=int(getattr(config,'val_windows_per_episode',0))
        self._val_samples=None
        self._val_noise_seed=int(getattr(config,'seed',42))+100003
        self._is_train=True
        self.has_wrist=self.has_tactile=self.has_deform=True
        block=self.stats_data['rlbench']
        for prefix,key in [('action','action'),('state','state'),('tacf6','tactile_f6')]:
            for suffix,sub in [('mask','mask'),('min','q01'),('max','q99')]:
                setattr(self,prefix+'_'+suffix,np.asarray(block[key][sub]))
        self.te_mean=np.zeros(56,dtype=np.float32); self.te_std=np.zeros(56,dtype=np.float32)
        self._select([ep for ep in self.all_episodes if ep['split']=='train'])

    def _select(self, episodes):
        self.episodes=episodes; self.ends=np.cumsum([ep['length'] for ep in episodes]).tolist()
        self._numeric=OrderedDict(); self._parquets=OrderedDict()
        self._groups=OrderedDict(); self._videos=OrderedDict()

    def __getstate__(self):
        state=self.__dict__.copy()
        for name in ('_numeric','_parquets','_groups','_videos'):state[name]=OrderedDict()
        return state

    @staticmethod
    def _keep(cache,key,value,limit,release=False):
        cache[key]=value; cache.move_to_end(key)
        while len(cache)>limit:
            _,old=cache.popitem(last=False)
            if release:old.release()
        return value

    def __len__(self):
        if self._val_samples is not None:
            return len(self._val_samples)
        return self.ends[-1] if self.ends else 0

    def _arrays(self, ep):
        key=ep['numeric']
        if key not in self._numeric:
            with np.load(self.root/key) as blob:
                self._keep(self._numeric,key,{k:blob[k] for k in blob.files},2)
        self._numeric.move_to_end(key)
        return self._numeric[key]

    def _deforms(self, ep, frame):
        path=ep['parquet']
        if path not in self._parquets:
            pf=pq.ParquetFile(path)
            ends=np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]).tolist()
            self._keep(self._parquets,path,(pf,ends),2)
        self._parquets.move_to_end(path)
        pf,ends=self._parquets[path]; rg=bisect.bisect_right(ends,frame)
        offset=frame-(ends[rg-1] if rg else 0); key=(path,rg)
        if key not in self._groups:
            table=pf.read_row_group(rg,columns=DEFORM_SOURCE)
            self._keep(self._groups,key,[dense_column(table[k],np.uint8) for k in DEFORM_SOURCE],2)
        self._groups.move_to_end(key)
        return {k:torch.from_numpy(np.array(a[offset],copy=True)).unsqueeze(0).float()/255.
                for k,a in zip(DEFORM_KEYS,self._groups[key])}

    def _video_frames(self,path,indices):
        if path not in self._videos:
            cap=cv2.VideoCapture(path)
            if not cap.isOpened():raise OSError(f'Cannot open RGB video: {path}')
            self._keep(self._videos,path,cap,6,release=True)
        self._videos.move_to_end(path);cap=self._videos[path];frames={}
        for index in sorted(set(indices)):
            if round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=index:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):raise OSError(f'Cannot seek {path}:{index}')
            ok,frame=cap.read()
            if not ok:raise OSError(f'Missing RGB frame {path}:{index}')
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            frames[index]=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255.
        return [frames[i] for i in indices]

    @staticmethod
    def _augment_rgb(tensor: torch.Tensor, strength: float) -> torch.Tensor:
        """Photometric-only RGB augmentation (brightness/contrast/saturation/WB).

        Applies a single sampled color transform across all leading dimensions
        (e.g. [1 + n_flare_steps, 3, H, W]) so FLARE future head frames stay
        photometrically consistent with the current head frame while preserving
        exact 3D pixel geometry (no crop/flip/rotation).
        """
        if strength <= 0.0:
            return tensor
        s = float(strength)
        # Uniform factors in [1-s, 1+s] using torch RNG (seeded per worker).
        u = torch.empty(6, dtype=torch.float32).uniform_(-1.0, 1.0)
        brightness = 1.0 + s * float(u[0])
        contrast = 1.0 + s * float(u[1])
        saturation = 1.0 + s * float(u[2])
        wb = (1.0 + 0.5 * s * u[3:6]).view(*([1] * (tensor.ndim - 3)), 3, 1, 1)

        x = tensor * brightness
        mean = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean) * contrast + mean
        luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype, device=x.device).view(
            *([1] * (tensor.ndim - 3)), 3, 1, 1
        )
        gray = (x * luma_w).sum(dim=-3, keepdim=True)
        x = (x - gray) * saturation + gray
        x = x * wb.to(dtype=x.dtype, device=x.device)
        return x.clamp_(0.0, 1.0)

    def __getitem__(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        if self._val_samples is not None:
            ei,frame=self._val_samples[index]
        else:
            ei=bisect.bisect_right(self.ends,index)
            frame=index-(self.ends[ei-1] if ei else 0)
        ep=self.episodes[ei]
        start,end=next((a,b) for a,b in ep['segments'] if a<=frame<b)
        data=self._arrays(ep)
        hist=np.maximum(frame-np.arange(self.vqvae_window-1,-1,-1),start)
        desired=[frame]+[frame+(k+1)*self.flare_stride for k in range(self.n_flare_steps)]
        future=[min(i,end-1) for i in desired]
        head_imgs=torch.stack(self._video_frames(ep['videos']['head'],future))
        wrist_r_img=self._video_frames(ep['videos']['wrist_right'],[frame])[0]
        wrist_l_img=self._video_frames(ep['videos']['wrist_left'],[frame])[0]
        if self._is_train and self.rgb_aug_strength > 0.0:
            head_imgs=self._augment_rgb(head_imgs, self.rgb_aug_strength)
            wrist_r_img=self._augment_rgb(wrist_r_img, self.rgb_aug_strength)
            wrist_l_img=self._augment_rgb(wrist_l_img, self.rgb_aug_strength)
        domain_str=ep.get('domain')
        if domain_str is None:
            domain_str='sim' if 'sim_' in str(ep.get('source_root','')) or str(ep.get('group','')).startswith('sim_') else 'real'
        item={KEY_ACTION:torch.from_numpy(action_chunk(data,frame,end)),
              KEY_STATE:torch.from_numpy(data['state'][frame]),
              KEY_ACTION_ABS:torch.from_numpy(data['action_abs'][frame]),
              KEY_TACF6:torch.from_numpy(data['f6'][hist].copy()),
              KEY_HEAD:head_imgs,
              KEY_HEAD+'_is_pad':torch.tensor([i>=end for i in desired]),
              KEY_WRIST_R:wrist_r_img,
              KEY_WRIST_L:wrist_l_img,
              'task':ep['task'],
              '_domain_id':1 if domain_str=='sim' else 0,
              '_sample_key':(ei,int(frame))}
        if self.use_tactile_deform:item.update(self._deforms(ep,frame))
        return item

    def collate_fn(self, batch):
        if self._is_train:
            return super().collate_fn(batch)
        # Fixed flow-matching noise for validation so every val_step compares identical (t, eps, ahat_noise).
        domain_ids=torch.tensor([int(x.get('_domain_id',0)) for x in batch],dtype=torch.long)
        sample_keys=tuple(x.get('_sample_key',(i,0)) for i,x in enumerate(batch))
        acc=self._val_noise_seed
        for ei,fr in sample_keys:
            acc=((acc*1315423911)^(int(ei)*2654435761)^int(fr)) & 0x7fffffff
        batch_seed=acc
        rng_state=torch.get_rng_state()
        try:
            torch.manual_seed(batch_seed)
            out=super().collate_fn(batch)
            out['val_ahat_noise']=torch.randn_like(out['noisy_actions'])
        finally:
            torch.set_rng_state(rng_state)
        out['val_domain_ids']=domain_ids
        return out

    @staticmethod
    def _build_stratified_val_samples(episodes, windows_per_episode):
        per_ep=[]
        for ei,ep in enumerate(episodes):
            valid=[f for a,b in ep['segments'] for f in range(a,b)]
            if not valid:
                continue
            m=min(len(valid),int(windows_per_episode))
            idxs=np.linspace(0,len(valid)-1,m,dtype=int)
            per_ep.append([(ei,int(valid[k])) for k in idxs])
        # Interleave episodes round-robin so every prefix spans ALL held-out recordings.
        samples=[]
        max_len=max((len(v) for v in per_ep),default=0)
        for slot in range(max_len):
            for seq in per_ep:
                if slot < len(seq):
                    samples.append(seq[slot])
        return samples

    def create_val_split(self,val_ratio=.05,seed=42):
        # Split is fixed BEFORE normalization during prepare. Never split frames.
        expected=self.manifest['config'].get('val_ratio',.05)
        if abs(val_ratio-expected)>1e-9 or seed!=self.manifest['seed']:
            raise ValueError(f'Use the prepared split: --val_ratio {expected} --seed {self.manifest["seed"]}')
        episodes=[ep for ep in self.all_episodes if ep['split']=='val']
        if not episodes:raise ValueError('Prepared manifest has no validation sources')
        val=copy.copy(self);val._is_train=False;val._select(episodes)
        if self.val_windows_per_episode > 0:
            val._val_samples=self._build_stratified_val_samples(episodes,self.val_windows_per_episode)
        else:
            val._val_samples=None
        n_real=sum(1 for e in episodes if e.get('domain','real')!='sim')
        n_sim=len(episodes)-n_real
        extra=f', stratified={len(val._val_samples)} fixed windows ({self.val_windows_per_episode}/ep)' if val._val_samples is not None else ''
        self.accelerator.print(
            f'[Sharpa] {len(self.episodes)} train / {len(episodes)} val episodes '
            f'(val: {n_real} real + {n_sim} sim{extra}), grouped by source recording')
        return val
