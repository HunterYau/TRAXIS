"""Time/frequency set inversion, hierarchical ResUNet and local waveform refinement.

This network is independent of the compact baseline. No simulation, labels,
external pretrained weights, or future measurements enter forward().
"""
import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .information import OrderedStatistics,amplitude_summary,patch_clock,align_spectral
from .refinement import propose_regions
from .runtime import require_tensor


class GatedTCN(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.filter=nn.Conv1d(width,2*width,3,padding=dilation,dilation=dilation)
        self.mix=nn.Conv1d(width,width,1)
        self.norm=nn.GroupNorm(1,width)

    def forward(self,x):
        a,b=self.filter(x).chunk(2,1)
        return self.norm(x+self.mix(a.tanh()*b.sigmoid()))


class TimeFrequencyEncoder(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        w,e,p=config.accuracy_width,config.accuracy_embedding,config.accuracy_patch
        self.stems=nn.ModuleList([nn.Conv1d(2,w//4,k,padding=k//2) for k in (3,7,15,31)])
        self.raw_patch=nn.Linear(2*p,w)
        self.tcn=nn.Sequential(*[GatedTCN(w,d) for d in (1,2,4,8,16)])
        self.spectral=nn.ModuleList([nn.Sequential(nn.Conv1d(4*(n//2+1),w,1),nn.GELU(),nn.Conv1d(w,w,3,padding=1)) for n in config.accuracy_ffts])
        for n in config.accuracy_ffts:self.register_buffer(f"window_{n}",torch.hann_window(n))
        self.fuse=nn.Sequential(nn.Conv1d(w*4,e,1),nn.GELU(),nn.Conv1d(e,e,3,padding=1))
        if config.accuracy_version:
            self.amplitude_patch=nn.Linear(6,e)
            self.amplitude_global=nn.Sequential(nn.Linear(16,e),nn.GELU(),nn.Linear(e,e))
            self.ordered_pool=OrderedStatistics(e)

    def patch_features(self,wave):
        # FFT remains float32 even in explicitly requested downstream AMP.
        context=torch.autocast(device_type=wave.device.type,enabled=False) if self.config.accuracy_version<2 else nullcontext()
        with context:
            wave=wave.float();p=self.config.accuracy_patch
            n=math.ceil(wave.shape[-1]/p)
            padded=F.pad(wave,(0,n*p-wave.shape[-1]))
            multiscale=torch.cat([F.gelu(stem(padded)) for stem in self.stems],1)
            temporal=F.avg_pool1d(multiscale,p,p)+self.raw_patch(padded.unfold(-1,p,p).permute(0,2,1,3).flatten(2)).transpose(1,2)
            temporal=self.tcn(temporal)
            features=[temporal]
            for size,project in zip(self.config.accuracy_ffts,self.spectral):
                hop=size//4
                fft_wave=wave
                if self.config.accuracy_version>=2:
                    fft_wave=F.pad(wave,(0,(-wave.shape[-1])%hop))
                with torch.autocast(device_type=wave.device.type,enabled=False):
                    z=torch.stft(fft_wave.float().reshape(-1,fft_wave.shape[-1]),n_fft=size,hop_length=hop,
                                 window=getattr(self,f"window_{size}").float(),center=True,pad_mode="constant",return_complex=True)/math.sqrt(size)
                z=torch.view_as_real(z).reshape(len(wave),2,size//2+1,z.shape[-1],2).permute(0,1,2,4,3).flatten(1,3)
                projected=project(z)
                if self.config.accuracy_version>=2:
                    centers,_=patch_clock(wave.shape[-1],p,wave.device)
                    features.append(align_spectral(projected,hop,centers*wave.shape[-1]))
                else:features.append(F.interpolate(projected,size=n,mode="linear",align_corners=False))
            result=self.fuse(torch.cat(features,1)).transpose(1,2)
            if self.config.accuracy_version:
                patches=padded.unfold(-1,p,p)
                valid=(torch.arange(n*p,device=wave.device).reshape(n,p)<wave.shape[-1]).sum(-1).clamp_min(1)
                stats=torch.stack([patches.abs().sum(-1)/valid,
                                   (patches.square().sum(-1)/valid).clamp_min(1e-20).sqrt(),patches.abs().amax(-1)],-1)
                result=result+self.amplitude_patch(torch.log1p(stats).transpose(1,2).flatten(2))
                result=result+self.amplitude_global(amplitude_summary(wave))[:,None]
            return result

    def forward(self,wave):
        result=self.with_times(wave)
        return result[0],result[1]

    def with_times(self,wave):
        result=self.with_clock(wave)
        return result[:4]

    def with_clock(self,wave,features=None):
        features=self.patch_features(wave) if features is None else features
        def pool(count):
            # Never invent extra temporal cells on short debugging traces.
            count=min(count,features.shape[1])
            if self.config.accuracy_version>=2:
                centers,widths=patch_clock(wave.shape[-1],self.config.accuracy_patch,wave.device)
                return self.ordered_pool(features,count,centers,widths)
            if self.config.accuracy_version:
                value,time=self.ordered_pool(features,count)
            else:
                value=F.adaptive_avg_pool1d(features.transpose(1,2),count).transpose(1,2)
                time=(torch.arange(count,device=wave.device)+.5)[None].expand(len(wave),-1)/count
            return value,time,torch.ones_like(time)/count
        a,ta,wa=pool(self.config.accuracy_tokens);b,tb,wb=pool(self.config.accuracy_local_tokens)
        return a,b,ta,tb,wa,wb


class PatchPretrainer(nn.Module):
    def __init__(self,encoder,config):
        super().__init__();self.encoder=encoder;self.config=config
        self.decoder=nn.Sequential(nn.Linear(config.accuracy_embedding,config.accuracy_embedding),nn.GELU(),
                                   nn.Linear(config.accuracy_embedding,2*config.accuracy_patch))
        if config.accuracy_version>=2:self.pool_decoder=nn.Linear(config.accuracy_embedding,6)

    def forward(self,signals,generator):
        p=self.config.accuracy_patch;n=math.ceil(signals.shape[-1]/p)
        padded=F.pad(signals,(0,n*p-signals.shape[-1]))
        hidden=torch.rand(len(signals),n,generator=generator)<.4;hidden[:,0]=True
        hidden=hidden.to(signals.device)
        sample_mask=hidden.repeat_interleave(p,-1)[:,:signals.shape[-1]]
        masked=torch.where(sample_mask[:,None],0.,signals)
        features=self.encoder.patch_features(masked)
        prediction=self.decoder(features)
        target=padded.unfold(-1,p,p).permute(0,2,1,3).flatten(2)
        valid=(torch.arange(n*p,device=signals.device).reshape(n,p)<signals.shape[-1]).repeat(1,2)
        selected=hidden[:,:,None]&valid[None]
        loss=F.mse_loss(prediction[selected],target[selected])
        if self.config.accuracy_version>=2:
            # Supervise BOTH retained memories. Only hidden real samples are
            # targets; masked inputs (including FFT/amplitudes) contain no target.
            clock=self.encoder.with_clock(masked,features)
            for tokens in clock[:2]:
                count=tokens.shape[1];targets=[];known=[]
                for i in range(count):
                    start=(i*n//count)*p;end=min(((i+1)*n//count)*p,signals.shape[-1])
                    selected=sample_mask[:,start:end]
                    values=signals[:,:,start:end].float()
                    den=selected.sum(-1).clamp_min(1)[:,None]
                    mean=(values*selected[:,None]).sum(-1)/den
                    rms=((values.square()*selected[:,None]).sum(-1)/den).clamp_min(1e-20).sqrt()
                    peak=values.abs().masked_fill(~selected[:,None],-1).argmax(-1,keepdim=True)
                    peak=values.gather(-1,peak).squeeze(-1)
                    targets.append(torch.stack([mean.asinh(),rms.log1p(),peak.asinh()],-1).flatten(1))
                    known.append(selected.any(-1))
                target_stats=torch.stack(targets,1);valid_stats=torch.stack(known,1)
                loss=loss+.05*F.smooth_l1_loss(self.pool_decoder(tokens).float()[valid_stats],target_stats[valid_stats])
        return loss


class Res2D(nn.Module):
    def __init__(self,incoming,outgoing,dropout):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(incoming,outgoing,3,padding=1),nn.GroupNorm(1,outgoing),nn.GELU(),
                                nn.Dropout2d(dropout),nn.Conv2d(outgoing,outgoing,3,padding=1),nn.GroupNorm(1,outgoing))
        self.skip=nn.Conv2d(incoming,outgoing,1) if incoming!=outgoing else nn.Identity()
    def forward(self,x):return F.gelu(self.main(x)+self.skip(x))


class SpatialAttention(nn.Module):
    def __init__(self,e,heads,dropout,config=None):
        super().__init__();self.heads=heads;self.e=e;self.config=config
        self.q=nn.Linear(e,e);self.k=nn.Linear(e,e);self.v=nn.Linear(e,e);self.out=nn.Linear(e,e)
        self.norm=nn.LayerNorm(e)
        self.ff=nn.Sequential(nn.Linear(e,2*e),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*e,e))
        self.physical_gain=nn.Parameter(torch.tensor(-2.))
        self.phase_gain=nn.Parameter(torch.tensor(-2.))

    def forward(self,queries,tokens,valid,xy,context,times,velocities,phase_velocities,delays,velocity_valid,time_widths=None,time_origins=None):
        b,n,e=tokens.shape;h=self.heads;d=e//h
        keys=self.k(tokens).reshape(b,n,h,d).transpose(1,2)
        values=self.v(tokens).reshape(b,n,h,d).transpose(1,2)
        outputs=[]
        # Chunk queries only, not measurements: every valid acquired token can
        # contribute to every spatial cell; no top-k measurement shortcut.
        chunk=self.config.attention_query_chunk if self.config else 64
        for start in range(0,queries.shape[1],chunk):
            q=queries[:,start:start+chunk];points=xy[:,start:start+chunk]
            c=context
            x,y=points[:,:,0,None]*c[:,None,:,7],points[:,:,1,None]*c[:,None,:,8]
            path=torch.sqrt((x-c[:,None,:,0]*c[:,None,:,7]).square()+(y-c[:,None,:,1]*c[:,None,:,8]).square()+1e-15)
            path=path+torch.sqrt((x-c[:,None,:,2]*c[:,None,:,7]).square()+(y-c[:,None,:,3]*c[:,None,:,8]).square()+1e-15)
            expected=path/velocities[:,None].clamp_min(1.)+delays[:,None]
            bandwidth=(2./(c[:,:,4]*1e6).clamp_min(1.))[:,None]
            if self.config and self.config.accuracy_version>=2:
                if time_widths is None or time_origins is None:raise ValueError("version-2 attention requires per-record/token clock support")
                expected=path/velocities[:,None].clamp_min(1.)+(delays[:,None].double()-time_origins[:,None].double()).float()
                bandwidth=torch.maximum(bandwidth,time_widths[:,None])
            elif self.config and self.config.accuracy_version:
                # A token spans a time interval, not one exact arrival sample.
                span=(times.amax(1)-times.amin(1)).clamp_min(0)/self.config.accuracy_tokens
                bandwidth=torch.maximum(bandwidth,span[:,None,None])
            prior=-.5*((times[:,None]-expected)/bandwidth).square().clamp_max(16.)
            prior=torch.where(velocity_valid[:,None],prior,0.)*self.physical_gain.sigmoid()
            phase=2*math.pi*c[:,None,:,4]*1e6*path/phase_velocities[:,None].clamp_min(1.)
            prior=prior+torch.where((phase_velocities>0)[:,None],phase.cos(),0.)*self.phase_gain.sigmoid()
            if self.config and self.config.accuracy_version:
                prior=prior.clamp(-self.config.physics_bias_cap,self.config.physics_bias_cap)
            bias=prior[:,None].masked_fill(~valid[:,None,None],float("-inf"))
            projected=self.q(q).reshape(b,-1,h,d).transpose(1,2)
            from torch.nn.attention import sdpa_kernel,SDPBackend
            backend=self.config.attention_backend if self.config else "auto"
            policy=nullcontext() if backend=="auto" else sdpa_kernel({"math":SDPBackend.MATH,"flash":SDPBackend.FLASH_ATTENTION,"efficient":SDPBackend.EFFICIENT_ATTENTION}[backend])
            with policy:attended=F.scaled_dot_product_attention(projected,keys,values,attn_mask=bias,dropout_p=0.)
            outputs.append(attended.transpose(1,2).reshape(b,-1,e))
        x=self.norm(queries+self.out(torch.cat(outputs,1)))
        return x+self.ff(x)


class QuantitativeHeads(nn.Module):
    """Task-specific residual features after the shared spatial decoder."""
    def __init__(self,width,dropout):
        super().__init__()
        self.tasks=nn.ModuleList([nn.Sequential(Res2D(width,width,dropout),nn.Conv2d(width,n,1))
                                  for n in (1,2,1,1,1,1,1)])

    def forward(self,features):
        return torch.cat([task(features) for task in self.tasks],1)


class AccuracyReconstructor(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        w,e=config.accuracy_width,config.accuracy_embedding
        self.encoder=TimeFrequencyEncoder(config)
        self.geometry=nn.Sequential(nn.Linear(11,e),nn.GELU(),nn.Linear(e,e))
        self.material=nn.Sequential(nn.Linear(15,e),nn.GELU(),nn.Linear(e,e))
        self.time_embedding=nn.Sequential(nn.Linear(5,e),nn.GELU(),nn.Linear(e,e))
        self.query_embedding=nn.Sequential(nn.Linear(10,e),nn.GELU(),nn.Linear(e,e))
        self.null=nn.Parameter(torch.zeros(1,1,e))
        self.attention=nn.ModuleList([SpatialAttention(e,config.heads,config.dropout,config) for _ in (8,16,32)])
        self.local_attention=SpatialAttention(e,config.heads,config.dropout,config)
        if config.accuracy_version:self.amplitude_units=nn.Linear(2,e)
        # A full-resolution residual encoder supplies U-Net skip connections;
        # waveform attention is fused at each deep spatial scale.
        levels=int(math.log2(config.output_size//8))
        sizes=[config.output_size//2**i for i in range(levels+1)]
        schedule={512:max(8,w//4),256:max(8,w//2),128:w,64:2*w,32:3*w,16:4*w,8:4*w}
        channels=[schedule[n] for n in sizes]
        self.stem=Res2D(6,channels[0],config.dropout)
        self.down=nn.ModuleList([Res2D(channels[i],channels[i+1],config.dropout) for i in range(levels)])
        self.wave_project=nn.ModuleList([nn.Conv2d(e,ch,1) for ch in (4*w,4*w,3*w)])
        self.up=nn.ModuleList([Res2D(channels[i+1]+channels[i],channels[i],config.dropout) for i in reversed(range(levels))])
        self.head=QuantitativeHeads(channels[0],config.dropout)
        self.local_project=nn.Conv2d(e,w,1)
        self.local_refine=nn.Sequential(Res2D(channels[0]+w,w,config.dropout),Res2D(w,w,config.dropout),nn.Conv2d(w,8,1))
        nn.init.zeros_(self.local_refine[-1].weight);nn.init.zeros_(self.local_refine[-1].bias)

    @staticmethod
    def grid(size,batch,device,dtype):
        line=(torch.arange(size,device=device,dtype=dtype)+.5)/size
        y,x=torch.meshgrid(line,line,indexing="ij")
        return torch.stack([x,y],-1).reshape(1,size*size,2).expand(batch,-1,-1)

    def query(self,xy):
        return self.query_embedding(torch.cat([xy,torch.sin(2*math.pi*xy),torch.cos(2*math.pi*xy),
                                               torch.sin(4*math.pi*xy),torch.cos(4*math.pi*xy)],-1))

    def memory(self,obs):
        x,c,mask=obs["signals"],obs["context"],obs["observed"]
        if x.ndim!=4 or x.shape[2]!=2 or x.shape[-1]<64 or c.shape!=(*mask.shape,11) or mask.dtype!=torch.bool:
            raise ValueError("invalid accuracy observation shapes")
        x=torch.where(mask[...,None,None],x,0.);c=torch.where(mask[...,None],c,0.)
        physical=obs.get("physical_context")
        if physical is None or physical.shape!=(len(x),15):raise ValueError("explicit physical context/missingness required")
        require_tensor(torch.isfinite(physical).all(),"nonfinite physical context")
        require_tensor(torch.isfinite(x).all()&torch.isfinite(c).all(),"nonfinite acquired waveform/context")
        b,m,_,t=x.shape;flat=x.reshape(b*m,2,t)
        clock=obs.get("clock_s") if self.config.accuracy_version>=2 else None
        if clock is None:clock=torch.stack([c[:,:,5].double()*1e-6,c[:,:,6].double()*1e-3],-1)
        if clock.shape!=(b,m,2):raise ValueError("physical clock must match records")
        clock=torch.where(mask[:,:,None],clock,0.)
        require_tensor(torch.isfinite(clock).all()&((clock[:,:,0]>0)|(~mask)).all(),"invalid acquired physical clock")
        selected=None
        if self.config.accuracy_version>=2:
            selected=obs.get("valid_record_indices")
            if selected is None:selected=mask.flatten().nonzero().flatten()
            check=torch.zeros_like(mask.flatten()).index_fill(0,selected,True)
            require_tensor((check==mask.flatten()).all()&(mask.sum()==selected.numel()),"acquired record index/mask mismatch")
            flat=flat.index_select(0,selected)
        global_parts=[];local_parts=[];global_times=[];local_times=[];global_widths=[];local_widths=[]
        for start in range(0,len(flat),self.config.accuracy_record_chunk):
            block=flat[start:start+self.config.accuracy_record_chunk]
            if self.training and self.config.accuracy_checkpoint and t>=self.config.accuracy_checkpoint_min_samples:
                a,z,ta,tz,wa,wz=checkpoint(self.encoder.with_clock,block,use_reentrant=False)
            else:a,z,ta,tz,wa,wz=self.encoder.with_clock(block)
            global_parts.append(a);local_parts.append(z);global_times.append(ta);local_times.append(tz);global_widths.append(wa);local_widths.append(wz)
        def package(parts,times_parts,width_parts):
            if parts:
                value=torch.cat(parts);k=value.shape[1]
                pool_times=torch.cat(times_parts);pool_widths=torch.cat(width_parts)
            else:
                count=self.config.accuracy_tokens if parts is global_parts else self.config.accuracy_local_tokens
                k=min(count,math.ceil(t/self.config.accuracy_patch))
                value=torch.zeros(0,k,self.config.accuracy_embedding,device=x.device)
                pool_times=torch.zeros(0,k,device=x.device);pool_widths=pool_times
            if selected is not None:
                value=value.new_zeros(b*m,k,value.shape[-1]).index_copy(0,selected,value)
                pool_times=pool_times.new_zeros(b*m,k).index_copy(0,selected,pool_times)
                pool_widths=pool_widths.new_zeros(b*m,k).index_copy(0,selected,pool_widths)
            time=(torch.arange(k,device=x.device,dtype=x.dtype)+.5)/k
            frequency=c[:,:,4,None].expand(b,m,k)
            relative=pool_times.reshape(b,m,k).to(x.dtype)
            time_features=torch.stack([relative,relative.sin(),torch.cos(2*math.pi*relative),frequency,
                                       c[:,:,5,None].expand(b,m,k)],-1)
            value=value.reshape(b,m,k,-1)+self.geometry(c)[:,:,None]+self.material(physical)[:,None,None]+self.time_embedding(time_features)
            if self.config.accuracy_version:
                scale=obs.get("normalization_rms")
                units=torch.zeros(b,2,device=x.device)
                if scale is not None:
                    if scale.shape!=(b,):raise ValueError("invalid frozen normalization RMS shape")
                    require_tensor(torch.isfinite(scale).all()&(scale>0).all(),"invalid frozen normalization RMS")
                    units=torch.stack([scale.double().log().float(),torch.ones(b,device=x.device)],-1)
                value=value+self.amplitude_units(units)[:,None,None]
            tokens=value.reshape(b,m*k,-1)
            valid=mask[:,:,None].expand(b,m,k).reshape(b,-1)
            expanded_context=c[:,:,None].expand(b,m,k,11).reshape(b,-1,11)
            times=(c[:,:,6,None]*1e-3+relative*t*c[:,:,5,None]*1e-6).reshape(b,-1)
            if self.config.accuracy_version>=2:times=(relative*t*clock[:,:,0,None]).float().reshape(b,-1)
            def field(name,boolean=False):
                v=obs.get(name)
                if v is None:raise ValueError("explicit travel-time metadata and validity required")
                if v.shape!=mask.shape:raise ValueError("travel metadata must match the acquired mask")
                if self.config.physics_mode=="none" or not self.config.accuracy_travel_time:v=torch.zeros_like(v)
                v=torch.where(mask,v,0)
                require_tensor(torch.isfinite(v).all(),"nonfinite acquired travel metadata")
                return v[:,:,None].expand(b,m,k).reshape(b,-1)
            velocities=field("group_velocity_m_s");phases=field("phase_velocity_m_s");delays=field("packet_delay_s");vv=field("velocity_valid",True).bool()
            # A null token handles an empty acquired set, with no invented path.
            tokens=torch.cat([tokens,self.null.expand(b,-1,-1)],1)
            valid=torch.cat([valid,~mask.any(1,keepdim=True)],1)
            expanded_context=F.pad(expanded_context,(0,0,0,1));times=F.pad(times,(0,1))
            result=(tokens,valid,expanded_context,times,F.pad(velocities,(0,1)),F.pad(phases,(0,1)),F.pad(delays,(0,1)),F.pad(vv,(0,1)))
            if self.config.accuracy_version>=2:
                widths=(pool_widths.reshape(b,m,k)*t*clock[:,:,0,None]).float().reshape(b,-1)
                origins=clock[:,:,1,None].expand(b,m,k).reshape(b,-1)
                result=(*result,F.pad(widths,(0,1)),F.pad(origins,(0,1)))
            return result
        return package(global_parts,global_times,global_widths),package(local_parts,local_times,local_widths)

    def attend(self,module,query,xy,memory):
        return module(query,memory[0],memory[1],xy,*memory[2:])

    def refine_batched(self,features,raw,memory,obs,xy):
        b,_,size,_=raw.shape;device=raw.device;extent=self.config.roi_extent
        scores=raw[:,[3,0]].detach().sigmoid().float().cpu().numpy()
        counts=obs.get("record_counts_cpu")
        if counts is None:counts=obs["observed"].sum(1).detach().cpu()
        plates=obs.get("plate_xy_cpu")
        if plates is None:
            plates=torch.where(obs["observed"][:,:,None],obs["context"][:,:,7:9],0.).amax(1).detach().cpu()
        proposals=[];sizes=[]
        for i in range(b):
            picked=propose_regions(scores[i,0],scores[i,1],plates[i].tolist(),self.config.roi_count,self.config.roi_threshold,self.config.roi_min_separation_mm) if counts[i]>0 else []
            proposals.extend((i,(x+.5)/size,(y+.5)/size) for y,x,_,_ in picked);sizes.append(len(picked))
        if not proposals:return raw,torch.zeros_like(raw[:,:1])
        centers=torch.tensor(proposals,device=device,dtype=torch.float32)
        owner=centers[:,0].long();centers=centers[:,1:]
        n=len(proposals);points=(self.grid(16,n,device,torch.float32)-.5)*extent+centers[:,None]
        inside=((points>=0)&(points<=1)).all(-1);points=points.clamp(0,1)
        local=tuple(v.index_select(0,owner) for v in memory)
        z=(self.attend(self.local_attention,self.query(points),points,local)*inside[:,:,None]).transpose(1,2).reshape(n,-1,16,16)
        high=(self.grid(self.config.roi_size,n,device,torch.float32)-.5)*extent+centers[:,None]
        with torch.autocast(device_type=device.type,enabled=False):
            crop=F.grid_sample(features.index_select(0,owner).float(),high.reshape(n,self.config.roi_size,self.config.roi_size,2)*2-1,align_corners=False)
        z=F.interpolate(self.local_project(z),size=self.config.roi_size,mode="bilinear",align_corners=False)
        delta=self.local_refine(torch.cat([crop,z],1))
        inv=(xy.index_select(0,owner)-centers[:,None])/extent*2
        radial=(1-inv.abs()).clamp_min(0).prod(-1).reshape(n,1,size,size)
        with torch.autocast(device_type=device.type,enabled=False):placed=F.grid_sample(delta.float(),inv.reshape(n,size,size,2),align_corners=False)
        totals=[];weights=[];start=0
        for count in sizes:
            totals.append((placed[start:start+count]*radial[start:start+count]).sum(0,keepdim=True))
            weights.append(radial[start:start+count].sum(0,keepdim=True));start+=count
        weight=torch.cat(weights);return raw+torch.cat(totals)/weight.clamp_min(1.),(weight>0).float()

    def forward(self,obs):
        memory,local_memory=self.memory(obs)
        b=len(obs["signals"]);device=obs["signals"].device;dtype=obs["signals"].dtype
        h=obs["thickness_mm"].reshape(b,1,1,1)
        require_tensor(torch.isfinite(h).all()&(h>0).all(),"invalid plate thickness")
        size=self.config.output_size
        if size<32:raise ValueError("accuracy model output must be at least 32")
        maps=obs.get("physics_maps")
        if self.config.physics_mode=="none":maps=torch.zeros(b,4,size,size,device=device,dtype=dtype)
        if maps is None or maps.shape!=(b,4,size,size):raise ValueError("explicit acquired-only physics maps required")
        require_tensor(torch.isfinite(maps).all(),"nonfinite physics maps")
        if self.config.accuracy_version:
            maps=torch.cat([torch.tanh(maps[:,0:1]),maps[:,1:2].clamp(0,1),torch.tanh(maps[:,2:3]),maps[:,3:4].clamp(0,1)],1)
            if self.training and self.config.physics_dropout:
                keep=(torch.rand(b,1,1,1,device=device)>=self.config.physics_dropout)
                maps=maps*keep
        xy=self.grid(size,b,device,dtype)
        image=torch.cat([maps,xy.transpose(1,2).reshape(b,2,size,size)],1)
        # Encode at native resolution, with enough levels to reach 8x8.
        skips=[self.stem(image)]
        levels=int(math.log2(size//8))
        for i in range(levels):skips.append(self.down[i](F.avg_pool2d(skips[-1],2)))
        previous=None
        for i,n in enumerate((8,16,32)):
            points=self.grid(n,b,device,dtype);q=self.query(points)
            if previous is not None:q=q+F.interpolate(previous,size=n,mode="bilinear",align_corners=False).flatten(2).transpose(1,2)
            z=self.attend(self.attention[i],q,points,memory).transpose(1,2).reshape(b,-1,n,n)
            previous=z
            index=int(math.log2(size//n))
            # Width-scaled deep skips at 8/16/32 preserve all three wave maps.
            projected=self.wave_project[i](z)
            target=skips[index]
            if projected.shape[1]!=target.shape[1]:
                raise ValueError("accuracy decoder channel schedule requires configured native grid")
            skips[index]=target+projected
        features=skips[-1]
        for index in reversed(range(levels)):
            up_index=levels-1-index
            features=self.up[up_index](torch.cat([F.interpolate(features,size=skips[index].shape[-2:],mode="bilinear",align_corners=False),skips[index]],1))
        raw=self.head(features).float()
        global_raw=raw
        if self.config.roi_count and self.config.accuracy_version>=2:
            raw,coverage=self.refine_batched(features,raw,local_memory,obs,xy)
        elif self.config.roi_count:
            total=torch.zeros_like(raw);weight=torch.zeros_like(raw[:,:1])
            for sample in range(b):
                centers=raw[sample,3].sigmoid().detach()
                if self.config.accuracy_version:
                    if not obs["observed"][sample].any():continue
                    plate=obs["context"][sample,obs["observed"][sample]][:1,7:9]
                    plate=plate[0].detach().cpu().tolist()
                    proposals=propose_regions(centers.float().cpu().numpy(),raw[sample,0].sigmoid().detach().float().cpu().numpy(),plate,
                                              self.config.roi_count,self.config.roi_threshold,self.config.roi_min_separation_mm)
                    indices=[y*size+x for y,x,_,_ in proposals]
                else:
                    maxima=(centers==F.max_pool2d(centers[None,None],9,1,4)[0,0])&(centers>=self.config.roi_threshold)
                    scores=torch.where(maxima,centers,torch.full_like(centers,-1)).flatten()
                    _,chosen=torch.topk(scores,min(self.config.roi_count,scores.numel()))
                    indices=[index for index in chosen if scores[index]>=0]
                for index in indices:
                    cy=(index//size+.5)/size;cx=(index%size+.5)/size;extent=self.config.roi_extent
                    center_xy=torch.as_tensor([cx,cy],device=device,dtype=torch.float32)
                    points=self.grid(16,1,device,dtype)
                    points=(points-.5)*extent+center_xy[None,None]
                    inside=((points>=0)&(points<=1)).all(-1)
                    points=points.clamp(0,1);q=self.query(points)
                    local=tuple(v[sample:sample+1] for v in local_memory)
                    z=(self.attend(self.local_attention,q,points,local)*inside[:,:,None]).transpose(1,2).reshape(1,-1,16,16)
                    points_hi=self.grid(self.config.roi_size,1,device,dtype)
                    points_hi=(points_hi-.5)*extent+center_xy[None,None]
                    # Fixed (detached) proposal coordinates; interpolation and
                    # grid arithmetic stay FP32 under BF16/FP16 autocast.
                    with torch.autocast(device_type=device.type,enabled=False):
                        crop=F.grid_sample(features[sample:sample+1].float(),points_hi.float().reshape(1,self.config.roi_size,self.config.roi_size,2)*2-1,align_corners=False)
                    z=F.interpolate(self.local_project(z),size=self.config.roi_size,mode="bilinear",align_corners=False)
                    delta=self.local_refine(torch.cat([crop,z],1))
                    inv=(xy[sample:sample+1]-center_xy[None,None])/extent*2
                    radial=(1-inv.abs()).clamp_min(0).prod(-1).reshape(1,1,size,size)
                    with torch.autocast(device_type=device.type,enabled=False):
                        placed=F.grid_sample(delta.float(),inv.float().reshape(1,size,size,2),align_corners=False)
                    total[sample:sample+1]=total[sample:sample+1]+placed*radial
                    weight[sample:sample+1]=weight[sample:sample+1]+radial
            raw=raw+total/weight.clamp_min(1.)
        result=self.outputs(raw,h)
        global_outputs=self.outputs(global_raw,h)
        for key in ("depth_mm","footprint","conditional_depth_mm","boundary"):
            result["global_"+key]=global_outputs[key]
        if self.config.accuracy_version:
            for key in ("footprint_logits","center_logits","center","surrogate_center_logits","surrogate_center","alpha","beta","conditional_variance_mm2","aleatoric_variance_mm2"):
                result["global_"+key]=global_outputs[key]
            result["roi_coverage"]=(coverage if self.config.accuracy_version>=2 else (weight>0).float()) if self.config.roi_count else torch.zeros_like(raw[:,:1])
        return result

    @staticmethod
    def outputs(raw,h):
        raw=raw.float();h=h.float()
        p=raw[:,:1].sigmoid();a=F.softplus(raw[:,1:2])+.05;b=F.softplus(raw[:,2:3])+.05
        physical=a/(a+b)*h;mean=p*physical
        conditional_variance=h.square()*a*b/((a+b).square()*(a+b+1))
        variance=p*(conditional_variance+physical.square())-mean.square()
        return {"footprint_logits":raw[:,:1],"footprint":p,"alpha":a,"beta":b,"depth_mm":mean,"material_loss_mm":mean,
                "conditional_depth_mm":physical,"remaining_thickness_mm":h-mean,"conditional_remaining_thickness_mm":h-physical,
                "remaining_head_mm":raw[:,5:6].sigmoid()*h,"center_logits":raw[:,3:4],"center":raw[:,3:4].sigmoid(),
                "surrogate_center_logits":raw[:,4:5],"surrogate_center":raw[:,4:5].sigmoid(),
                "boundary_logits":raw[:,6:7],"boundary":raw[:,6:7].sigmoid(),"separation_logits":raw[:,7:8],
                "separation":raw[:,7:8].sigmoid(),"conditional_variance_mm2":conditional_variance,
                "aleatoric_variance_mm2":variance.clamp_min(0)}
