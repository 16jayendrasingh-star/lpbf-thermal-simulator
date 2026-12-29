"""Optional CuPy kernels for the V4 carrier backend with periodic lateral faces."""

from functools import cache

import numpy as np

from .flow3d import Grid


@cache
def kernels():
    import cupy as cp

    return cp.RawModule(
        code=r"""
    __device__ int neighbor(int i,int d,int direction,int nz,int ny,int nx){
        int s=d==0?nx*ny:(d==1?nx:1);
        int n=d==0?nz:(d==1?ny:nx);
        int coord=(i/s)%n+direction;
        if(coord>=0 && coord<n) return i+direction*s;
        return d==0?i:i-direction*(n-1)*s;
    }
    extern "C" __global__ void conduct(int nz,int ny,int nx,const double *m,const double *k,
                    const double *t,double *result){
        int i=blockDim.x*blockIdx.x+threadIdx.x;
        if(i>=nx*ny*nz) return;
        double u=0.;
        for(int d=0;d<3;++d)
            for(int r=-1;r<=1;r+=2){
                int j=neighbor(i,d,r,nz,ny,nx);
                u+=fmin(m[i],m[j])*.5*(k[i]+k[j])*(t[j]-t[i]);
            }
        result[i]=u;
    }
    extern "C" __global__ void advect(int nz,int ny,int nx,
              const double *m,const double *e,const double *v,double ratio,
              double *a,double *b,double *courant){
        int i=blockDim.x*blockIdx.x+threadIdx.x;
        int count=nx*ny*nz;
        if(i>=count) return;
        double u=0.,w=0.,out=0.;
        for(int d=0;d<3;++d){
            int l=neighbor(i,d,-1,nz,ny,nx), r=neighbor(i,d,1,nz,ny,nx);
            double qm=(l==i?0.:v[d*count+l])*ratio, qp=v[d*count+i]*ratio;
            int donor_l=qm>0?l:i, donor_r=qp>0?i:r;
            u+=qm*m[donor_l]-qp*m[donor_r];
            w+=qm*e[donor_l]-qp*e[donor_r];
            out+=fmax(qp,0.)-fmin(qm,0.);
        }
        a[i]=m[i]+u; b[i]=e[i]+w; courant[i]=out;
    }
    extern "C" __global__ void normals(int nz,int ny,int nx,
            const double *m,const double *t, double h, double *n,double *traction){
        int i=blockDim.x*blockIdx.x+threadIdx.x;
        int count=nx*ny*nz;
        if(i>=count) return;
        double g[3],tg[3],mag=0.,dot=0.;
        for(int d=0;d<3;d++){
            int l=neighbor(i,d,-1,nz,ny,nx),r=neighbor(i,d,1,nz,ny,nx);
            g[d]=(m[r]-m[l])/(2*h);
            tg[d]=(t[r]-t[l])/(2*h);
            mag+=g[d]*g[d];
        }
        mag=sqrt(mag);
        for(int d=0;d<3;d++){
            g[d]/=fmax(1.,mag);
            n[count*d+i]=g[d];
            dot+=tg[d]*g[d];
        }
        for(int d=0;d<3;d++) traction[count*d+i]=-3.7e-4*(tg[d]-dot*g[d])*mag;
    }
    extern "C" __global__ void pressure(int nz,int ny,int nx,
            const double *n,const double *recoil, double h, double *p){
        int i=blockDim.x*blockIdx.x+threadIdx.x;
        int count=nx*ny*nz;
        if(i>=count) return;
        double curvature=0.;
        for(int d=0;d<3;d++){
            int l=neighbor(i,d,-1,nz,ny,nx),r=neighbor(i,d,1,nz,ny,nx);
            curvature-=(n[d*count+r]-n[d*count+l])/(2*h);
        }
        p[i]=recoil[i]+1.8*curvature;
    }
    extern "C" __global__ void forces(int nz,int ny,int nx,
            const double *p, const double *traction,const double *m,const double *t,
            double h,double rho,double ts,double tl,double *force,double *drag){
        int i=blockDim.x*blockIdx.x+threadIdx.x;
        int count=nx*ny*nz;
        if(i>=count) return;
        double a=m[i]*fmax(0.,fmin(1.,(tl-t[i])/(tl-ts)));
        for(int d=0;d<3;d++){
            int q=i+d*count, j=neighbor(i,d,1,nz,ny,nx);
            double b=m[j]*fmax(0.,fmin(1.,(tl-t[j])/(tl-ts)));
            drag[q]=1.e8*fmax(a,b);
            force[q]=((p[i]+p[j])*(m[j]-m[i])/h+traction[q]+traction[j+d*count])/(2*rho);
        }
    }
    extern "C" __global__ void predict(int nz,int ny,int nx,
              const double *v,const double *force,const double *drag,
              double dt,double h,double nu,double *answer){
        int q=blockDim.x*blockIdx.x+threadIdx.x;
        int count=nx*ny*nz;
        if(q>=3*count) return;
        int i=q%count,d=q/count;
        int p=neighbor(i,d,1,nz,ny,nx);
        double rate=force[q],u=v[q];
        for(int j=0;j<3;++j){
            int l=neighbor(i,j,-1,nz,ny,nx),r=neighbor(i,j,1,nz,ny,nx);
            int pl=neighbor(l,d,1,nz,ny,nx);
            double left=v[d*count+l],right=v[d*count+r];
            double a=l==i?0.:.5*(v[j*count+l]+v[j*count+pl]);
            double b=r==i?0.:.5*(v[j*count+i]+v[j*count+p]);
            double lap=left+right-2*u;
            if(j==0 && d==0 && l==i) lap-=u;
            rate+=(nu/h*lap-(b*(b>0.?u:right)-a*(a>0.?left:u)))/h;
        }
        answer[q]=(u+dt*rate)/(1.+dt*drag[q]);
    }
    """,
        options=("--fmad=false",),
    )


class DeviceGrid(Grid):
    """Solver fields stay on the device between laser steps."""

    def _launch(self, name, *arrays, components=1):
        n = int(np.prod(self.shape)) * components
        if any(
            isinstance(a, self.xp.ndarray)
            and (not a.flags.c_contiguous or a.dtype != self.xp.float64 or a.size < n)
            for a in arrays
        ):
            raise ValueError("Invalid device buffer")
        kernels().get_function(name)(
            ((n + 255) // 256,), (256,), (*map(np.int32, self.shape), *arrays)
        )

    def conduction(self, m, k, t):
        if any(a.shape != self.shape for a in (m, k, t)):
            raise ValueError("Invalid thermal field")
        result = self.xp.empty_like(m)
        self._launch("conduct", m, k, t, result)
        return result

    def forcing(self, m, t, recoil):
        from .track3d import RHO, TL, TS

        if any(x.shape != self.shape for x in (m, t, recoil)):
            raise ValueError("Invalid forcing data")
        cp = self.xp
        normal, traction, force, drag = [cp.empty((3, *self.shape)) for _ in range(4)]
        p = cp.empty(self.shape)
        h = np.float64(self.h)
        self._launch("normals", m, t, h, normal, traction)
        self._launch("pressure", normal, recoil, h, p)
        self._launch(
            "forces",
            p,
            traction,
            m,
            t,
            h,
            np.float64(RHO),
            np.float64(TS),
            np.float64(TL),
            force,
            drag,
        )
        return force, drag

    def momentum(self, v, force, nu, dt, drag):
        cp = self.xp
        result = cp.empty((3, *self.shape))
        self._launch(
            "predict",
            cp.stack(v),
            force if isinstance(force, cp.ndarray) else cp.stack(force),
            drag if isinstance(drag, cp.ndarray) else cp.stack(drag),
            np.float64(dt),
            np.float64(self.h),
            np.float64(nu),
            result,
            components=3,
        )
        return self.project(list(result))

    def transport(self, fields, v, dt):
        cp = self.xp
        if (
            len(fields) != 2
            or len(v) != 3
            or any(x.shape != self.shape for x in (*fields, *v))
        ):
            raise ValueError("Invalid carrier data")
        a, b, c = [cp.empty(self.shape) for _ in range(3)]
        self._launch("advect", *fields, cp.stack(v), np.float64(dt / self.h), a, b, c)
        cfl = float(
            cp.maximum(c.max(), cp.where(cp.abs(v[0][-1]).max() > 1.0e-12, 1.0, 0.0))
        )
        if not 0 <= cfl <= 0.95:
            raise ArithmeticError("Invalid wall flux or transport CFL")
        return [a, b], cfl
