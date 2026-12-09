"""Exact energy projection on two meshes; independent finite-network exit transforms."""
import argparse
from collections import Counter
from itertools import product
from math import exp, log, pi, sqrt


def interpolation(x,y,r,m):
    i,a=divmod(x,r)
    j,b=divmod(y,r)
    if a>=b:
        items=[((i,j),r-a),((i+1,j),a-b),((i+1,j+1),b)]
    else:
        items=[((i,j),r-b),((i,j+1),b-a),((i+1,j+1),a)]
    return {v:w for v,w in items if w and 0<v[0]<m and 0<v[1]<m}


def mesh_check():
    cases=entries=0
    for m,r in product((3,4,7,9),(2,3,4,7)):
        out=Counter()
        for x,y in product(range(m*r+1),repeat=2):
            for s,t in ((x+1,y),(x,y+1)):
                if max(s,t)>m*r: continue
                delta=Counter(interpolation(x,y,r,m))
                delta.subtract(interpolation(s,t,r,m))
                for v,a in delta.items():
                    for w,b in delta.items():
                        out[v,w]+=a*b
        for v,w in product(product(range(1,m),repeat=2),repeat=2):
            dist=sum(abs(a-b) for a,b in zip(v,w))
            expected=4 if dist==0 else (-1 if dist==1 else 0)
            assert out[v,w]==r*r*expected
            entries+=1
        cases+=1
    print('exact mesh identity:',cases,'mesh pairs;',entries,'matrix entries')


def network_study(r,count,seed):
    import numpy as np
    from scipy.fft import dstn
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized, spsolve
    rng=np.random.default_rng(seed)
    side=2*r+1
    pad=2*r
    length=2*pad-1
    modes=np.arange(1,length+1)*pi/(length+1)
    eigen=4-2*np.cos(modes[:,None])-2*np.cos(modes[None,:])
    # Precision of the SRW-normalized DGFF is the lattice Laplacian divided by four.
    grid=np.arange(side*side).reshape(side,side)
    a=np.r_[grid[:-1,:].ravel(),grid[:,:-1].ravel()]
    b=np.r_[grid[1:,:].ravel(),grid[:,1:].ravel()]
    v=np.arange(-r,r+1)
    radius=np.maximum(abs(v[:,None]),abs(v[None,:])).ravel()
    interior=np.where(radius<r)[0]
    insidehalf=radius<=r//2
    electrodes=(radius==r)|insidehalf
    ring=np.where(~electrodes)[0]
    center=grid[r,r]
    for sample in range(count):
        raw=dstn(rng.standard_normal(eigen.shape)/np.sqrt(eigen),type=1,norm='ortho')*2
        mid=pad-1
        field=raw[mid-r:mid+r+1,mid-r:mid+r+1].ravel()
        field=field-field[center]
        for beta in (.4,1.0,1.7):
            cond=np.exp(beta*(field[a]+field[b]))
            mass=np.bincount(np.r_[a,b],weights=np.r_[cond,cond],minlength=side*side)
            idx=np.arange(side*side)
            mat=coo_matrix((np.r_[mass,-cond,-cond],(np.r_[idx,a,b],np.r_[idx,b,a])),
                           shape=(len(idx),len(idx))).tocsc()
            cut=insidehalf.astype(float)
            cut[ring]=spsolve(mat[ring][:,ring],-(mat@cut)[ring])
            cap=np.dot(cond,(cut[a]-cut[b])**2)
            alpha=beta*sqrt(2/pi)
            psi=2+2*alpha**2 if alpha<=1 else 4*alpha
            t=r**psi
            m=np.expm1(1/t)
            eq=mat.copy()
            eq.setdiag(eq.diagonal()+m*mass)
            u=(radius==r).astype(float)
            u[interior]=spsolve(eq[interior][:,interior],-(mat@u)[interior])
            actual=np.dot(cond,((cut*u)[a]-(cut*u)[b])**2)+m*np.dot(mass,(cut*u)**2)
            identity=np.dot(cond*u[a]*u[b],(cut[a]-cut[b])**2)
            rel=abs(actual-identity)/max(identity,1e-200)
            local=insidehalf[a]&insidehalf[b]
            lhs=np.dot(cond[local],(u[a[local]]-u[b[local]])**2)+m*np.dot(mass[insidehalf],u[insidehalf]**2)
            assert np.min(u)>-1e-7 and np.max(u)<1+1e-7 and lhs/cap<1+1e-6
            assert rel<1e-5,(r,sample,beta,rel)
            print(r,sample,beta,format(u[center],'.9g'),format(lhs/cap,'.8g'),format(rel,'.4g'),sep='\t',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--network',nargs=3,type=int,metavar=('R','COUNT','SEED'))
    args=parser.parse_args()
    if args.network:
        network_study(*args.network)
    else:
        mesh_check()
