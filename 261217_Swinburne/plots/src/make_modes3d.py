import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
out=sys.argv[1]
Y='#e3b341'; R='#ff5a5a'
modes=np.array([[-1.5,-1.1],[1.6,-0.7],[0.0,1.5]])
inits=np.array([[-2.8,-2.2],[2.9,0.9],[-0.6,2.9]])
# quadratic Bezier path through the three modes (0 -> 2 -> 1), bowing outwards
def bez(p0,c,p1,t): t=t[:,None]; return (1-t)**2*p0+2*(1-t)*t*c+t**2*p1
T=np.linspace(0,1,60)
path=np.vstack([bez(modes[0],np.array([-1.6,0.9]),modes[2],T),bez(modes[2],np.array([1.7,1.2]),modes[1],T)])
def Z(x,y):
    z=0.045*(x**2+y**2)
    for mx,my in modes: z=z-0.62*np.exp(-((x-mx)**2+(y-my)**2)/(2*0.78**2))
    d2=np.min((x[...,None]-path[:,0])**2+(y[...,None]-path[:,1])**2,axis=-1)
    z=z-0.38*np.exp(-d2/(2*0.4**2))
    return z+0.10*np.sin(1.7*x+0.4)*np.cos(1.5*y)
g=np.linspace(-3,3,140); X,Yg=np.meshgrid(g,g); ZZ=Z(X,Yg)
cmap=LinearSegmentedColormap.from_list('d',['#0d1220','#27344f','#5d6f93','#aebbd3','#f1f3f8'])
rng=np.random.default_rng(4)
clouds=[m+rng.normal(0,0.27,(12,2)) for m in modes]
along=path[[8,17,26,35,44,52,68,77,86,95,104,112]]
def pts(ax,P,c,s,z=0.05):
    P=np.atleast_2d(P); ax.scatter(P[:,0],P[:,1],Z(P[:,0],P[:,1])+z,c=c,s=s,depthshade=False,edgecolors='#111',linewidths=0.6,zorder=10)
def line(ax,P,**k): ax.plot(P[:,0],P[:,1],Z(P[:,0],P[:,1])+0.04,zorder=8,**k)
def traj(ax,i):
    r=np.random.default_rng(20+i); n=160; t=np.linspace(0,1,n)[:,None]
    w=np.cumsum(r.normal(0,1,(n,2)),axis=0); w=w-t*w[-1]          # random walk pinned at both ends
    k=np.ones(7)/7; w=np.column_stack([np.convolve(np.pad(w[:,j],3,mode='edge'),k,'valid') for j in range(2)])
    w=w/np.abs(w).max()*0.30*(1-0.55*t)                             # noisier early, calmer near the minimum
    P=inits[i]*(1-t)+modes[i]*t+w+r.normal(0,0.012,(n,2))*(1-t)
    P[0]=inits[i]; P[-1]=modes[i]
    line(ax,P,color='white',lw=1.0,alpha=0.55)
    ax.scatter(*inits[i],Z(*inits[i])+0.05,c='#1b1b1b',s=80,edgecolors='white',linewidths=1.4,depthshade=False,zorder=10)
def fig(name,draw):
    f=plt.figure(figsize=(7,7),dpi=220); ax=f.add_axes([0,0,1,1],projection='3d',computed_zorder=False)
    ax.plot_surface(X,Yg,ZZ,cmap=cmap,rstride=2,cstride=2,linewidth=0.15,edgecolor=(1,1,1,0.10),antialiased=True,alpha=0.97,zorder=1)
    draw(ax); ax.view_init(elev=46,azim=-60); ax.set_axis_off(); ax.set_box_aspect((1,1,0.3),zoom=0.95)
    f.patch.set_alpha(0); ax.patch.set_alpha(0); f.savefig(f'{out}/{name}.png',transparent=True); plt.close(f)
fig('modes3d_sample',lambda ax:(traj(ax,0),pts(ax,clouds[0],R,50),pts(ax,modes[0],Y,170)))
fig('modes3d_ensemble',lambda ax:([traj(ax,i) for i in range(3)],pts(ax,modes,Y,170)))
fig('modes3d_mix',lambda ax:([traj(ax,i) for i in range(3)],[pts(ax,c,R,50) for c in clouds],pts(ax,modes,Y,170)))
fig('modes3d_local',lambda ax:(pts(ax,clouds[0],R,50),pts(ax,modes[0],Y,170)))
fig('modes3d_points',lambda ax:(pts(ax,modes[:2],Y,170),))
# irregular samples: drawn along the path with probability ~ exp(-loss/T), plus sideways scatter
_r=np.random.default_rng(11); _L=Z(path[:,0],path[:,1]); _w=np.exp(-(_L-_L.min())/0.16); _w/=_w.sum()
_idx=_r.choice(len(path),26,p=_w); post=path[_idx]+_r.normal(0,0.14,(26,2))
def ring(ax,P): ax.scatter(P[0],P[1],Z(P[0],P[1])+0.06,s=900,facecolors='none',edgecolors=R,linewidths=2.4,depthshade=False,zorder=11)
fig('modes3d_connect',lambda ax:(line(ax,path,color='white',lw=3.2,alpha=0.95),pts(ax,post,R,50),ring(ax,modes[2]),pts(ax,modes[:2],Y,170)))
