"""Independent center-peak localization, with physical gated assignment."""
import numpy as np
from scipy.ndimage import label,maximum_filter
from scipy.optimize import linear_sum_assignment


def peaks(values,threshold):
    values=np.asarray(values,float)
    ids,n=label((values>=threshold)&(values==maximum_filter(values,size=3,mode="constant",cval=-np.inf)))
    result=[]
    for i in range(1,n+1):
        ys,xs=np.nonzero(ids==i);j=np.argmin((ys-ys.mean())**2+(xs-xs.mean())**2)
        result.append((int(ys[j]),int(xs[j])))
    return np.asarray(result,float).reshape(-1,2)


def center_metrics(prediction,truth,valid,plate_m,threshold=.5,tolerance_mm=10.):
    p,y,v=np.asarray(prediction,float),np.asarray(truth,float),np.asarray(valid,bool)
    if p.shape!=y.shape or y.shape!=v.shape or p.ndim!=2 or not np.isfinite(p).all() or not np.isfinite(y[v]).all():
        raise ValueError("aligned finite known center maps required")
    if not 0<threshold<=1 or tolerance_mm<=0:raise ValueError("invalid center thresholds")
    if not v.all():return {"available":False,"reason":"complete center-label coverage is required for false-positive and missed-center counts","known_pixels":int(v.sum())}
    a,b=peaks(p,threshold),peaks(y,.5);n,m=len(a),len(b)
    if max(n,m)>4096:raise ValueError("center matching exceeds the explicit 4096-point bound; record this failure, never discard peaks")
    spacing=np.array([plate_m[1]*1000/y.shape[0],plate_m[0]*1000/y.shape[1]])
    matched=[]
    if n and m:
        distances=np.linalg.norm((a[:,None]-b[None])*spacing,axis=-1)
        cost=-(distances<=tolerance_mm).astype(float)*(max(n,m)+1.)+np.minimum(distances/tolerance_mm,1.)
        rows,cols=linear_sum_assignment(cost)
        matched=[{"predicted_yx":a[i].astype(int).tolist(),"true_yx":b[j].astype(int).tolist(),"error_mm":float(distances[i,j])}
                 for i,j in zip(rows,cols) if distances[i,j]<=tolerance_mm]
    count=len(matched)
    return {"available":True,"threshold":threshold,"truth_peak_threshold":.5,"tolerance_mm":tolerance_mm,
            "predicted_centers":n,"true_centers":m,"matched":matched,"false_positives":n-count,"missed_centers":m-count,
            "precision":count/n if n else None,"recall":count/m if m else None,
            "localization_mae_mm":float(np.mean([x["error_mm"] for x in matched])) if count else None,
            "localization_rmse_mm":float(np.sqrt(np.mean([x["error_mm"]**2 for x in matched]))) if count else None}
