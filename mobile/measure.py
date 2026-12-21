"""Aggregate RGB PSNR over matching frames; run once on final held-out seeds."""
from capture import scenes,ROOT
from scipy.ndimage import map_coordinates
import numpy as np
import json
import sys

def measure(ids,w,h,soft=False):
    errors=[]
    yy,xx=np.indices((2*h,2*w))*.5-.25
    for _,_,_,ref,out,lr in scenes(ids,True,w,h,soft=soft):
        def resize(order):
            return np.stack([map_coordinates(c,(yy,xx),order=order,mode='nearest')
                            for c in lr.transpose(2,0,1)],axis=-1).reshape(-1,3).clip(0,1)
        errors.append([float(np.mean((p-ref)**2)) for p in (resize(1),resize(3),out)])
    def scores(rows):
        return dict(zip(['linear','cubic_spline','mobile'],(-10*np.log10(np.mean(rows,0))).tolist()))
    return dict(input_size=[w,h],seeds=list(ids),frames=len(errors),all_db=scores(errors),
                cold_db=scores(errors[::4]),history_db=scores([x for i,x in enumerate(errors) if i%4]))
if __name__=='__main__':
    if '--soft' in sys.argv:
        result=measure(range(300,324),320,180,soft=True)
        result['softLight']=True
        (ROOT/'soft-eval.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result)
        sys.exit()
    final='--final' in sys.argv
    ids=range(200,224) if final else range(100,112)
    result=[measure(ids,w,h) for w,h in [(96,54),(320,180)]]
    print(json.dumps(result,indent=2))
    if final:
        (ROOT/'held-out.json').write_text(json.dumps(result,indent=2)+'\n')
