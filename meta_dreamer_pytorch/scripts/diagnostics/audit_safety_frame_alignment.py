#!/usr/bin/env python3
"""Compare sampled live replay states with CSV at adjacent frame indices."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch-summary',type=Path,required=True)
    p.add_argument('--rollout-dir',type=Path,required=True)
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--map-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    batch=json.loads(args.batch_summary.read_text()); selected={}
    for row in batch['rows']:
        if row['status'] in ('completed','resumed'):
            selected.setdefault(int(row['job']['location_id']),row)
    results=[]
    for loc,row in sorted(selected.items()):
        job,summary=row['job'],row['summary']; rec=int(summary['sample']['recording_id'])
        path=args.rollout_dir / job['job_id'] / f"{job['sample_id']}_pid_rollout.npz"
        with np.load(path,allow_pickle=False) as z:
            frames=z['raw_frame'].copy(); neighbors=z['safety_nearby'].copy()
        root=ET.parse(args.map_dir/f'exid_loc{loc}_orig.net.xml').getroot()
        x0,y0,x1,y1=map(float,root.find('location').get('convBoundary').split(','))
        offset=np.array([-(x0+x1)/2,-(y0+y1)/2])+np.asarray(summary['reference_coordinate_offset_m'])
        indices=list(range(0,len(frames),max(1,len(frames)//12)))[:12]
        raw=pd.read_csv(args.raw_dir/f'{rec:02d}_tracks.csv',usecols=['frame','trackId','xCenter','yCenter','xVelocity','yVelocity'],low_memory=False)
        wanted=set(int(frames[i])+shift for i in indices for shift in (-1,0,1))
        raw=raw[raw.frame.isin(wanted)].set_index(['trackId','frame'])
        errors={str(i):[] for i in (-1,0,1)}; vel=[]
        for i in indices:
            obj=neighbors[i,0]
            if not np.isfinite(obj).all(): continue
            for shift in (-1,0,1):
                key=(int(obj[0]),int(frames[i])+shift)
                if key not in raw.index: continue
                state=raw.loc[key]
                errors[str(shift)].append(float(np.linalg.norm(state[['xCenter','yCenter']].to_numpy(dtype=float)+offset-obj[1:3])))
                if shift==1: vel.append(float(np.linalg.norm(state[['xVelocity','yVelocity']].to_numpy(dtype=float)-obj[3:5])))
        results.append({'location_id':loc,'job_id':job['job_id'],
                        'position_error_median_m':{k:(float(np.median(v)) if v else None) for k,v in errors.items()},
                        'samples_plus_one':len(vel),'velocity_error_median_mps':float(np.median(vel)) if vel else None})
    payload={'schema_version':1,'kind':'live_replay_frame_alignment_audit','source':str(args.batch_summary),'locations':results}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(results))


if __name__=='__main__': main()
