"""Runtime compatibility wrapper; tracker and metric equations unchanged."""
import os
import sys
from pathlib import Path
import runpy
os.environ['MPLBACKEND']='Agg'
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
for key,val in [('float',float),('int',int),('bool',bool)]:
    if key not in np.__dict__: setattr(np,key,val)
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
if os.environ.get('MCTRACK_CORE_TIMING'):
    import atexit
    import json
    from time import perf_counter
    from tracker.base_tracker import Base3DTracker
    original_track = Base3DTracker.track_single_frame
    timing = {'frames': 0, 'seconds': 0.0}
    def timed_track(self, frame):
        start = perf_counter()
        result = original_track(self, frame)
        timing['seconds'] += perf_counter() - start
        timing['frames'] += 1
        return result
    Base3DTracker.track_single_frame = timed_track
    def save_core_timing():
        if timing['frames']:
            timing['fps'] = timing['frames'] / timing['seconds']
            timing['scope'] = 'Base3DTracker.track_single_frame only; serial run'
            Path(os.environ['MCTRACK_CORE_TIMING']).write_text(json.dumps(timing, indent=2), encoding='utf-8')
    atexit.register(save_core_timing)
sys.argv[0]=str(root/'main.py')
runpy.run_path(str(root/'main.py'),run_name='__main__')
