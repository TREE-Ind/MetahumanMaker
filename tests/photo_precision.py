"""End-to-end proportion recovery without licensed data or Blender."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import photo_multiview as fixtures
from photo_fit_core import project
from photo_precision_core import refine,proportions

class PrecisionShape(unittest.TestCase):
    def test_reference_proportions_improve_without_editing_anatomy_identity(self):
        points,modes,definition=fixtures.MultiViewShape().model()
        modes[:]=0
        modes[0,31:36,0]=points[31:36,0]*.5
        modes[1,[6,7,9,10],0]=points[[6,7,9,10],0]*.4
        truth=points+modes[0]*.3+modes[1]*.3
        initial=np.zeros(253);initial[170:]=np.linspace(-.2,.2,83)
        views=[];records=[]
        for index,yaw in enumerate((0.,-.7,.7)):
            camera=np.array([0.,yaw,0.,0.,0.,0.])
            views.append(dict(target=project(truth,camera),generated=index>0))
            records.append(dict(camera=camera.tolist(),used_landmarks=list(range(68))))
        seed=dict(coefficients=initial.tolist(),camera=[0.]*6,views=records)
        result=refine(points,modes,definition,views,seed)
        self.assertTrue(result['precision_refinement']['accepted'])
        before=np.linalg.norm(proportions(project(points,np.zeros(6)))-proportions(views[0]['target']))
        after=np.linalg.norm(proportions(result['projected'])-proportions(views[0]['target']))
        self.assertLess(after,before*.5)
        np.testing.assert_array_equal(result['coefficients'][170:],initial[170:])

if __name__=='__main__':unittest.main()
