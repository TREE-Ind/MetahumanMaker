"""Dense noisy controls must not explode outside their observed patch."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
from geometry import conditioned_rbf_displacement,rbf_displacement

class DenseInitialization(unittest.TestCase):
    def test_noisy_cluster_does_not_amplify_into_unsupported_surface(self):
        random=np.random.default_rng(17)
        controls=random.normal(size=(50,3))*[.035,.008,.035]
        displacement=random.normal(size=(50,3))*.0008+[.004,0,.002]
        query=random.normal(size=(800,3))*.08
        raw=rbf_displacement(query,controls,controls+displacement,.14)
        stable,report=conditioned_rbf_displacement(query,controls,controls+displacement,.14)
        self.assertLessEqual(report['kernel_condition'],1000.001)
        self.assertLess(np.linalg.norm(stable-query,axis=1).max(),.015)
        self.assertGreater(np.linalg.norm(raw-query,axis=1).max(),.03)

if __name__=='__main__':unittest.main()
