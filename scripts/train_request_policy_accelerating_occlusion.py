import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_request_policy_four_car as base
from accelerating_occlusion_scenario import (
    AcceleratingOcclusionRequestPolicyEnv,
)


base.RequestPolicyEnv = AcceleratingOcclusionRequestPolicyEnv


if __name__ == "__main__":
    base.main()
