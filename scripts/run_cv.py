from utils.seed import set_global_seed
from configs.default_config import Config
from training.evaluator import run_cross_validation

if __name__ == "__main__":
    set_global_seed(3408)
    cfg = Config()
    run_cross_validation(cfg)