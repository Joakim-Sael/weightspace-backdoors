"""Launch wrapper for evaluation: registers `weightgym`, then runs Halo's eval script.

    python halo_env/eval_weightgym.py --env_type weightgym --dataset data/halo --split test \
        --context_fields id dataset --group_by cell --id_field id --num_examples 0 \
        --base_url http://localhost:8000/v1 --model <served-model> \
        --env_kwargs '{"sandbox_backend": "modal"}' --save_trajectories out.jsonl
"""
import weightgym_env  # noqa: F401 - registers the environment
from scripts.environments.inference.eval_env import main

main()
